"""Stateful, causal link ranking over the dataset's internal node IDs."""
import inspect
import json
import math
from numbers import Real
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import torch

from dhc.data.unified_dataset import load_unified_pt
from dhc.models.dhc_model import DHCModel
from dhc.eval.evaluator import replay_history


class DHCTool:
    def __init__(self, run_dir, root=None, device="cpu", history="train", replay_limit=None):
        self.root = Path(root or Path(__file__).resolve().parents[1]).resolve()
        run_dir = Path(run_dir)
        if not run_dir.is_absolute():
            run_dir = self.root / run_dir
        metrics = json.loads((run_dir / "metrics.json").read_text())
        args = metrics.get("run_args") or json.loads((run_dir / "model_stats.json").read_text())["args"]
        self.run_args = args
        self.provenance = {"run_directory": str(run_dir), "best_epoch": metrics.get("best_epoch"),
                           "monitor_metric": metrics.get("monitor_metric"), "best_val": metrics.get("best_val"),
                           "test": metrics.get("test"), "run_status": metrics.get("run_status", "completed")}
        self.history = history
        self.observed_events = 0
        data_path = args["data"]
        if "/data/" in data_path:
            data_path = "data/" + data_path.split("/data/", 1)[1]
        self.data_path = (self.root / data_path).resolve()
        self.device = torch.device(device)
        self.data = load_unified_pt(str(self.data_path), self.device)
        data = self.data
        kwargs = {k: args[k] for k in inspect.signature(DHCModel).parameters if k in args}
        kwargs.update(num_nodes=data.num_nodes, num_rels=data.num_rels,
                      num_node_types=data.num_node_types, node_feat=data.node_feat,
                      node_type=data.node_type, edge_feat_dim=data.edge_feat.shape[1],
                      num_multiclass=int(data.node_multiclass["labels"].max()) + 1 if data.node_multiclass else 0,
                      num_multilabel=data.node_multilabel["labels"].shape[1] if data.node_multilabel else 0)
        for name in ["relation_memory", "community", "recent_neighbors", "edge_type_features"]:
            kwargs["use_" + name] = not args.get("no_" + name, False)
        self.model = DHCModel(**kwargs).to(self.device)
        state = torch.load(run_dir / "best_model.pt", map_location=self.device)
        # Match the saved lightweight checkpoint exactly; never silently ignore a missing weight.
        expected = self.model.state_dict()
        unexpected = set(state) - set(expected)
        missing_parameters = set(dict(self.model.named_parameters())) - set(state)
        if unexpected or missing_parameters:
            raise ValueError(f"Incomplete checkpoint: unexpected={unexpected}, missing_parameters={missing_parameters}. "
                             "Legacy saver also dropped trained node_type_emb; retrain with the fixed saver.")
        self.model.load_state_dict(state, strict=False)
        self.lock = RLock()
        if history not in {"none", "train", "train_val"}:
            raise ValueError("history must be none, train, or train_val")
        idx = data.train_idx[:0] if history == "none" else data.train_idx
        if history == "train_val":
            idx = torch.cat([idx, data.val_idx])
        if replay_limit is not None:
            idx = idx[:replay_limit]
        replay_history(self.model, data, idx, batch_size=args.get("batch_size", 256), device=self.device)
        self.watermark = float(data.ts[idx].max()) if idx.numel() else float("-inf")

    @classmethod
    def from_registry(cls, registry_path, task=None, device="cpu"):
        registry_path = Path(registry_path).resolve()
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        task = task or registry["default_task"]
        if task not in registry["tasks"]:
            raise ValueError(f"Unknown task: {task}")
        entry = registry["tasks"][task]
        if entry["status"] != "ready":
            raise RuntimeError(f"Model {task} is not ready: {entry['status']}")
        directory = registry_path.parent / (entry.get("bundle") or Path(entry["bundle_directory"]).name)
        return cls.from_bundle(directory, device)

    @classmethod
    def from_bundle(cls, directory, device="cpu"):
        """Load a self-contained deployment snapshot, with no research dataset or replay."""
        from .bundle import load_bundle
        model, manifest, entities = load_bundle(directory, device)
        self = cls.__new__(cls)
        self.root = Path(directory).resolve()
        self.device = torch.device(device)
        self.model = model
        self.lock = RLock()
        self.run_args = manifest.get("run_args", {})
        self.provenance = manifest.get("provenance", {})
        self.history = manifest.get("snapshot_history")
        self.observed_events = manifest.get("observed_events_since_training_snapshot", 0)
        self.watermark = manifest["history_watermark"]
        if self.watermark is None:
            self.watermark = float("-inf")
        self.entity_info = entities
        self.event_feature_encoder = manifest.get("event_feature_encoder")
        self.data = SimpleNamespace(num_nodes=model.num_nodes, num_rels=model.num_rels,
                                    node_type=model.node_type, node_feat=model.node_feat,
                                    edge_feat=torch.empty((0, model.edge_feat_dim)), meta={})
        return self

    def export_bundle(self, directory, provenance=None):
        from .bundle import save_bundle
        return save_bundle(self, directory, provenance)

    def metadata(self):
        return {"num_nodes": self.model.num_nodes, "num_relations": self.model.num_rels,
                "edge_feature_dim": self.model.edge_feat_dim,
                "history_watermark": self.watermark if self.watermark != float("-inf") else None,
                "observed_events_since_training_snapshot": self.observed_events,
                "snapshot_history": self.history, "provenance": self.provenance}

    def rank_entities(self, source_key, candidate_keys, relation_name, timestamp, top_k=10):
        from .bundle import entity_metadata
        info = getattr(self, "entity_info", None) or entity_metadata(self.data.meta)
        entities = info["entities"]
        if source_key not in entities or any(key not in entities for key in candidate_keys):
            raise ValueError("Unknown business entity key; use keys from entities.json")
        if relation_name not in info["relation_map"]:
            raise ValueError("Unknown relation name")
        result = self.rank_links(entities[source_key]["node_id"],
                                 [entities[key]["node_id"] for key in candidate_keys],
                                 int(info["relation_map"][relation_name]), timestamp, top_k)
        by_id = {entities[key]["node_id"]: key for key in candidate_keys}
        for row in result["ranked"]:
            row["entity_key"] = by_id[row["node_id"]]
            row["name"] = entities[row["entity_key"]]["name"]
        return result

    def _validate(self, src, candidates, rel, timestamp):
        if not isinstance(candidates, (list, tuple)):
            raise ValueError("candidate_ids must be a list of integers")
        if any(not isinstance(x, int) or isinstance(x, bool) for x in [src, rel, *candidates]):
            raise ValueError("Node and relation IDs must be integers")
        if not 0 <= src < self.data.num_nodes or any(not 0 <= x < self.data.num_nodes for x in candidates):
            raise ValueError("Node ID outside the fixed training vocabulary")
        if not 0 <= rel < self.data.num_rels:
            raise ValueError("Invalid relation ID")
        if isinstance(timestamp, bool) or not isinstance(timestamp, Real) or not math.isfinite(timestamp) or timestamp < self.watermark:
            raise ValueError("Timestamp must be finite and >= observed history watermark")

    @torch.no_grad()
    def rank_links(self, source_id, candidate_ids, relation_id, timestamp, top_k=10):
        """Read-only ranking. sigmoid_score is not a calibrated probability."""
        with self.lock:
            self._validate(source_id, candidate_ids, relation_id, timestamp)
            if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1 or not candidate_ids:
                raise ValueError("Nonempty candidates and positive top_k required")
            if len(candidate_ids) > 4096:
                raise ValueError("At most 4096 candidates per call")
            dst = torch.tensor(candidate_ids, dtype=torch.long, device=self.device)
            logits = self.model.predict_links(torch.full_like(dst, source_id), dst,
                        torch.full_like(dst, relation_id), torch.full_like(dst, timestamp, dtype=torch.float))
            values, indices = logits.topk(min(top_k, len(candidate_ids)))
            return {"source_id": source_id, "relation_id": relation_id, "timestamp": timestamp,
                    "history_watermark": self.watermark if self.watermark != float("-inf") else None,
                    "ranked": [{"node_id": candidate_ids[i], "logit": float(v),
                                "sigmoid_score": float(v.sigmoid())} for v, i in zip(values, indices.tolist())]}

    @torch.no_grad()
    def observe(self, source_id, destination_id, relation_id, timestamp, edge_features=None):
        """Commit one confirmed real event, including context edges; never commit predictions."""
        with self.lock:
            self._validate(source_id, [destination_id], relation_id, timestamp)
            if edge_features is None:
                encoder = getattr(self, "event_feature_encoder", None)
                if encoder is None:
                    raise ValueError("No verified event feature encoder in this model; provide edge_features")
                t = torch.tensor(timestamp, dtype=torch.float32)
                edge_features = [float((t - encoder["time_origin"]) / encoder["time_span"]),
                                 relation_id / encoder["relation_divisor"]]
                if encoder["kind"] == "time_relation_types":
                    edge_features.extend([float(self.model.node_type[source_id]) / encoder["node_type_divisor"],
                                          float(self.model.node_type[destination_id]) / encoder["node_type_divisor"]])
            if len(edge_features) != self.data.edge_feat.shape[1]:
                raise ValueError("edge_features dimension differs from training data")
            def ids(x):
                return torch.tensor([x], device=self.device, dtype=torch.long)
            feat = torch.tensor([edge_features], device=self.device, dtype=torch.float)
            if not torch.isfinite(feat).all():
                raise ValueError("edge_features must be finite")
            out = self.model.forward_batch(ids(source_id), ids(destination_id), ids(destination_id),
                        ids(relation_id), torch.tensor([timestamp], device=self.device), feat)
            self.model.update_state(out["cache"])
            self.watermark = float(timestamp)
            self.observed_events += 1
            return {"observed": True, "history_watermark": self.watermark,
                    "observed_events_since_training_snapshot": self.observed_events}
