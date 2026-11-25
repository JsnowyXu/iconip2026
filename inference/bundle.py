"""Portable DHC parameters, static features, and complete online memory state."""
import hashlib
import inspect
import json
import math
from importlib.metadata import version
from pathlib import Path

import torch

from dhc.models.dhc_model import DHCModel


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def model_kwargs(model):
    return {
        "num_nodes": model.num_nodes, "num_rels": model.num_rels,
        "num_node_types": model.node_type_emb.num_embeddings,
        "edge_feat_dim": model.edge_feat_dim, "mem_dim": model.mem_dim,
        "rel_dim": model.rel_dim, "time_dim": model.time_dim, "msg_dim": model.msg_dim,
        "community_dim": model.community.community_dim,
        "num_communities": model.community.num_communities,
        "num_multiclass": model.multiclass_head.out_features if model.multiclass_head is not None else 0,
        "num_multilabel": model.multilabel_head.out_features if model.multilabel_head is not None else 0,
        "use_relation_memory": model.use_relation_memory,
        "use_community": model.use_community,
        "community_assign_temperature": model.community.assign_temperature,
        "community_assign_topk": model.community.assign_topk,
        "use_recent_neighbors": model.use_recent_neighbors,
        "recent_neighbor_size": model.recent_neighbor_size,
        "use_edge_type_features": model.use_edge_type_features,
        "neighbor_aggregation": model.neighbor_aggregation,
    }


def entity_metadata(meta):
    """Keep the ID dictionaries needed for business integration, without the training corpus."""
    extra = meta.get("extra", {})
    entities = {}
    for field, kind, id_field, name_field in [
        ("org_attributes", "org", "org_id", "name"),
        ("codeIII_attributes", "codeIII", "codeIII", "description"),
        ("patent_attributes", "patent", "patent_id", "title"),
    ]:
        attributes = extra.get(field, {})
        ids = attributes.get("node_ids", [])
        keys = attributes.get(id_field, [])
        names = attributes.get(name_field, [])
        for i, (node_id, external_id) in enumerate(zip(ids, keys)):
            key = f"{kind}:{external_id}"
            row = {"node_id": int(node_id), "type": kind, "external_id": str(external_id),
                   "name": str(names[i]) if i < len(names) else str(external_id)}
            if key in entities and entities[key]["node_id"] != row["node_id"]:
                raise ValueError(f"Ambiguous business ID: {key}")
            entities[key] = row
    return {"dataset_name": meta.get("dataset_name"),
            "relation_map": extra.get("relation_map", {}),
            "node_type_map": extra.get("node_type_map", {}),
            "entities": entities}


def _pack_messages(store):
    # TGN's message stores are Python dictionaries, absent from state_dict().
    # Only nonempty entries need materializing; empty defaults are rebuilt by reset_state().
    entries = [(int(key), payload) for key, payload in store.items() if payload[0].numel()]
    return {"node_ids": torch.tensor([key for key, _ in entries], dtype=torch.long),
            "lengths": torch.tensor([payload[0].numel() for _, payload in entries], dtype=torch.long),
            "fields": tuple(torch.cat([payload[i] for _, payload in entries]).detach().cpu()
                            for i in range(4)) if entries else ()}


def event_feature_encoder(data):
    if not hasattr(data, "ts") or data.edge_feat.shape[1] not in {2, 4}:
        return None
    ts = data.ts
    first, last = int(ts.argmin()), int(ts.argmax())
    elapsed = float(ts[last] - ts[first])
    feature_span = float(data.edge_feat[last, 0] - data.edge_feat[first, 0])
    if elapsed <= 0 or feature_span <= 0:
        return None
    span = elapsed / feature_span
    origin = float(ts[first]) - float(data.edge_feat[first, 0]) * span
    divisor = max(1, data.num_rels - 1)
    expected = [(ts - origin) / span, data.rel.float() / divisor]
    if data.edge_feat.shape[1] == 4:
        expected.extend([data.node_type[data.src].float() / 2., data.node_type[data.dst].float() / 2.])
    reconstructed = torch.stack(expected, dim=1)
    error = float((reconstructed - data.edge_feat).abs().max())
    if not all(math.isfinite(value) for value in [origin, span, error]) or error > 2e-6:
        return None
    return {"kind": "time_relation_types" if len(expected) == 4 else "time_relation",
            "time_origin": origin, "time_span": span, "relation_divisor": divisor,
            "node_type_divisor": 2., "max_encoding_error": error,
            "future_times_are_not_clipped": True}


def save_bundle(tool, directory, provenance=None):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty bundle: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    with tool.lock:
        if tool.model.training:
            raise ValueError("Only evaluation-mode models can be exported")
        payload = {
            "format_version": 1,
            "state_dict": {key: value.detach().cpu() for key, value in tool.model.state_dict().items()},
            "recent_event_counter": tool.model.recent_neighbors.cur_e_id,
            "tgn_source_messages": _pack_messages(tool.model.tgn_memory.msg_s_store),
            "tgn_destination_messages": _pack_messages(tool.model.tgn_memory.msg_d_store),
        }
        for name, value in payload["state_dict"].items():
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError(f"Cannot deploy non-finite model tensor: {name}")
        weights = directory / "model.pt"
        torch.save(payload, weights)
        parameters = {name: payload["state_dict"][name] for name, _ in tool.model.named_parameters()}
        torch.save(parameters, directory / "parameters.pt")
        metadata = getattr(tool, "entity_info", None) or entity_metadata(tool.data.meta)
        entities_path = directory / "entities.json"
        entities_path.write_text(json.dumps(metadata, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        manifest = {
            "format_version": 1, "model_class": "dhc.models.dhc_model.DHCModel",
            "model_kwargs": model_kwargs(tool.model), "history_watermark": tool.watermark,
            "parameter_tensors": len(parameters),
            "parameter_count": sum(value.numel() for value in parameters.values()),
            "all_parameters_and_float_buffers_finite": True,
            "snapshot_history": getattr(tool, "history", "application_session"),
            "observed_events_since_training_snapshot": getattr(tool, "observed_events", 0),
            "run_args": getattr(tool, "run_args", {}),
            "event_feature_encoder": getattr(tool, "event_feature_encoder", None) or event_feature_encoder(tool.data),
            "provenance": provenance or getattr(tool, "provenance", {}),
            "environment": {name: version(name) for name in ["torch", "torch-geometric", "numpy"]},
            "files": {name: {"sha256": file_sha256(directory / name), "bytes": (directory / name).stat().st_size}
                      for name in ["model.pt", "parameters.pt", "entities.json"]},
        }
        if tool.watermark == float("-inf"):
            manifest["history_watermark"] = None
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def load_bundle(directory, device="cpu"):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1:
        raise ValueError("Unsupported DHC bundle format")
    if not {"model.pt", "entities.json"}.issubset(manifest["files"]) or not set(manifest["files"]).issubset({"model.pt", "parameters.pt", "entities.json"}):
        raise ValueError("Bundle must contain model.pt, entities.json, and optionally parameters.pt")
    for name, expected in manifest["files"].items():
        path = directory / name
        if path.stat().st_size != expected["bytes"] or file_sha256(path) != expected["sha256"]:
            raise ValueError(f"Bundle checksum mismatch: {name}")
    # All payload objects are tensors or primitive containers, allowing weights_only on PyTorch 2.2+.
    payload = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint payload")
    state = payload["state_dict"]
    kwargs = manifest["model_kwargs"].copy()
    if not set(kwargs).issubset(inspect.signature(DHCModel).parameters):
        raise ValueError("Unknown model construction parameters")
    kwargs.update(node_feat=state["node_feat"], node_type=state["node_type"])
    # Loading an inference tool must not advance the host application's CPU RNG.
    with torch.random.fork_rng(devices=[]):
        model = DHCModel(**kwargs)
    model = model.to(device)
    model.reset_state()
    model.eval()
    model.load_state_dict(state, strict=True)
    model.recent_neighbors.cur_e_id = int(payload["recent_event_counter"])
    for name, saved in [("msg_s_store", payload["tgn_source_messages"]),
                        ("msg_d_store", payload["tgn_destination_messages"])]:
        store = getattr(model.tgn_memory, name)
        fields = tuple(value.to(device) for value in saved["fields"])
        offset = 0
        for key, length in zip(saved["node_ids"].tolist(), saved["lengths"].tolist()):
            store[int(key)] = tuple(value[offset:offset + length] for value in fields)
            offset += length
    metadata = json.loads((directory / "entities.json").read_text(encoding="utf-8"))
    return model, manifest, metadata
