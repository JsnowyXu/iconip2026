#!/usr/bin/env python3
"""Independently check delivery hashes, full parameter coverage, and validation selection."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference.bundle import file_sha256
from dhc.models.dhc_model import DHCModel

EXPECTED = {f"{prefix}_{mode}" for prefix in ["patent_us_edge_org_codeIII", "aminer_paper_citation_edge",
                                              "dblp_edge", "thgl_software_edge"]
            for mode in ["inductive", "transductive"]}


def check(task, entry, delivered):
    directory = ROOT / entry["bundle_directory"]
    manifest = json.loads((directory / "manifest.json").read_text())
    assert file_sha256(directory / "manifest.json") == delivered["manifest_sha256"], task
    assert manifest["provenance"]["run_status"] == "completed", task
    assert manifest["provenance"]["historical_checkpoint_reused"] is False, task
    assert manifest["snapshot_history"] == "train_val", task
    assert manifest["observed_events_since_training_snapshot"] == 0, task
    for name, expected in manifest["files"].items():
        path = directory / name
        assert path.stat().st_size == expected["bytes"], (task, name)
        assert file_sha256(path) == expected["sha256"], (task, name)
    archive = ROOT / delivered["archive"]
    assert archive.stat().st_size == delivered["archive_bytes"], task
    assert file_sha256(archive) == delivered["archive_sha256"], task
    parameters = torch.load(directory / "parameters.pt", map_location="cpu", weights_only=True)
    kwargs = manifest["model_kwargs"].copy()
    # Graph size only affects buffers, not learned parameter shapes. Use one node for this audit.
    feature_dim = parameters["node_encoder.0.weight"].shape[1] - 16 - kwargs["mem_dim"]
    kwargs.update(num_nodes=1, node_feat=torch.zeros(1, feature_dim), node_type=torch.zeros(1, dtype=torch.long))
    reference = dict(DHCModel(**kwargs).named_parameters())
    assert set(parameters) == set(reference), task
    for name, value in parameters.items():
        assert value.shape == reference[name].shape and torch.isfinite(value).all(), (task, name)
    assert sum(value.numel() for value in parameters.values()) == manifest["parameter_count"], task
    metrics = json.loads((ROOT / entry["run_directory"] / "metrics.json").read_text())
    selected = max(metrics["history"], key=lambda row: row["val_mrr"])
    assert metrics["monitor_metric"] == "val_mrr", task
    assert selected["epoch"] == metrics["best_epoch"] == delivered["best_epoch"], task
    assert math.isclose(selected["val_mrr"], delivered["best_validation_mrr"], abs_tol=1e-12), task
    assert metrics["test"] == delivered["test"] == manifest["provenance"]["test"], task
    verification = json.loads((ROOT / entry["verification"]).read_text())
    assert verification["status"] == "PASS", task
    assert all(math.isfinite(row["logit"]) and math.isfinite(row["sigmoid_score"])
               for row in verification["result"]["ranked"]), task
    return {"status": "PASS", "manifest_sha256": delivered["manifest_sha256"],
            "archive_sha256": delivered["archive_sha256"], "parameters": manifest["parameter_count"],
            "parameter_tensors": len(parameters), "best_epoch": selected["epoch"],
            "validation_mrr": selected["val_mrr"], "test": metrics["test"],
            "checks": ["all_bundle_and_archive_sha256", "complete_parameter_names_shapes_and_finiteness",
                       "best_epoch_recomputed_from_validation_history", "fresh_training_completed",
                       "train_val_snapshot_without_test_observations", "independent_CLI_and_HTTP_evidence"]}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    registry = json.loads((ROOT / "models/registry.json").read_text())
    delivery = json.loads((ROOT / "models/delivery.json").read_text())
    output = ROOT / "repro/deployment_final_acceptance.json"
    results = json.loads(output.read_text())["models"] if output.exists() else {}
    assert set(registry["tasks"]) == EXPECTED
    for task, entry in registry["tasks"].items():
        if entry["status"] != "ready" or task not in delivery["models"]:
            continue
        old = results.get(task, {})
        delivered = delivery["models"][task]
        if old.get("manifest_sha256") == delivered["manifest_sha256"] and old.get("archive_sha256") == delivered["archive_sha256"]:
            continue
        results[task] = check(task, entry, delivered)
        print(f"PASS {task}", flush=True)
    complete = set(results) == EXPECTED and registry.get("status") == "complete" and delivery["status"] == "complete"
    report = {"status": "PASS" if complete else "IN_PROGRESS", "expected_models": 8,
              "accepted_models": len(results), "updated_at": datetime.now(timezone.utc).isoformat(), "models": results}
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Accepted {len(results)}/8 models; complete={complete}")
    if not complete and not args.allow_incomplete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
