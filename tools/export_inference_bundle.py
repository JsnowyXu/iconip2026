#!/usr/bin/env python3
"""Export a complete trained run to a dataset-independent deployment directory."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference import DHCTool
from inference.bundle import file_sha256


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--history", default="train_val", choices=["none", "train", "train_val"])
    args = parser.parse_args()
    tool = DHCTool(args.run_dir, root=ROOT, device=args.device, history=args.history)
    provenance = tool.provenance
    source = Path(args.run_dir)
    if not source.is_absolute():
        source = ROOT / source
    provenance["checkpoint_sha256"] = file_sha256(source / "best_model.pt")
    provenance["source_data_sha256"] = file_sha256(tool.data_path)
    provenance["selection"] = ("best validation epoch of this completed training run"
                               if provenance["run_status"] == "completed"
                               else "provisional best-so-far checkpoint; full training is still running")
    provenance["historical_checkpoint_reused"] = False
    manifest = tool.export_bundle(args.output)
    # Derive a type-consistent example from a real target event; do not observe it.
    data = tool.data
    target = data.test_idx[data.edge_label[data.test_idx] > 0.5]
    edge = int(target[0]) if target.numel() else int(data.val_idx[0])
    destination_type = data.node_type[data.dst[edge]]
    import torch
    candidates = torch.where(data.node_type == destination_type)[0][:20].cpu().tolist()
    request = {"source_id": int(data.src[edge]), "candidate_ids": candidates,
               "relation_id": int(data.rel[edge]), "timestamp": max(tool.watermark, float(data.ts[edge])),
               "top_k": min(5, len(candidates))}
    (Path(args.output) / "example_request.json").write_text(json.dumps(request, indent=2) + "\n")
    print(json.dumps({"bundle": args.output, "best_epoch": manifest["provenance"]["best_epoch"],
                      "files": manifest["files"]}, indent=2))


if __name__ == "__main__":
    main()
