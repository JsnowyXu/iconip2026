#!/usr/bin/env python3
"""Show actual deployment readiness and the last completed training epoch."""
import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()
    registry = json.loads((ROOT / "models/registry.json").read_text())
    rows = []
    for task, entry in registry["tasks"].items():
        log = ROOT / "results/deployment_training" / f"{task}_training.log"
        if task == registry["default_task"] and not log.exists():
            log = ROOT / "results/deployment_training/patent_us_transductive.log"
        matches = re.findall(r"\[train\] epoch=(\d+).*?monitor=val_mrr:([\d.]+).*?best_epoch=(\d+)",
                             log.read_text(errors="replace") if log.exists() else "")
        epoch, val, best = matches[-1] if matches else ("-", "-", "-")
        best_value = entry.get("best_val", {}).get("val_mrr")
        if best_value is None and matches:
            best_value = next(float(value) for ep, value, _ in matches if int(ep) == int(best))
        rows.append((task, entry["status"], epoch, val,
                     f"{best_value:.6f}" if best_value is not None else "-", best))
    print("task\tstatus\tepoch\tlast_validation_mrr\tbest_validation_mrr\tbest_epoch")
    for row in rows:
        print("\t".join(row))
    if args.require_ready and any(entry["status"] != "ready" for entry in registry["tasks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
