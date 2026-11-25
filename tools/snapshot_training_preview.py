#!/usr/bin/env python3
"""Copy a stable best-so-far checkpoint for integration testing without stopping training."""
import argparse
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--training-log", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    checkpoint = ROOT / args.run_dir / "best_model.pt"
    log = ROOT / args.training_log
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError(output)
    before = checkpoint.stat()
    content = log.read_text()
    if log.stat().st_mtime_ns < before.st_mtime_ns:
        raise RuntimeError("Checkpoint save is newer than the last epoch log; retry after epoch completion")
    records = re.findall(r"\[train\] epoch=(\d+).*?monitor=val_mrr:([\d.]+).*?best_epoch=(\d+)", content)
    if not records:
        raise ValueError("No completed training epoch")
    best_epoch = int(records[-1][2])
    val_mrr = next(float(value) for epoch, value, _ in records if int(epoch) == best_epoch)
    output.mkdir(parents=True)
    shutil.copy2(checkpoint, output / "best_model.pt")
    after = checkpoint.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        (output / "best_model.pt").unlink()
        output.rmdir()
        raise RuntimeError("Checkpoint changed during snapshot; retry after epoch completion")
    config = json.loads((ROOT / args.config).read_text())
    values = config["run_args"].copy()
    device = re.search(r"\[run_train\] device=cuda:(\d+)", content)
    if device:
        values["gpu_id"] = int(device.group(1))
    values["data"] = str(ROOT / values["data"])
    values["out_dir"] = str(output)
    metrics = {"run_status": "provisional_training_still_running", "best_epoch": best_epoch,
               "best_val": {"val_mrr": val_mrr, "precision_note": "Rounded value read from training log"},
               "test": None, "monitor_metric": "val_mrr", "run_args": values,
               "source_run": args.run_dir, "source_log": args.training_log}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({"status": "provisional", "best_epoch": best_epoch, "validation_mrr_rounded": val_mrr}))


if __name__ == "__main__":
    main()
