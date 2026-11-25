#!/usr/bin/env python3
"""Deliver archives and an immutable summary as verified models become ready."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference.bundle import file_sha256


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    delivery_file = ROOT / "models/delivery.json"
    delivered = json.loads(delivery_file.read_text()).get("models", {}) if delivery_file.exists() else {}
    while True:
        registry = json.loads((ROOT / "models/registry.json").read_text())
        for task, row in registry["tasks"].items():
            if row["status"] != "ready" or task in delivered:
                continue
            result = json.loads((ROOT / row["verification"]).read_text())
            if result["status"] != "PASS":
                raise ValueError(f"Model verification failed: {task}")
            bundle = ROOT / row["bundle_directory"]
            shutil.copy2(ROOT / row["verification"], bundle / "verification.json")
            archive = ROOT / "deployment_packages" / f"{task}.tar.gz"
            if archive.exists():
                raise FileExistsError(f"Review previous archive before replacing: {archive}")
            subprocess.run([sys.executable, "tools/package_inference_bundle.py", "--bundle", str(bundle),
                            "--output", str(archive)], cwd=ROOT, check=True)
            manifest = json.loads((bundle / "manifest.json").read_text())
            delivered[task] = {"bundle": row["bundle_directory"], "archive": str(archive.relative_to(ROOT)),
                               "archive_sha256": file_sha256(archive), "archive_bytes": archive.stat().st_size,
                               "manifest_sha256": file_sha256(bundle / "manifest.json"),
                               "best_epoch": row["best_epoch"], "best_validation_mrr": row["best_val"]["val_mrr"],
                               "test": row["test"], "parameters": manifest["parameter_count"],
                               "verification": "PASS", "files": manifest["files"]}
            print(f"DELIVERED {task}", flush=True)
        complete = len(delivered) == len(registry["tasks"])
        payload = {"status": "complete" if complete else "in_progress", "default_task": registry["default_task"],
                   "updated_at": datetime.now(timezone.utc).isoformat(), "models": delivered}
        temporary = delivery_file.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        temporary.replace(delivery_file)
        if complete or not args.wait:
            break
        if registry.get("status") == "incomplete":
            raise SystemExit("Training campaign has failed models; review registry and logs")
        time.sleep(20)


if __name__ == "__main__":
    main()
