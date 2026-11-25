#!/usr/bin/env python3
"""Train, select by validation, export, and verify the eight paper-task models."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TASKS = [f"{prefix}_{mode}" for prefix in ["patent_us_edge_org_codeIII", "aminer_paper_citation_edge",
                                          "dblp_edge", "thgl_software_edge"]
         for mode in ["inductive", "transductive"]]


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_corrected_patent():
    """Rebuild only the overlapping task; preserve all archived data and metrics."""
    destination = ROOT / "data/deployment/patent_us_edge_org_codeIII_inductive.pt"
    if destination.exists():
        return destination
    import torch
    sys.path.insert(0, str(ROOT / "scripts/experiments"))
    from run_patent_preprocessing import build_task_views
    original = torch.load(ROOT / "data/processed/patent_us_unified.pt", map_location="cpu")
    task = build_task_views(original)["edge_org_codeIII_inductive"]
    joined = torch.cat([task["split"][key] for key in ["train", "val", "test"]])
    if joined.unique().numel() != joined.numel():
        raise ValueError("Corrected Patent-US split is still overlapping")
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(task, destination)
    return destination


def train_command(config, output, data, gpu):
    values = config["run_args"].copy()
    values.update(data=str(data), out_dir=str(output), gpu_id=gpu, monitor_metric="val_mrr")
    command = [sys.executable, "-m", "dhc.train.run_train"]
    for key, value in values.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                command.append(flag)
        else:
            command.extend([flag, str(value)])
    return command, values


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--existing-patent-pid", type=int)
    parser.add_argument("--gpu-1-slots", type=int, default=3)
    parser.add_argument("--gpu-2-slots", type=int, default=2)
    parser.add_argument("--timeout-hours", type=float, default=8)
    args = parser.parse_args()
    registry = ROOT / "models/registry.json"
    registry.parent.mkdir(exist_ok=True)
    campaign = ROOT / "results/deployment_training"
    campaign.mkdir(parents=True, exist_ok=True)
    index = json.loads((ROOT / "repro/best_validation.json").read_text())
    corrected = prepare_corrected_patent()
    report = {"format_version": 1, "started_at": timestamp(), "selection": "validation MRR, original selected hyperparameters",
              "default_task": "patent_us_edge_org_codeIII_transductive", "tasks": {}}
    jobs = []
    for task in TASKS:
        config = json.loads((ROOT / index[task]["config"]).read_text())
        output = campaign / task
        gpu = 2 if task.startswith("thgl_software") else 1
        if task == report["default_task"] and args.existing_patent_pid:
            output = ROOT / "results/reproduced" / Path(index[task]["config"]).stem
        data = corrected if task == "patent_us_edge_org_codeIII_inductive" else ROOT / config["run_args"]["data"]
        command, values = train_command(config, output, data, gpu)
        job = {"task": task, "gpu": gpu, "output": output, "command": command, "phase": "queued"}
        report["tasks"][task] = {"status": "queued", "config": index[task]["config"], "data": str(data.relative_to(ROOT)),
                                 "run_directory": str(output.relative_to(ROOT)), "run_args": values,
                                 "historical_metrics_are_not_reused": True,
                                 "corrected_split": task == "patent_us_edge_org_codeIII_inductive"}
        if task == report["default_task"] and args.existing_patent_pid:
            job.update(phase="training", external_pid=args.existing_patent_pid, start=time.time())
            report["tasks"][task].update(status="training", pid=args.existing_patent_pid)
        jobs.append(job)
    # Start the longest tasks first; respect the already-running default model.
    jobs.sort(key=lambda job: (not job["task"].startswith("thgl_software"),
                               not job["task"].startswith("aminer")))
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    while any(job["phase"] not in {"ready", "failed"} for job in jobs):
        for job in jobs:
            task = job["task"]
            record = report["tasks"][task]
            if job["phase"] in {"ready", "failed", "queued"}:
                continue
            if time.time() - job["start"] > args.timeout_hours * 3600:
                # Advisory only: do not terminate a user's running training process.
                record["timeout_advisory"] = "Exceeded expected runtime; process is still monitored"
            if "process" in job:
                code = job["process"].poll()
            else:
                try:
                    os.kill(job["external_pid"], 0)
                    code = None
                except ProcessLookupError:
                    code = 0 if (job["output"] / "metrics.json").exists() else 1
            if code is None:
                continue
            if code != 0:
                job["phase"] = "failed"
                record.update(status="failed", phase=record.get("status"), exit_code=code, ended_at=timestamp())
                print(f"FAILED {task}: {record}", flush=True)
                continue
            if job["phase"] == "training":
                metrics = json.loads((job["output"] / "metrics.json").read_text())
                record.update(best_epoch=metrics["best_epoch"], best_val=metrics["best_val"], test=metrics["test"])
                bundle = ROOT / "models" / task
                command = [sys.executable, "tools/export_inference_bundle.py", "--run-dir", str(job["output"]),
                           "--output", str(bundle), "--device", f"cuda:{job['gpu']}"]
                job["phase"] = "exporting"
                record["bundle_directory"] = str(bundle.relative_to(ROOT))
                record["bundle"] = task
            elif job["phase"] == "exporting":
                command = [sys.executable, "tools/verify_inference_bundle.py", "--bundle", record["bundle_directory"],
                           "--output", str(campaign / f"{task}_verification.json")]
                job["phase"] = "verifying"
            else:
                job["phase"] = "ready"
                record.update(status="ready", ended_at=timestamp(),
                              verification=str((campaign / f"{task}_verification.json").relative_to(ROOT)))
                print(f"READY {task}", flush=True)
                continue
            log = (campaign / f"{task}_{job['phase']}.log").open("w")
            job["process"] = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            log.close()
            job["start"] = time.time()
            record.update(status=job["phase"], pid=job["process"].pid)
        for gpu, slots in [(1, args.gpu_1_slots), (2, args.gpu_2_slots)]:
            occupied = sum(job["gpu"] == gpu and job["phase"] not in {"queued", "ready", "failed"} for job in jobs)
            for job in jobs:
                if occupied >= slots:
                    break
                if job["gpu"] != gpu or job["phase"] != "queued":
                    continue
                log = (campaign / f"{job['task']}_training.log").open("w")
                job["process"] = subprocess.Popen(job["command"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                log.close()
                job.update(phase="training", start=time.time())
                report["tasks"][job["task"]].update(status="training", pid=job["process"].pid, started_at=timestamp())
                occupied += 1
                print(f"START {job['task']} GPU={gpu} PID={job['process'].pid}", flush=True)
        report["updated_at"] = timestamp()
        write_json(registry, report)
        time.sleep(20)
    report["ended_at"] = timestamp()
    report["status"] = "complete" if all(job["phase"] == "ready" for job in jobs) else "incomplete"
    write_json(registry, report)
    if report["status"] != "complete":
        raise SystemExit("One or more deployment models failed; inspect registry.json and logs")


if __name__ == "__main__":
    main()
