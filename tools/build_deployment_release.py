#!/usr/bin/env python3
"""Create the final eight-model release index and current standalone archives."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference.bundle import file_sha256


def main():
    registry = json.loads((ROOT / "models/registry.json").read_text())
    delivery = json.loads((ROOT / "models/delivery.json").read_text())
    acceptance = json.loads((ROOT / "repro/deployment_final_acceptance.json").read_text())
    assert registry["status"] == delivery["status"] == "complete"
    assert acceptance["status"] == "PASS" and acceptance["accepted_models"] == 8
    assert len(delivery["models"]) == len(registry["tasks"]) == 8
    # Only now, after every task is accepted, mark the documentation as final.
    readme = ROOT / "README.md"
    text = readme.read_text()
    old = "2026-11-25 推理模型补齐：四数据集八个任务的新训练与验证状态见 `models/registry.json`，只有 `ready` 可用于部署。"
    text = text.replace(old, "2026-11-26 已补齐四数据集八个正式模型，全部通过独立推理验收。固定交付索引见 `models/release.json`，完整结果见 [models/RELEASE.md](models/RELEASE.md)。")
    readme.write_text(text)
    guide = ROOT / "DEPLOYMENT.md"
    text = guide.read_text()
    text = text.replace("## 当前可用的真实模型预览", "## 历史接入预览（正式交付不再使用）")
    text = text.replace('tool = DHCTool.from_registry("/absolute/path/models/registry.json", device="cpu")',
                        'tool = DHCTool.from_registry("/absolute/path/models/release.json", device="cpu")')
    status_line = "\n**2026-11-26 正式交付：8/8 模型均完成训练、验证集选优、完整状态导出、独立 CLI/HTTP 测试和文件验收。请使用 `models/release.json` 的正式模型；第4轮预览仅保留作历史记录。**\n"
    if status_line not in text:
        text = text.replace("# 将完整 DHC 模型接入其他应用\n", "# 将完整 DHC 模型接入其他应用\n" + status_line)
    guide.write_text(text)
    release = {"format_version": 1, "status": "complete", "model_count": 8,
               "created_at": datetime.now(timezone.utc).isoformat(), "default_task": registry["default_task"],
               "selection": "best validation MRR epoch of each fresh completed run; test not used for epoch selection",
               "acceptance": "repro/deployment_final_acceptance.json", "tasks": {}}
    for task, item in sorted(delivery["models"].items()):
        directory = ROOT / item["bundle"]
        manifest = json.loads((directory / "manifest.json").read_text())
        archive = ROOT / "deployment_packages" / f"{task}_v1.tar.gz"
        if not archive.exists():
            subprocess.run([sys.executable, "tools/package_inference_bundle.py", "--bundle", str(directory),
                            "--output", str(archive)], cwd=ROOT, check=True)
        # Scan the full gzip stream and check that the archived manifest is the accepted one.
        with tarfile.open(archive) as packed:
            members = packed.getmembers()
            assert packed.getmember("model/model.pt").size == manifest["files"]["model.pt"]["bytes"]
            contents = packed.extractfile("model/manifest.json").read()
            assert hashlib.sha256(contents).hexdigest() == item["manifest_sha256"]
            names = {member.name for member in members}
            assert {"inference/server.py", "inference/agent_tool.py", "requirements.txt", "pyproject.toml"}.issubset(names)
        release["tasks"][task] = {
            "status": "ready", "bundle": task, "best_epoch": item["best_epoch"],
            "best_validation_mrr": item["best_validation_mrr"], "test": item["test"],
            "parameter_count": manifest["parameter_count"], "parameter_tensors": manifest["parameter_tensors"],
            "model_kwargs": manifest["model_kwargs"], "run_args": manifest["run_args"],
            "files": manifest["files"], "manifest_sha256": item["manifest_sha256"],
            "archive": str(archive.relative_to(ROOT)), "archive_sha256": file_sha256(archive),
            "archive_bytes": archive.stat().st_size,
            "verification": registry["tasks"][task]["verification"],
            "source_data_sha256": manifest["provenance"]["source_data_sha256"],
            "checkpoint_sha256": manifest["provenance"]["checkpoint_sha256"],
        }
        print(f"FINAL ARCHIVE {task}", flush=True)
    (ROOT / "models/release.json").write_text(json.dumps(release, indent=2, ensure_ascii=False) + "\n")
    lines = ["# 八个正式推理模型交付", "", "完成日期：2026-11-26。8/8 训练、导出、独立推理和最终文件验收均通过。",
             "", "默认模型为 Patent-US transductive。使用 `DHCTool.from_registry('models/release.json')` 加载；指定 task 可切换其他模型。",
             "", "|任务|最佳 epoch|验证 MRR|测试 MRR|测试 AP|参数数|", "|---|---:|---:|---:|---:|---:|"]
    for task, item in release["tasks"].items():
        lines.append(f"|{task}|{item['best_epoch']}|{item['best_validation_mrr']:.6f}|{item['test']['mrr']:.6f}|{item['test']['ap']:.6f}|{item['parameter_count']:,}|")
    lines += ["", "每个模型目录均含全部参数、静态特征、完整记忆及消息缓存、构造配置、可用业务映射和校验值。",
              "独立应用归档位于 `deployment_packages/<task>_v1.tar.gz`，附 `.sha256`；解压后不需要研究数据或训练结果目录。",
              "", "这里的最优指每个新训练运行在预算内按 validation MRR 选出的最佳 epoch，不宣称全局最优或历史指标逐位复现。",
              "Patent-US inductive 已去除旧 train/test 重叠；该任务测试仅 53 个监督事件，MRR=1.0 不应解读为大规模泛化保证。",
              "", "全部模型的独立 CLI、HTTP、重复查询与错误输入检查见各模型 verification.json；文件哈希、参数覆盖及验证集选优复核见 `repro/deployment_final_acceptance.json`。",
              "大型模型文件按项目约定保留本地。GitHub 索引不能替代模型资产；迁移应用时需复制选定目录或独立归档。", ""]
    (ROOT / "models/RELEASE.md").write_text("\n".join(lines))
    (ROOT / "models/README.md").write_text(
        "# 正式模型\n\n四数据集八个正式模型已于 2026-11-26 全部训练和验收完成。\n\n"
        "请使用 [release.json](release.json) 与 [完整交付表](RELEASE.md)。默认模型为 Patent-US transductive。\n\n"
        "`registry.json`、`delivery.json` 是本地运行记录；`release.json` 是固定交付索引。`preview/` 仅保留历史接入预览。\n\n"
        "每个 `<task>/` 为完整独立模型，`deployment_packages/<task>_v1.tar.gz` 包含代码、依赖和模型。大文件不上传 Git；部署时复制资产并核对 SHA256。\n")
    print("PASS: final release contains eight accepted models and eight independent archives")


if __name__ == "__main__":
    main()
