# ICONIP DHC: 动态异构关系与社区记忆

独立研究归档与可运行复现项目。原始来源为 `dyn_relation_memory`，整理日期 2026-11-09。
本地归档包含原代码、全部已存在的处理数据、历史模型、实验报告和原始数据副本；GitHub 版本包含源码、配置、指标与文档，大体积数据通过离线副本提供。

2026-11-26 已补齐四数据集八个正式模型，全部通过独立推理验收。固定交付索引见 `models/release.json`，完整结果见 [models/RELEASE.md](models/RELEASE.md)。完整模型包包含全部权重、静态特征、时序记忆、消息缓存及可用的业务映射，可独立移入其他应用，无需训练数据或历史 replay。默认模型为 Patent-US transductive；使用方式与交付格式见 [DEPLOYMENT.md](DEPLOYMENT.md)。

## 快速开始

```bash
cd iconip-master
python3.8 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
python tools/reproduce.py list
python tools/reproduce.py train --config repro/configs/patent_us_edge_org_codeIII_transductive__seed42.json
```

已验证的旧环境是 Python 3.8 / PyTorch 2.2.2 / PyG 2.6.1，依赖快照见 `repro/environment.txt`。如需 CUDA，先根据本机驱动安装对应 PyTorch 2.2.2，再安装其余依赖。AMiner RAR 解析需要系统命令 `unrar`；zip/csv 不需要该命令。基线各自的可选依赖见 `vendor/baselines` 内原 README 和 requirements。

## 复现层级

1. 使用本地完整副本：数据已在 `data/processed`，无需重新处理；按保存配置训练到 `results/reproduced/`。
2. 从原始数据重建：运行 `python tools/reproduce.py preprocess --dataset patent_us`，其他选项包括 patent_cn、patent_in、aminer_paper、dblp、thgl_software、thgl_github、amazon_movies。该命令覆盖该数据集的处理产物；需要保留旧数据时，请先复制项目。
3. GitHub 克隆：须把离线副本的 `raw_datasets/`、`data/`、所需 `results/*/best_model.pt` 放回相同相对路径；核对 `repro/artifact_manifest.json` 后运行。GitHub 本身不包含这些大文件。

完整步骤和验证边界见 [REPRODUCE.md](REPRODUCE.md)，架构、公式及实验结果见 [architechture.md](architechture.md)，Agent 工具使用见 [inference/README.md](inference/README.md)。

## 项目结构

| 路径 | 用途 |
|---|---|
| `dhc/` | 数据契约、模型、训练与评估 |
| `tools/reproduce.py` | 可迁移预处理与训练入口 |
| `scripts/datasets/raw_stats/` | 各原始数据统计 |
| `repro/configs/` | 从真实运行参数导出的独立配置 |
| `repro/results.csv` | 对应配置的历史测试指标 |
| `raw_datasets/` | 原始数据本地副本，Git 忽略 |
| `data/` | 统一图、任务视图、基线转换与统计 |
| `results/` | 原始全部历史实验及模型 |
| `vendor/baselines/` | 原项目使用的三套基线实现 |
| `ICONIP/` | 现有论文与表图 |
| `inference/` | Python API 和 JSON-lines Agent 适配器 |

GitHub 代码仓库：<https://github.com/JsnowyXu/iconip2026>。仓库根目录对应本地 `iconip-master/`。
