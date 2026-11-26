# 将完整 DHC 模型接入其他应用

**2026-11-26 正式交付：8/8 模型均完成训练、验证集选优、完整状态导出、独立 CLI/HTTP 测试和文件验收。请使用 `models/release.json` 的正式模型；第4轮预览仅保留作历史记录。**

本次补齐范围为四个论文数据集的八个任务：Patent-US、AMiner citation、DBLP、THGL-software，各有 inductive/transductive。默认业务模型是 Patent-US transductive 的组织→CodeIII 分类边预测。

## 确认模型状态

`models/registry.json` 逐项记录训练、导出、验证状态。只有 `status="ready"` 的模型完成了完整权重检查、独立进程加载和 HTTP 验证。`queued/training/exporting/verifying/failed` 都不能被当作完成；加载入口会明确拒绝。

新训练沿用 `repro/best_validation.json` 对应的超参数，以新运行的 validation MRR 选择最佳 epoch；不依据 test 指标选择。`registry.json` 和各模型 manifest 记录实际 best_epoch、best_val、test 与 checkpoint SHA256。这里的“最优”指该配置、本次训练预算内验证集最优，不是所有可能模型的全局最优，也不宣称历史测试数值被逐位复现。

旧的真实数据 checkpoint 缺少已训练的 node-type embedding，不能通过随机初始化或把其他运行的权重拼进去精确恢复。它们继续保留作为历史记录；新的部署包只来自完整参数的新训练。Patent-US inductive 使用去重后的独立数据副本，旧历史文件未被覆盖。

## 部署包内容

每个 `models/<task>/` 包含：

- `model.pt`：所有模型参数、静态节点特征/类型、节点/关系/社区/TGN 记忆、最近邻状态、事件计数和 TGN 消息缓存。
- `parameters.pt`：单独导出的全部神经网络参数，方便核查与迁移；它本身不包含该图的静态特征和动态记忆，完整推理仍使用整个部署包。
- `manifest.json`：精确构造参数、训练配置、验证选择结果、版本、历史水位、校验值，以及通过实际数据核对的事件特征归一化参数。
- `entities.json`：业务 ID 字典及关系模式；Patent-US 提供 `org:<orgID>`、`codeIII:<分类代码>` 等映射。其他数据源未保存完整业务映射时，使用内部图 ID，不能假定业务编号等于图 ID。
- `example_request.json`：从该任务真实节点和关系构造的类型一致的请求示例。

部署快照只重放 train+validation，不包含 test 事件状态。加载包不需要原始数据、训练 `.pt`、`results/` 目录，也不需要每次重新 replay。文件校验后使用 `strict=True` 加载全部参数与缓冲区，不容许漏参后继续运行。

## Python 应用

先安装项目代码和推理依赖：

```bash
pip install -r requirements-inference.txt
pip install -e . --no-deps
```

加载默认模型：

```python
from inference import DHCTool

tool = DHCTool.from_registry("/absolute/path/models/release.json", device="cpu")
```

或者只复制一个模型目录并直接加载，路径与原研究项目无关：

```python
import json
from pathlib import Path
from inference import DHCTool

bundle = Path("/my_application/assets/dhc_model")
tool = DHCTool.from_bundle(bundle, device="cpu")  # 或 cuda:0
request = json.loads((bundle / "example_request.json").read_text())
result = tool.rank_links(**request)
```

应用启动时加载一次并复用实例，避免重复加载数百 MB 状态。`rank_links` 只读；并发调用与事件写入由实例锁串行化。分数包含 logit 和 sigmoid_score，后者不是经校准的现实概率。输入 ID 必须属于该固定图词表，时间戳必须使用训练数据的时间单位且不早于历史水位。

有业务映射的 Patent-US 可调用：

```python
info = tool.entity_info
org_key = next(key for key, row in info["entities"].items() if row["type"] == "org")
code_keys = [key for key, row in info["entities"].items() if row["type"] == "codeIII"][:20]
result = tool.rank_entities(org_key, code_keys, "org_codeIII", tool.watermark, top_k=5)
```

## HTTP 接入

```bash
python -m inference.server --bundle models/patent_us_edge_org_codeIII_transductive --port 8765
python examples/http_client.py --bundle models/patent_us_edge_org_codeIII_transductive
```

接口为 `GET /health`、`GET /metadata`、`POST /rank_links`、`POST /rank_entities`。POST 请求字段与 Python 方法一致，成功返回 `{"ok":true,"result":...}`；参数错误返回 HTTP 400。

服务默认绑定本机 `127.0.0.1`，可以由其他应用直接调用。跨机器接入可用 `--host` 指定监听地址，并在应用现有 API 网关中配置访问控制。默认不开放事件写入；只有业务入口确认需要时才附加 `--allow-observe` 启用 `POST /observe`。

## 观察真实事件与保存会话

```python
tool.observe(source_id=source, destination_id=destination,
             relation_id=relation, timestamp=confirmed_event_time)
tool.export_bundle("/my_application/checkpoints/session_001")
```

包内存在经过验证的编码器时，可根据原始同单位时间、关系和节点类型自动生成边特征；否则必须显式提供 `edge_features`。不能把预测候选写入状态。上下文关系的真实事件也应按时间进入。新会话包同时保存消息缓存和事件计数，重启后可以继续一致更新；不只保存训练参数。

节点静态特征和业务词表固定。新增实体或新的关系类型需要重新准备图和训练，不能用任意新业务 ID 请求现有模型。训练使用 float32 时间并在 TGN 内转整数，应沿用其原粒度，不能把这些模型当作任意高精度时间系统。

## 导出、验证与打包

```bash
python tools/export_inference_bundle.py --run-dir results/your_completed_run --output models/your_task --device cuda:0
python tools/verify_inference_bundle.py --bundle models/your_task --output repro/your_task_verification.json
python tools/package_inference_bundle.py --bundle models/your_task --output deployment_packages/your_task.tar.gz
```

验证会比较重复查询、独立进程 CLI 和真实 HTTP 接口的结果；隔离进程中只有运行时代码和指定模型包，没有研究数据目录。打包的 tar.gz 包含 `dhc/`、`inference/`、`model/`、最小依赖和本文档。解压后在目录内安装 `requirements.txt`，运行 `python -m inference.server --bundle model` 即可；不需要复制整个 62 GB 研究项目。

模型二进制和完整 ID 表仍按项目约定保留本地，大文件不进入 Git。GitHub 代码仓库不能替代模型文件交付；转移到另一台机器时，须一起复制选定模型目录或 tar.gz，并核对 SHA256。

## 历史接入预览（正式交付不再使用）

正式八任务训练进行期间，可以先使用 `models/preview/patent_us_transductive`，或 `DHCTool.from_registry("models/preview/registry.json")` 接入应用。
这是本次真实训练第 4 轮的 best-so-far 快照，验证 MRR 日志值为 0.996588，已通过实际独立推理；它的 manifest 明确标记 provisional，不代表 8 个正式模型训练结束，也不复用旧测试指标。
