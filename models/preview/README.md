# 真实模型接入预览（不是八任务最终交付）

`patent_us_transductive/` 是本次真实 Patent-US transductive 训练第 4 轮的稳定最佳 checkpoint 副本。
当前最佳验证 MRR 为日志中的 0.996588（六位小数）；没有复用旧测试指标，也没有宣称完整训练已经结束。
本预览已经通过完整参数/缓冲区严格加载、文件校验、独立进程 CLI 和 HTTP 实际推理验证。

```python
from inference import DHCTool
model = DHCTool.from_registry('models/preview/registry.json')
```

也可以直接运行：

```bash
python -m inference.server --bundle models/preview/patent_us_transductive --port 8765
python examples/http_client.py --bundle models/preview/patent_us_transductive
```

模型参数共 1,108,115 个，parameters.pt 约 4.3 MiB；完整模型、静态图特征和在线记忆约 522 MiB，另有业务映射。
单独复制参数文件不能替代完整图模型；移动到其他应用时复制整个模型目录，或使用 deployment_packages 下的预览归档。

完整四数据集八任务仍由训练控制器执行，其完成情况以 `models/registry.json` 和 `models/delivery.json` 为准。
只有正式 registry 的八个任务全部 ready、delivery complete，才表示八个正式模型全部交付。

2026-11-26 更新：八个正式模型现已全部完成，正式默认模型为第12轮。请使用 `models/release.json`；本目录仅保留历史预览。
