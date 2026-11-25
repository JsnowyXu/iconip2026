# 模型交付目录

当前真实 Patent-US 接入预览在 `preview/patent_us_transductive/`，已通过独立 Python/CLI/HTTP 和在线状态保存恢复验证。它是完整训练尚未结束时的第4轮 best-so-far，不能冒充八个任务的最终模型。

四数据集八个正式任务由 `tools/complete_deployment_models.py` 管理：

- patent_us_edge_org_codeIII_inductive / transductive
- aminer_paper_citation_edge_inductive / transductive
- dblp_edge_inductive / transductive
- thgl_software_edge_inductive / transductive

本地 `registry.json` 是实时状态，`delivery.json` 是已通过验证并打包的交付记录；二者由后台流程持续生成，不提交静态过期副本。运行 `python tools/deployment_status.py` 查看进度，只有 ready 可用。`tools/finalize_deployment_delivery.py --wait` 会在任务 ready 后生成独立 tar.gz。

模型二进制与完整实体字典按项目约定保留本地，通过复制整个模型目录或 deployment_packages 下的归档交给应用。GitHub 包含加载代码、配置、文档和可用的验证证据，不包含大模型状态；仅克隆源码不能代替复制模型资产。
