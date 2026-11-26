# 正式模型

四数据集八个正式模型已于 2026-11-26 全部训练和验收完成。

请使用 [release.json](release.json) 与 [完整交付表](RELEASE.md)。默认模型为 Patent-US transductive。

`registry.json`、`delivery.json` 是本地运行记录；`release.json` 是固定交付索引。`preview/` 仅保留历史接入预览。

每个 `<task>/` 为完整独立模型，`deployment_packages/<task>_v1.tar.gz` 包含代码、依赖和模型。大文件不上传 Git；部署时复制资产并核对 SHA256。
