# 八个正式推理模型交付

完成日期：2026-11-26。8/8 训练、导出、独立推理和最终文件验收均通过。

默认模型为 Patent-US transductive。使用 `DHCTool.from_registry('models/release.json')` 加载；指定 task 可切换其他模型。

|任务|最佳 epoch|验证 MRR|测试 MRR|测试 AP|参数数|
|---|---:|---:|---:|---:|---:|
|aminer_paper_citation_edge_inductive|2|0.676516|0.779793|0.532705|1,030,338|
|aminer_paper_citation_edge_transductive|9|0.706587|0.782653|0.540643|1,030,338|
|dblp_edge_inductive|13|0.627124|0.850258|0.623200|1,027,753|
|dblp_edge_transductive|9|0.601266|0.499771|0.275417|1,027,753|
|patent_us_edge_org_codeIII_inductive|5|0.995641|1.000000|0.990619|1,108,115|
|patent_us_edge_org_codeIII_transductive|12|0.996622|0.996604|0.989890|1,108,115|
|thgl_software_edge_inductive|5|0.764521|0.556979|0.227227|1,027,402|
|thgl_software_edge_transductive|1|0.785201|0.822022|0.621618|1,027,402|

每个模型目录均含全部参数、静态特征、完整记忆及消息缓存、构造配置、可用业务映射和校验值。
独立应用归档位于 `deployment_packages/<task>_v1.tar.gz`，附 `.sha256`；解压后不需要研究数据或训练结果目录。

这里的最优指每个新训练运行在预算内按 validation MRR 选出的最佳 epoch，不宣称全局最优或历史指标逐位复现。
Patent-US inductive 已去除旧 train/test 重叠；该任务测试仅 53 个监督事件，MRR=1.0 不应解读为大规模泛化保证。

全部模型的独立 CLI、HTTP、重复查询与错误输入检查见各模型 verification.json；文件哈希、参数覆盖及验证集选优复核见 `repro/deployment_final_acceptance.json`。
大型模型文件按项目约定保留本地。GitHub 索引不能替代模型资产；迁移应用时需复制选定目录或独立归档。
