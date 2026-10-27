# v1.1 S3 冠军列顺序兼容修复

问题来源：用户在服务器执行 prepare，报 `Champion input differs from frozen A schema: S3`。此时尚未写入新实验的 `feature_contract.json`，没有开始拟合或回放。本修复只更新新实验代码，原模型、样本与缓存不变。

## 已确认根因

两份之前回传的验证 review ZIP 中，S3 都是相同的 186 列，没有缺列或重复列，但按每个指标的 affected、peer、contrast 交错排列。S2 的 affected62 过滤后顺序一致。旧 `feature_row` 在指标循环里依次写入三个通道，原验证框架及 backend 保留该输入顺序；新批处理 `BASE_COLUMNS` 按通道分组排列。

S3 原模型列顺序哈希（旧 backend 的 JSON 算法）为：

`d2a4357cc087edc99c713cb80f27b76bd36688e47a7911304da5f6aaed6efe7e`

与两份 selection 中冠军的训练审计哈希精确一致。证据、文件 SHA 与示例列见 `SOURCE_COLUMN_ORDER_EVIDENCE_20261027.json`。该证据来自历史审核文件；当前服务器真实模型在修复版 prepare 中仍需核验。

v1 的错误是将提取器输出列序等同于模型训练输入列序。这不是特征计算公式或事件标签的问题。仅把断言改成集合比较不够：若之后给 A 写入新的 columns 顺序，却保留原 pipeline 权重，会导致错误输入或静默错分。

## 修复实现

- 特征矩阵保留原批处理布局；模型输入列序独立冻结。
- prepare 对全部折及 preaug 读取实际原模型列序，验证完整列集合、唯一性、pipeline 输入名/宽度及训练审计列哈希，并要求各折一致。
- A 保留实际 pipeline、原 columns 和系数；B/C/D 采用同一基础列顺序，C/D 追加明确顺序的质量列。
- 训练、检查点恢复、模型加载及独立模型包读取均使用冻结的实际顺序。模型分数计算按列名取列。
- 没有放松缺列、额外列、重复列、输入名顺序冲突或审计哈希冲突的拒绝检查。

## 验证结果与限制

32 项完整本地测试通过，日志见 `LOCAL_TESTS_V1_1_20261027.txt`。新增回归包含历史 S3 列哈希、真实 sklearn 交错顺序 pipeline、完整模拟 prepare、原 A 分数与系数逐值一致、同样本 B–D 训练、续跑、独立新进程加载，以及错误重写 columns 的拒绝。另行只读审查并独立执行其中 24 项相关测试通过，未发现修复范围内的阻断。

未连接服务器，不能声称当前服务器 prepare 或真实模型覆盖率已经通过。旧 24 项本地日志和 144 对象数学一致性报告作为 v1 历史记录保留。

## 用户恢复步骤

将 v1.1 ZIP 中的 `splitter_feature_contract_experiment/` 覆盖到原工作根目录，再运行原 prepare 命令。该次失败通常未创建输出契约，可以继续使用 `run_feature_contract_v1`。如果已有成功的 `feature_contract.json`，保持原目录只读并为 v1.1 使用新输出，不能删契约混用旧结果。prepare 通过后，继续原 screen 命令。
