# PON/Splitter 依赖升级计划

日期：2026-10-18（Asia/Shanghai）。计划先于代码和运行依赖变更生成。

## 范围与事实

已扫描本机项目当前模块及历史源码，共253个Python文件、11份requirements声明；不涉及Downloads中无关项目。GitHub main `21fdf360ae4aab74f9b66003d7b8c1e43792b5a7`只有文档。历史快照、review结果、模型权重和缓存不做批量重写。

用户确认没有完整旧引擎目录或SSH入口。训练验证模块4项集成测试因此无法运行。它们必须明确保留为未验证；本机测试成功不能批准服务器替换或声称真实回放通过。

本机原Python3.9.0环境观察到numpy1.23.4、pandas1.5.1、scikit-learn1.1.3、scipy1.9.3、joblib1.2.0、threadpoolctl3.1.0、tensorboard2.10.1；不是服务器版本清单。现有声明不锁版本，不能推断服务器实际安装版本。

## 批次顺序

|批次|变更|风险与验收|
|---|---|---|
|0|修正六月协议更新后仍含四个月的过期测试夹具；建立完整模块测试基线|只改测试数据，不改模型政策。重跑全部8套可用模块测试。localhost测试需允许绑定临时本地端口。|
|1|独立环境升级TensorBoard2.21.0、psutil7.2.2及解析到的传递依赖，固定版本和哈希|监控是独立可选组件。完整监控测试及真实TensorBoard写入/读取、pip check、安全扫描通过后更新依赖声明。|
|2|科学栈独立候选环境：先解析Python3.11服务器兼容版本，再在可用Python3.12运行完整本地测试；按失败定位pandas/sklearn废弃API|NumPy2 ABI、pandas3类型/时间解析/Copy-on-Write、sklearn参数变化及模型pickle版本不兼容属于Breaking Change。只发布明确标注的新环境候选；真实旧模型与缺失引擎未通过则不得用于原run续跑。|
|3|CPU深度学习分支升级torch与tabulate，运行包含CNN/LSTM/GNN的现有全部本地测试|避免默认拉取Linux CUDA依赖。仅锁定实际测试平台；Linux/GPU另需原环境集成验证。|
|4|记录全部依赖图、过期/漏洞/废弃API、每批测试及剩余门槛，生成可审核升级包|不包含数据、权重、API认证或venv。区分已应用、候选通过、因缺少资产阻塞。|

每批测试失败先定位根因；修复后重跑该批完整测试。不可用的4项引擎集成测试不计为通过，不能绕过其生产发布门槛。每批保存原始日志、解析报告、pip freeze、pip check及pip-audit输出。

## 已知安全与版本结论

- 本机观察版本审计返回3条记录，其中scikit-learn的同一条公告重复返回；去重后为2项：CVE-2024-5206（sklearn TF-IDF敏感token保留，>=1.5.0修复；当前项目未发现使用该路径）与CVE-2023-25399（SciPy对象查找内存问题，>=1.10.0修复）。原始审计JSON保留，不将重复记录算成不同漏洞。
- PyPI观察的最新稳定版本：numpy2.5.4（Python>=3.12）、pandas3.0.6（>=3.11）、sklearn1.9.1（>=3.11）、scipy1.18.1（>=3.12）、joblib1.6.0、threadpoolctl3.7.0、torch2.14.1、tabulate0.10.0、tensorboard2.21.0、psutil7.2.2、matplotlib3.11.2。版本证据保存于evidence/registry_metadata.json。
- 因服务器此前使用Python3.11，不能直接把numpy2.5/scipy1.18锁定给服务器。须解析3.11兼容轨道，并注明本机3.12测试与服务器3.11验证的差别。
- pickle/joblib本身允许执行代码；只加载受控的模型/缓存。版本升级不能使未知来源的pickle安全，亦不能保证旧sklearn权重跨版本可读。
- 旧历史脚本的matplotlib只做依赖发现，不随当前训练必需依赖安装；API拓扑模块主要使用标准库urllib/sqlite，不凭机器安装包推断它依赖requests/openpyxl。

## 最终交付要求

新依赖声明、平台/运行时标注的锁文件、变更补丁和源码哈希、完整测试日志、漏洞前后对比及剩余问题。旧模型原run继续使用原环境；新科学栈必须使用新输出目录，等待旧引擎和真实模型/特征一致性验证。
