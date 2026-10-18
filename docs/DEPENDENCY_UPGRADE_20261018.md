# PON/Splitter 依赖扫描与分批升级记录

日期：2026-10-18（Asia/Shanghai）。升级前计划见 `UPGRADE_PLAN.md`；机器可读证据见 `RESULTS.json`。状态：**本地升级候选通过可用测试，正式训练环境替换仍受缺失资产阻塞**。

## 扫描范围与依赖图

检查本机项目253个Python文件、11份依赖声明，覆盖当前训练验证、拓扑、缓存、全网评价、监控、趋势导出、展示及历史研究模块；没有修改无关Downloads项目。GitHub基准main为 `21fdf360ae4aab74f9b66003d7b8c1e43792b5a7`，其中仍只有交接文档。

直接外部import包括numpy、pandas、sklearn、scipy、joblib、threadpoolctl、torch、tensorboard、psutil；matplotlib仅出现在旧事件聚类绘图脚本。tabulate由pandas的Markdown导出间接调用，已在深度分支声明。`groupom`、`omcoverage`是项目内模块；拓扑API客户端使用标准库urllib/sqlite，本轮没有因为本机装有requests/openpyxl就将它们加入项目运行依赖。

依赖关系与每个import的位置保存在 `evidence/source_inventory.json`。最终32个实际安装包及其传递边在 `evidence/final-inspect.json`，固定版本见 `evidence/final-freeze.txt`，下载文件哈希见 `locks/`。主要关系为：

```text
验证/历史模型 → pandas → numpy + python-dateutil → six
             → scikit-learn → scipy + numpy + joblib + threadpoolctl + narwhals
                                           joblib → cloudpickle
监控 → TensorBoard → numpy + grpcio + protobuf + werkzeug + pillow + markdown 等
     → psutil
深度分支 → torch → filelock + sympy + networkx + jinja2 + fsspec 等
趋势图 → 已内置的ECharts6.1.0
拓扑/回放服务 → Python标准库；raw解压另依赖服务器lzop
```

## 版本处置

“之前”来自本机Python3.9.0观察结果，不能当作服务器安装清单。

|依赖|之前/原声明|已验证候选|风险与处置|
|---|---|---|---|
|numpy|本机1.23.4；最低允许1.20|2.4.6|Breaking Change：NumPy2 ABI/类型规则。最新2.5.4要求Python>=3.12，服务器3.11轨道暂不采用。|
|pandas|本机1.5.1；最低允许1.3|3.0.6|Breaking Change：默认字符串类型、时间精度、Copy-on-Write等。新旧本地环境均回归。|
|scikit-learn|本机1.1.3；最低允许1.0|1.9.1|修复旧允许版本的安全问题；分类器标签及LR弃用参数需适配。旧pickle跨版本加载不受支持。|
|scipy|本机1.9.3；最低允许1.9|1.17.1|修复已知旧版本问题。最新1.18.1要求Python>=3.12，采用3.11可解析版本。|
|joblib|本机1.2.0|1.6.0|新版本要求更高Python并新增cloudpickle传递依赖，已锁定；不能使旧sklearn模型跨版本受支持。|
|threadpoolctl|本机3.1.0|3.7.0|无项目API改动；测试验证线程限制路径。|
|tensorboard|本机2.10.1；最低允许2.9|2.21.0|独立可选监控环境升级，真实事件写入和读取测试通过。|
|psutil|本机未装；原允许>=5.9|7.2.2|新增安装并固定可选依赖，监控测试通过；跨大版本只批准本机已测平台候选。|
|torch|本机未装；原允许>=2.0|2.14.1|CPU候选安装；老下限允许多个有漏洞版本。既有四类网络的CPU前向/反向测试通过；Linux/GPU未验证。|
|tabulate|本机未装；原允许>=0.9|0.10.0|随深度分支安装并固定，未改变报告定义。|
|matplotlib|旧单独绘图脚本未声明|上游3.11.2已登记|不属于当前模型必需栈；旧绘图脚本没有对应集成测试，未将它强行加入当前训练环境。|
|ECharts|两份内置6.1.0|6.1.0|上游最新正式版相同，两份SHA-256一致，无需替换。|

## 安全审计

- 对本机实际观察到的7个旧项目相关包检查：去重后为2项公告，scikit-learn的CVE-2024-5206、SciPy的CVE-2023-25399。sklearn公告涉及TF-IDF敏感token保留，扫描未发现项目使用该路径；不能把包版本匹配直接称为项目已可被利用。
- 对11份requirements最低允许版本检查：原始工具返回34条记录，去重后28项，涉及numpy、sklearn、scipy、torch。它们是**允许下限的风险**，不是证明服务器装有28项漏洞。完整ID、描述和修复版本保存在 `evidence/audit-admitted-minima.json`。
- 第1批实际监控环境、第2批科学栈环境、含CPU深度依赖的最终32包环境，安全扫描均未发现已知漏洞；最终没有跳过无法查询的包。报告见 `audit-monitor-after.json`、`audit-core-after.json`、`audit-final-after.json`。`pip check`亦通过。
- 审计工具使用pip-audit2.10.1，查询PyPI安全公告；“未发现已知漏洞”不覆盖操作系统或未识别的原生库漏洞。NumPy/SciPy本机链接Accelerate，构建信息已保存；服务器OpenSSL、lzop、glibc和实际包版本尚无法核查。

旧的全局Python环境保留用于原模型复现；新版32包在独立候选环境中运行。不能据此宣称服务器或旧全局环境已经完成漏洞修补。

## 最小兼容修复

1. 修正原包六月测试夹具：复杂模型门槛只接收March/April/July三行，June继续仅敏感性分析。此项应用于本地工作副本，原ZIP保留。
2. 候选MLP从 `BaseEstimator, ClassifierMixin` 改为 `ClassifierMixin, BaseEstimator`。新版sklearn此前将其判为非分类器；新增接口回归测试检查它及其Pipeline仍被识别为分类器。
3. 候选的模型后端和3份现行training_protocol副本移除显式 `penalty='l2'`，保持各版本默认L2语义和原C/权重/停止配置。原参数在sklearn1.8弃用、1.10移除。
4. 序列化/分块一致性测试改为拆分行索引后用iloc取DataFrame，避免依赖 `np.array_split(DataFrame)` 的旧类型包装行为。
5. 为监控固定直接依赖；为科学栈和深度分支生成独立候选的固定依赖及平台哈希锁。

没有变更标签、特征、样本选择、模型网格、损失、排名规则或原模型权重。测试不完整的引擎路径没有用假实现替代。旧实验合同不添加放行迁移；候选需要新输出目录。

## 分批测试记录

|阶段|结果|
|---|---|
|首次基线|发现已知过期六月夹具；展示服务因沙箱禁止绑定localhost未运行。修正夹具、在允许本地端口的环境重跑后，146项中141项通过、5项跳过。|
|第1批监控|38/38通过（含真实TensorBoard写读）；其余108项中103项通过、5项跳过。安全审计和pip check通过。|
|第2批初跑|定位测试分块行为变化；候选包还缺一项真实冻结输入测试所需数据。本机只读引用原输入修复测试环境，不复制或伪造数据。|
|第2批修复后|新增分类器标签测试后，共147项；142通过、5跳过。FutureWarning视为错误的全套回归也通过。必要修复在原依赖环境中亦得到相同通过结果。|
|第3批CPU深度|147项中143项通过、4项因缺旧引擎跳过；四类既有网络前向/反向通过，FutureWarning视为错误；最终32包安全审计及pip check通过。|
|历史模块补查|原环境284项中283通过、1项36天合成回放默认跳过；新环境启用慢测试后的最终结果见下文。|

新环境历史12套测试共 **284/284通过，0项跳过**，其中36天合成连续回放和续跑用时约61秒。加上当前模块，合计431项：427项通过、4项因缺失旧引擎而跳过；历史套件包含多个版本的重复测试，不能解读为431份独立泛化证据。

日志逐套保存，不能把多次运行同一测试累加成独立证据。当前测试包括真实冻结事件数台账核对和合成模型/缓存测试；不代表真实全网July或August回放已完成。另对5个导出/展示CLI做了help/import检查，候选Python源码AST检查通过。

## 剩余问题和发布门槛

1. 用户确认没有旧引擎目录或SSH入口，因此4项端到端集成测试仍无法执行。候选正式替换被该门槛阻塞。
2. 缺少真实模型/缓存/raw，无法核对旧权重跨环境、完整特征与TopK一致性或全月回放。新sklearn环境应按冻结方案重训；不直接用它加载旧pickle并续写旧run。
3. 本地运行平台为Python3.12.14 / macOS ARM64。Linux3.11版本和wheel已解析锁定，实际服务器Python补丁、glibc及GPU需另行验证。MacOS哈希锁需macOS14+，不能给Linux套用。
4. 历史源码保留作原实验记录；未提供的服务器引擎、真实外部API契约、原生/系统依赖及独立绘图脚本不能凭此记录宣称完成升级。

交付候选源码、最小补丁、平台锁、测试和安全原始证据。该记录不批准自动替换现有模型。

## 上游依据

- [各包PyPI元数据](https://pypi.org/)：实际查询URL及版本逐项保存在 `evidence/registry_metadata.json`。
- [NumPy2迁移说明](https://numpy.org/doc/stable/numpy_2_0_migration_guide.html)：ABI及类型兼容变化。
- [pandas3变更](https://pandas.pydata.org/docs/whatsnew/v3.0.0.html)：字符串类型、时间分辨率和Copy-on-Write。
- [sklearn模型持久化](https://scikit-learn.org/stable/model_persistence.html)：跨版本模型加载不受支持及pickle的信任边界。
- [LogisticRegression参数文档](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)：penalty弃用及替代语义。
- [ClassifierMixin](https://scikit-learn.org/stable/modules/generated/sklearn.base.ClassifierMixin.html)：混入类应位于BaseEstimator左侧。
- [sklearn公告CVE-2024-5206](https://github.com/advisories/GHSA-jw8x-6495-233v)、[PyTorch安全公告](https://github.com/pytorch/pytorch/security/advisories)：结合扫描器记录评估实际可达性。
- [Apache ECharts6.1.0](https://github.com/apache/echarts/releases/tag/6.1.0)：当前上游正式版本与安全修补。
