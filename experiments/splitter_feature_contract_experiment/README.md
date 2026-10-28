# A–D 特征口径对照实验 v1.1

本轮只比较特征定义。训练沿用实际冻结的 346 个 PON、4,590 个对象及原始训练行、标签、权重；它们不是训练行数。全网用于排名评价。S2、S3 分别比较，主榜保留所有对象，另报有观测榜；没有每层每日硬限额。

| 版本 | 窗口 | 新增质量字段 | S2 输入 | S3 输入 |
| --- | --- | --- | --- | --- |
| A | 原实现 `(left,right]` | 无 | affected 62 | availability 186 |
| B | 修正 `[left,right)` | 无 | 62 | 186 |
| C | 原实现 | 有 | 90 | 270 |
| D | 修正 | 有 | 90 | 270 |

原实现最近一小时仅取 T−45/T−30/T−15 三点，覆盖率分母仍为四。修正版取 T−60/T−45/T−30/T−15 四点，各窗口不重叠，最近六小时取满 24 点。所有版本历史基准保持每 ONU 的 T−24h 至 T−6h15m 的有限计数中位数；当前计数减自身基准，保留负偏差。负偏差只能称为疑似重置/低于基准，不能当作已证实的相邻时刻计数器重置。

新增每 cohort 28 列：4 列历史基准支持度，四个窗口各 6 列数值/配对有效率、末时隙可用率、有效计数及有效偏差距今时间。affected/peer/contrast 共 84 列。原正/负偏差比例的分母仍为 present ONU 数，不悄悄改为有效配对数。没有报送、报送但计数为空、计数存在但历史基准为空，保持可区分；缺失不补为正常。

A 直接复用每折实际冻结冠军，不重新调参。B–D 读取同一冠军配置（预期 S2 C=.001 / S3 C=.0001，以实际模型、列和配置核对为准），固定正例策略、CPU LR、标准化/填补和停止参数，不做新 C 网格。模型结构、标签扩展、full/traffic 原始指标均不混入本轮。

## v1.1：修复 S3 原模型列顺序兼容

若 v1 的 prepare 报 `Champion input differs from frozen A schema: S3`，原因是旧 S3 模型按“每个指标的 affected/peer/contrast”交错输入，而批处理提取器按三个通道分组输出。两者是相同的 186 个列名，但顺序不同。v1 错把提取器的输出布局当作原模型训练顺序。

v1.1 从已验证的原模型冻结实际输入顺序，核对 pipeline 记录的输入名、列数与原训练审计列哈希，并在所有折、训练/续跑及独立加载中一致使用。A 保留原 pipeline、权重和 columns；B/C/D 按同样的原始基础列顺序训练，C/D 仅在尾部追加质量列。按列名取特征，不能只将检查改为集合相等后重写原模型 columns。

替换本代码目录中的文件即可，旧模型/缓存无需改动。这次错误在写入 `feature_contract.json` 前发生，通常可以直接重跑原 prepare 命令；如果其他运行已成功冻结该文件，请保留已有结果，改用新的输出目录，不删除契约。版本修复详情见 `COLUMN_ORDER_FIX_AUDIT_20261027.md`。

## 安装位置

把 ZIP 中 `splitter_feature_contract_experiment/` 整个目录放在原服务器工作根目录：

```text
/home/dt/pon-fault-prediction/work/kc_new/full_network_reverse_relation_store_bundle/
  splitter_feature_contract_experiment/     # 新增
  splitter_model_validation/                # 已有，保持原样
  splitter_next_experiments/                 # 已有，保持原样
  splitter_followup_experiments/             # 已有，保持原样
  run_splitter_model_validation_v1/          # 已有冻结训练行/选择/折模型
  run_splitter_next_m1_v1/                   # 已有 M1 的 preaug 冠军
  run_feature_contract_v1/                   # 新结果
```

使用当前原模型能够成功加载的 Python/numpy/pandas/sklearn 环境；不升级原运行环境。脚本默认 2 个评分 worker，允许 1–4 个，数值计算线程限制为 1。训练按阶段串行，避免扩大 CPU/内存预算。不联网、不调用拓扑 API、不扫描 raw；读取已有 offline/present 缓存。

## Windows 中转后上传 Linux

主运行命令直接使用 Python，避免 Shell 脚本因 CRLF 报 `set: pipefail: invalid option name`。仓库根的 `.gitattributes`/`.editorconfig` 规定后续源码 LF、UTF-8 无 BOM；编辑器和上传工具仍可能改写，详细流程及独立检查工具见 [Windows 传输规范](https://github.com/FosingC/pon-fault-prediction/blob/main/docs/WINDOWS_TRANSFER_WORKFLOW_20261027.md)。

当前已成功 prepare 的程序及旧引擎依赖保持原样，继续原 Python 命令即可。不要因本次格式规范转换已冻结 `.py` 或覆盖整个旧代码目录；其原始字节 SHA 校验不会放宽。

## 第一步：本地代码检查与冻结

在上述服务器工作根目录运行：

```bash
python3 -B -m unittest discover -s splitter_feature_contract_experiment -p 'test*.py' -v
python3 -B splitter_feature_contract_experiment/run_feature_contract.py prepare --output run_feature_contract_v1
```

输出首次必须为空且不在任何原模型/输入/代码目录中。prepare 冻结实际 engine、训练候选与全网拓扑成员、ONU 行序、模型文件、列顺序、训练样本文件、环境和代码。原始拓扑成员若不同，会阻止混入拓扑变更。

## 第二步：共享训练特征、两时刻检查和事件对照

```bash
nohup python3 -B splitter_feature_contract_experiment/run_feature_contract.py screen --output run_feature_contract_v1 --workers 2 > run_feature_contract_screen.txt 2>&1 &
```

screen 会依次：

1. 汇总各折冻结样本的并集，按 anchor 一次读取所需 ONU，生成 A–D 共享特征检查点；重算 A 的全部 186 列必须与原训练特征一致。缺窗口不删行，写 `training_window_audit.csv` 后阻止训练；A 不一致写 `training_parity_failure.json`。修复真实输入问题后续跑，不能改标签/样本来绕过。
2. 先拟合 July，跑两个全网时刻。A 必须与实际原 scorer 分数、观测数及排名一致；记录耗时和峰值 RSS。通过后跑 July 全部 OM 时刻。
3. 依次 March / April / June 的拟合、两时刻检查、事件时刻评价。June 缺失保留为部分敏感性，不参与选择、不补零；其他选型折必须完整。
4. 用 March、April 两个完整向前滚动折和 July 开发月选择，June、August 不参与。每层仅保留 A 和一个冻结候选进入整月。
5. 生成带时间戳、校验和的回传包。

选型门槛预先固定为：March/April 任一目标 Top50 均不下降、合并覆盖严格提升、合并全部映射目标覆盖不下降，且 July 任一/全部目标 Top50 不下降；合格者按 July 任一 Top50、全部目标 Top50、Top10 比较，相同优先 A，再按 B/C/D 顺序。这里使用两个完整滚动折，**不是把缺失 June 当作完整证据**。若无候选过门槛，继续保留 A 并记录研究结果，不自动放宽门槛。

可逐步运行相同接口，便于先检查成本：

```bash
python3 -B splitter_feature_contract_experiment/run_feature_contract.py bank --output run_feature_contract_v1
python3 -B splitter_feature_contract_experiment/run_feature_contract.py fit --output run_feature_contract_v1 --phase july
python3 -B splitter_feature_contract_experiment/run_feature_contract.py score --output run_feature_contract_v1 --phase july --mode smoke --workers 2
# 检查 smoke_july.json 和日志后继续；screen 复用以上检查点
python3 -B splitter_feature_contract_experiment/run_feature_contract.py screen --output run_feature_contract_v1 --workers 2
```

bank 保存各折并集，避免重新计算重叠月份样本。fit 单独保存每层每版本的模型及审计。事件、提前榜、整月输出各自有目录；不同模式和重跑不会覆盖彼此。相同代码/输入可直接重跑续用；修改冻结代码、模型或缓存后必须使用新目录，不能删除 contract 强行混用。

## 第三步：冻结选择后的八月开发回放

第二步完整通过、审核日志和成本后：

当前冻结版本的重复 `select` 存在 JSON tuple/list 比较缺陷。screen 已生成选择后，先使用现有只读校验，不重复执行 select 或 screen：

```bash
python3 -B - <<'PY'
import json
import sys
sys.path.insert(0, "splitter_feature_contract_experiment")
from contract_replay import load_selection
selection = load_selection("run_feature_contract_v1")
print("[selection verified]", json.dumps(selection["choices"], ensure_ascii=False))
PY
```

无报错且输出 `[selection verified]` 后运行下方 confirm。若失败，保留输出并 collect，不能删除选择文件或更新封印。详见[续跑审核记录](https://github.com/FosingC/pon-fault-prediction/blob/main/docs/FEATURE_SELECTION_RESUME_AUDIT_20261028.md)。

```bash
nohup python3 -B splitter_feature_contract_experiment/run_feature_contract.py confirm --output run_feature_contract_v1 --workers 2 > run_feature_contract_confirm.txt 2>&1 &
```

只使用已选择的特征版本和原配置，以原 preaug 样本（包含 July）重训后评估 August。先两时刻检查，再完整事件时刻、0/15/30/60/90/120/180/360 分钟提前榜、每 15 分钟整月回放。每层最多 A 和一个候选，所有版本共用每个时刻的缓存读取。August 只做开发确认，不能据其漏报回调本次选型后继续称为独立测试。

整月报告包含 Top10/20/50 任一/全部映射目标覆盖、新增/丢失事件、按事件/故障簇计算的配对区间、首次/连续两时刻入榜、对象连续占榜与反复进入、每日入榜及耗时/RSS。未知 OM 对应关系仅称“未匹配已知 OM”，不能计为真实误报。缺失时隙使连续段截断并标记，不补成正常。

## 回传与独立模型包

每一步可随时安全收集：

```bash
python3 -B splitter_feature_contract_experiment/run_feature_contract.py collect --output run_feature_contract_v1
```

回传最新 `run_feature_contract_v1_review_时间戳_随机码.zip` 及当前运行日志。无需回传 raw、训练矩阵、全网缓存和模型权重；review 包包含配置/列清单、训练审计、评分审计、窗口缺失台账、逐事件/轨迹/榜单和工作量报告。不要删除原输出目录中的检查点。

confirm 自动生成独立推理模型 ZIP，也可单独导出：

```bash
python3 -B splitter_feature_contract_experiment/run_feature_contract.py export-models --output run_feature_contract_v1 --phase preaug
```

ZIP 含权重/预处理、冻结拓扑与 ONU 行序、特征代码/定义、后端及文件校验。解压后在同版本 Python 环境可直接 `from contract_inference import load_package, predict_window`，不依赖旧训练目录、OM 标签或旧缓存路径。输入必须为包内 keys 顺序的 `(ONU,96)` 数组，时间由 T−24h 到 T−15m；`offline` float64、`present` 为 0/1。负数保留，NaN 保留，finite offline 与 present=0 的不一致输入直接拒绝。

## 当前验证边界

代码已在本机通过 32 项测试，用合成缓存与真实 sklearn 逻辑回归检查数学、样本一致性、断点复用、缓存/模型损坏拒绝、收敛发布约束、旧交错输入顺序和独立进程推理。尚未访问服务器的真实训练行、缓存及冻结模型，不能据此声称 B/C/D 提升性能。部署 15 分钟预算须以最终候选整月实际耗时验证，两个锚点只是成本筛查。
