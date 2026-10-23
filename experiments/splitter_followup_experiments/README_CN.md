# E0 / D2 / M2 / A2 首批实验

本目录v1.1落实 2026-10-23 的后续实验计划。它依赖服务器已有的 validation、M1 和 availability 引擎，在新目录中运行；不覆盖原模型、缓存、标签或旧实验代码。July、August 仍为开发验证，不能作为新独立测试月。

v1.1修复E0父/子进程对加载后模型重新pickle导致的签名误报，改用物理模型文件SHA和稳定元数据。原模型与缓存继续复用；首次失败的输出保留，本版按以下命令使用新根目录。根因与回归证据见 `HOTFIX_E0_20261023.md`。

## 安装位置与环境

将压缩包中的整个 `splitter_followup_experiments` 文件夹放在服务器工作目录：

```text
/home/dt/pon-fault-prediction/work/kc_new/full_network_reverse_relation_store_bundle/
├── splitter_model_validation/             # 已安装的原 validation 代码，保持原样
├── splitter_next_experiments/             # 已安装的 M1 代码，保持原样
├── run_splitter_model_validation_v1/      # 原模型、折模型、选型和训练样本，只读
├── run_splitter_next_m1_v1/               # 已完成的 M1 运行和实际权重，只读
├── splitter_followup_experiments/         # 本次新增代码
└── run_splitter_followup_v1_1/              # 本次新结果，首次运行时创建
    ├── e0/                               # 权重留存与耗时复测
    ├── d2/                               # 身份/缺测/信号诊断
    ├── a2/                               # 每日预算与冷却策略
    ├── a2_m2_202607/                      # 入围M2月榜的同预算策略（month阶段）
    ├── a2_m2_202608/
    └── m2/                               # 融合、S2 HistGB、开发确认与回放
```

使用原 M1 成功运行的 Python 环境。程序严格检查原权重、实际特征、训练样本、代码和运行库版本；不要为了运行新代码升级原环境。无需额外安装 PyTorch。本地开发环境的测试不能替代 Linux 服务器和真实模型验证。

**不要用新包覆盖旧 `splitter_next_experiments`。** 旧 M1 合约保存了源码字节哈希，连修改换行符也会使校验失败。本包使用 Python 主入口，避免此前 shell 脚本 CRLF 导致的 `pipefail` 错误。

以下命令均在上面的服务器工作目录执行。一次只启动一个阶段；中断后重复同一命令即可续跑。改变源码、输入或规则时使用新的 `--output-root`，保留旧结果。

## 第一步：先运行 audit

```bash
cd /home/dt/pon-fault-prediction/work/kc_new/full_network_reverse_relation_store_bundle
nohup python3 -B splitter_followup_experiments/run_followup.py run --stage audit --output-root run_splitter_followup_v1_1 --workers 2 > run_followup_audit_v1_1.txt 2>&1 &
```

本步依次执行三个相互独立的子实验：

| 分支 | 实际工作 | 不应误读为 |
|---|---|---|
| E0 | 导出真实 M1 权重和推理依赖；对 8 月26日06:30、06:45、07:00、07:15 重新计算；比较1/2 worker及7模型/最小模型集合，每组重复2次 | 使用旧评分检查点得到的秒级返回，或完整生产链路延迟 |
| D2 | 为每个模型重新分类全部源 OM；按固定规则抽取同PON背景；提取可评价目标OM前6小时的15分钟曲线、186列availability特征及冻结模型分数 | 自动修正拓扑、把背景当正常，或用小样本排名冒充全网排名 |
| A2 | 在现有完整月榜上比较单点、连续两点、60/120分钟冷却及每日预算 | 模型变强，或未匹配OM的告警已经被证明是误报 |

E0 会真正重算，默认共32个测量任务，可能耗时较长。系统文件缓存状态无法人为确认，重复只标记 first/repeat。已完成的本实验测量续跑时明确标记 reused，不算作新的性能测量。先留存一次权重，复测完成后另存一份绑定本次profile范围的模型包，旧包保留。

A2 的每日预算为 **S2、S3各自不限额/20/50/100/200个新告警**，两层合计上限为两倍预算；与每15分钟各自Top10/20/50的位置预算分开。所有策略按时间顺序执行，冷却从上次实际发出计算，容量不足时按当时排名及对象键处理，不事后挑选当天最佳对象。原始最近榜单覆盖、策略新确认覆盖和窗口内活跃覆盖分别输出。

如果先检查少量D2曲线，请用独立小试目录，不与全量诊断混用：

```bash
python3 -B splitter_followup_experiments/run_followup.py audit-data --server --source-review run_splitter_next_m1_v1 --output run_followup_d2_smoke --limit-events 2 --workers 2
```

`limit-events` 选择有映射目标的前两条正式OM，源台账仍保留全部事件。小试与全量的规则不同，不能直接在小试目录去掉限制继续运行。

## 第二步：运行 screen

audit 完成后运行：

```bash
nohup python3 -B splitter_followup_experiments/run_followup.py run --stage screen --output-root run_splitter_followup_v1_1 --workers 2 > run_followup_screen_v1_1.txt 2>&1 &
```

本步固定执行顺序：

1. 冻结原346 PON / 4,590对象训练范围、实际训练行/权重、特征列顺序、全网对象键和所有来源版本。
2. March、April、July分别使用原来对应训练期的模型；每折先评分两个时刻，与旧冻结榜单核对对象、分数和排名，再扩展到全部事件时刻。
3. S3比较availability186冠军LR、counter144同输入LR、counter144三种子MLP以及LR/MLP完整排名融合。预声明MLP权重为0、0.25、0.5、0.75、1；只在March/April/July选权重，June47/50保持敏感性结果，不参与此处选型。
4. S2比较原自身62列LR与已批准HistGB：7叶、学习率0.03、L2=10、200轮、不早停。历史折复用原折模型；仅补拟合不含August的preaug S2 HistGB，不另开网格，不改变训练行或背景。
5. 固定选型后才读取August事件评分，做开发复验。不会用August重新挑alpha、轮数或种子。

排名融合必须在同一时刻、同一层的**完整全网对象分数**上计算，不合并两个Top50代替。每个时刻共享一次特征计算；仅将少量模型的完整分数保存到 `m2/full_scores/`，不落盘全网186列整月矩阵。原计数偏差及负值保持不变，无观测对象仍进入全对象榜。全分数数组可以复用，但派生排序耗时与原始评分耗时分开记录。

选择规则是：三个月至少两个月Top50不下降，合并任一目标覆盖有增益，合并全部目标覆盖不下降，July任一及全部目标覆盖均不下降；在合格候选中依次比较July任一目标Top50、全部目标Top50、Top10，平局优先原模型。入围更改还需August任一及全部目标Top50不下降，且July或August至少一个月有Top50净增。逐事件新增、丢失与配对区间一并保留。

关键输出：

- `m2/selection_audit.json`、`selection_commit.json`：不含August的选型与封存哈希。
- `m2/august_confirmation.json`：开发复验及是否允许扩展回放。
- `m2/control_parity_<phase>.json`：只对其中列出的两个实际时刻负责；来源全文件哈希是当时快照。
- `m2/models/<phase>/fit_audit.json`、`training_audit.csv`：训练来源、实际列、样本/权重、停止与正则化信息。历史训练审计与权重按原版本留存。
- `m2/events/<phase>/<signature>/`：窗口台账、模型覆盖、逐事件新增/丢失、目标排名轨迹、并列分数审计和全网Top50。

如果没有新候选过门槛，这是有效实验结论。程序保留全部研究结果与原冠军，不强行生成“新冠军”。

## 第三步：通过门槛后才扩展提前量与整月

先固定提前量：

```bash
nohup python3 -B splitter_followup_experiments/run_followup.py run --stage leads --output-root run_splitter_followup_v1_1 --workers 2 > run_followup_leads_v1_1.txt 2>&1 &
```

再按需要运行July、August完整月：

```bash
nohup python3 -B splitter_followup_experiments/run_followup.py run --stage month --output-root run_splitter_followup_v1_1 --workers 2 > run_followup_month_v1_1.txt 2>&1 &
```

两步都会先校验并复用已完成screen，拒绝无合格候选时的新增整月回放。输出包括原冠军、仅S3改变、仅S2改变、最终组合四种视图；各层实际只涉及原冠军和该层一个入选更改。July使用July-fit，August使用preaug，绝不拿加入July训练的模型去宣称July跨月验证。

`month` 在每个月完整回放成功后，自动对这四种视图运行同一套A2预算策略，分别保存到 `a2_m2_202607/`、`a2_m2_202608/`，与原M1的 `a2/` 分开。这样可以比较入围模型在相同每日排查预算下是否仍有价值。

固定提前量为15/30/60/90/120/180/360分钟及最近OM前榜单，另记录首次进入、连续两点进入和进出次数。所有窗口只读取决策时刻T以前、最晚T−15分钟的可用快照。缺时隙明确记为不可用，不补成正常。正式August84条与日历85条分别报告，未映射/无观测源OM不删掉。

整月会新增磁盘和计算成本。`m2/full_scores/`保存的压缩完整分数用于精确融合与续跑；它不是轻量review包的一部分。先看事件阶段的文件大小和耗时再安排整月。模型代码支持1–4个评分worker，默认2；E0的首轮性能对照刻意限定1/2，不能从4worker数值更大推断更快。

## 分支单独运行与回传

每条命令的参数可用 `--help` 查看。默认路径与上面的目录一致；不同时运行多个写同一输出的进程。

```bash
# 只做真实M1权重留存 / 只做性能复测
python3 -B splitter_followup_experiments/run_followup.py archive --output run_splitter_followup_v1_1/e0
python3 -B splitter_followup_experiments/run_followup.py profile --output run_splitter_followup_v1_1/e0 --workers 2

# 仅复算已有完整月榜上的预算策略，不重新扫raw
python3 -B splitter_followup_experiments/run_followup.py policy-budget --source-run run_splitter_next_m1_v1 --output run_followup_a2_custom --budgets unlimited,20,50,100,200

# 独立导出新模型；包含预处理、实际列及推理代码，回读清单核验
python3 -B splitter_followup_experiments/run_followup.py export-m2 --output run_splitter_followup_v1_1/m2

# 单独生成新的review包
python3 -B splitter_followup_experiments/run_followup.py collect --output run_splitter_followup_v1_1
```

每阶段成功后自动生成 `run_splitter_followup_v1_1_review_<UTC时间>_<唯一ID>.zip`。回传最新review ZIP和本阶段 `run_followup_*.txt`；旧ZIP始终保留，不覆盖。同一review包包含已完成的各子目录、配置、数据/代码/模型哈希与逐事件台账。

review ZIP刻意不含全分数、检查点、缓存或实际权重。E0真实M1模型包与M2独立模型包另存；先在服务器保留，若要复核实际权重再单独回传。独立M2包可在相同运行库版本中对**已提取的完整单时刻特征表**加载推理；它不声称包含原raw到特征的完整采集服务。模型评分、D2和E0按检查点复用；A2中断后会重新顺序扫描轻量月榜，原raw与特征无需重算。

独立包解压后，把该目录加入Python导入路径，调用 `inference_m2.load(解压目录)`。`predict_full(bundle, frame)`默认给出七种研究比较；若要复现冻结选型，把包内 `selection_audit.json` 的 `choices` 传给 `predict_full(bundle, frame, selection=choices)`，得到原冠军、两个单组件及最终组合。`frame`须含完整全网对象与层级、实际所需列，以及同一个15分钟 `decision_time`；可提供 `latest_allowed_sample_time` 以校验采样截止。仅有Top50或混合多个时刻会被拒绝。

如果出现输入/代码/权重变更错误，不删除或改写旧合约。先核对是否换了Python环境、旧代码或来源目录。正确迁移需要新输出，并保留前一版证据。

## 本地验证与未完成项

本版验收详见同目录 `HOTFIX_E0_20261023.md` 和 `LOCAL_VALIDATION.json`；原v1验收保留在 `VALIDATION_20261023.md` 及 `LOCAL_VALIDATION_V1_20261023.json`。本地已检验合成缓存因果性、真实排序接口、完整分数融合、样本/权重一致性、实际后端200轮拟合、独立加载、断点复用、损坏/串版本拒绝及真实review重算。D2真实曲线提取、M2真实全网评分、E0服务器性能和部署全链路延迟仍待服务器执行。

CNN/LSTM、GNN、新标签和traffic/光功率补充未混入首批代码。先用本批结果判断瓶颈；身份修复模板只记录证据，不自动改目标或把新标签加入训练。
