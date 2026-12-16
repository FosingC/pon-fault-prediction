# M3-E0　提前 7–14 天的信号验证

本实验核查两个开发周，在相同出榜时刻，下一周之后有 OM 的 Splitter 是否已经与同期未标注对象有差异。S2、S3 分开。原有 15 分钟榜、权重、拓扑和缓存只读。实验不训练模型、不发布告警，不启动服务。结果不能用作全网 Top50 命中率、准确率、误报率或独立月验证。

## 新服务器启动

在现有 Git 仓库根目录执行。启动器自动查找原 OM29 环境，优先 Python 3.12，其次 3.11，使用其中的 NumPy、pandas。也可指定环境变量 `M3_PYTHON` 为已有解释器的绝对路径，或 `OM29_VENV` 为环境目录。使用 Python 入口，避免 Windows 复制 Shell 脚本时的换行问题。

```bash
git pull --ff-only origin main
python3 -B experiments/splitter_m3_e0/run_m3.py test
python3 -B experiments/splitter_m3_e0/run_m3.py start --workers 2
```

首次推荐 `start`。它核对冻结样本、拓扑、日期与缓存，不解压 raw。

* 若连续 28 天都有 346 个训练 PON 的完整缓存，直接执行完整范围比较。
* 若只覆盖部分训练 PON，但包含所有已映射目标所在 PON，执行 `pilot`。两周均取同一批可复用 PON，覆盖全部目标，背景有限。请查看实际 PON 数与每个目标的有效对照数。此结果不得代替完整训练范围结论。
* 若连全部目标都未覆盖，生成 `plan` 包，列出哪些日期需要 raw、文件总数、压缩体积与缺口。此时没有信号结论。缓存签名或结构不符会停下并标明文件，请保留报错。不存在缓存时也支持盘点。

直接在服务器 Git 克隆运行即可。已安装专用同步器时，新增目录需在该克隆更新一次清单，再执行同步。命令如下。

```bash
git -C "$HOME/pon-code/repo" pull --ff-only origin main
python3 -I -B "$HOME/pon-code/repo/tools/pon_sync.py" sync
PON_CODE="$(readlink -f "$HOME/pon-code/current")"
python3 -B "$PON_CODE/experiments/splitter_m3_e0/run_m3.py" start --workers 2
```

## 全部 346 个训练 PON

`plan` 只盘点。若要读取 raw 先看缺口和体积。下列命令互相独立，`run` 自带预检与两日抽查。按日并行，默认 2 个进程，内存紧张时用 1。整网快照即使只补几个 PON 也需要逐个解压，最坏 2,688 个文件。压缩源需要 PATH 中有 lzop。

```bash
python3 -B experiments/splitter_m3_e0/run_m3.py plan
python3 -B experiments/splitter_m3_e0/run_m3.py smoke
nohup python3 -B experiments/splitter_m3_e0/run_m3.py run --workers 2 > "../m3_e0_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
```

`smoke` 在两周各取一个起始日，读取已缓存部分以及该日首个待补时隙。可复用 raw 时隙检查点。正式运行按日汇总，特征按 512 个 ONU 分块。超过 4,096 个 ONU 时临时展开一个 14 天窗口，计划行的 window_scratch_GiB 只含这一部分，另留日缓存、检查点、压缩包和系统空间。

默认根目录为 `/mnt/data/pon-fault-prediction`。输出位于 `workspace/full_network_reverse_relation_store_bundle` 下的 `run_m3_e0_pilot_v1` 或 `run_m3_e0_full_v1`，计划包放在后者。可用 `--output` 指定新的独立目录。相同指令可续跑，不要清理原目录。运行锁防止双写。源码、输入签名、作用范围、Python 或依赖变化时保留旧结果，换新输出。进程数可调整。不同模式不能混用相同检查点。

**只回传最后一行 [review] 对应的 ZIP**。计划包名为 `m3_e0_plan_review_*.zip`，可用于判断下一步读取成本。结果包名为 `m3_e0_pilot_review_*.zip` 或 `m3_e0_full_review_*.zip`。请通过获准的私有通道传输，内含工单与对象标识。无需传原始数据、模型、拓扑库、时隙文件或整个输出目录。若启动失败且未产生 ZIP，请提供报错末尾和 [cache8]、[plan] 行。

## 输入与保护

- `--project-root` 下的工作目录与其 pon-fault-prediction 子目录中查找 `run_splitter_model_validation_v1` 的原始标签台账和映射审计、`run_original_jun_aug_v2_1/training_candidates.pkl`，以及 `run_feature_contract_v1/inference_packages` 的冻结 preaug 包或原 topology.pkl。使用 `--validation`、`--source`、`--topology` 指定实际路径。验证目录也可换为原验证回传 ZIP。只检查标签时可用 `labels`。按固定 SHA-256、成员和顺序核对，检查 346 PON、4,590 个对象及每个目标的成员和对照。历史使用 API 拓扑快照代理，无法恢复当时换绑。
- 在 workspace/splitter_multimonth_pipeline 等现有实验目录查找 run_feb_apr_cache、fab_apr_cache、run_jan_apr_cache 或 run_4m_cache 的原始 8 指标 v2 日缓存。可重复传入 `--cache8` 指定目录与 `--scope-csv` 指定当时的 PON 清单，按顺序复用，重叠的 PON 每天只取第一份。日文件读取前检查 SHA-256。已按旧成员筛选的 extracted_days 与仅含观测和离线计数的全网缓存不适用。
- 可选 `--legacy-days` 为旧 35 指标缓存 checkpoints/days，`--legacy-plan` 为原 inputs_jan_apr_merge。旧格式无最初的日文件内容哈希，仅能依靠原清单、签名、大小和本次记录校验。所有 pickle 缓存只允许指定自有可信目录。
- raw 目录默认 data/uni/YYYYMM，可用 `--raw-root` 指定 data/uni。原始 CSV 要求 system_time、system_name、gpon_uni_onu、gpon_uni_port 和 8 项指标。通过文件名时隙与匹配行时间核对，按文件大小和修改时间追踪变化。完全重复行去重，同一物理端口的冲突行停止。缺失日可从 raw 补齐。损坏或验证失败的缓存请定位原因，必要时用 `--raw-only` 和新输出。缺文件不补零，整时隙无匹配中止，ONU 无行、指标无值和数值零分开。原有缓存按其现有时间语义读取，无法倒查每条原始时间戳。

### 旧版 8 指标缓存缺少 scope_sha256

第一版缓存生成器没有把范围摘要写入 cache_summary.json。更新代码后仍用原来的 `start` 命令，勿手填哈希、删除缓存或切换为全量 raw。启动时若显示 `scope_sha256 absent; matched frozen`，说明已匹配旧版清单，日文件仍须校验。

- 存在 scope_sha256 时，排序去重后的 PON 清单必须匹配该值。空值、格式错误或内容不符均中止。
- 字段缺失时，仅读取能与原版 214 或 279 PON 清单的固定哈希完全匹配的范围。自动查找 inputs_feb_apr、inputs_jan_apr_training、inputs_jan_apr_merge 中的清单，找不到时尝试从原拓扑表提取唯一 pon_key。若目录已迁移，用 `--cache8` 和 `--scope-csv` 指定原始缓存及清单。PON 数相同不足以确认范围。
- 核对日期、日清单、元数据、文件大小、文件 SHA-256、行数和 96 个时隙。读入后先核对当天整个缓存的 PON 均属于原清单，再取实验范围。清单内无记录的 PON 不补零。缺少原汇总哈希时，无法仅凭未出现的行证明该 PON 在建缓存时确实已纳入。已知缺口需结合原始采集核实。
- preflight.csv 记录范围校验方式。读取完日缓存后，cache_scope_audit.csv 逐日记录原范围、当天有记录的 PON 数、本次分配数和其中无行的数量。audit.json 的 cache_pon_days_without_rows 按 PON 和日期计，不能当成故障数。旧版使用 historical_csv_no_summary_hash，新版使用 summary_sha256。

## 时间和指标

统一按 UTC+8 本地业务时间，所有窗口左闭右开。周一 09:00 出榜，使用当天零点前 14 个完整日，预留 9 小时。验证登记时间距出榜 168 至不足 336 小时的 OM。登记时间可能迟于物理故障起点。

| 出榜日 | 特征自然日（含两端） | 目标周起止，均为 09:00 |
|---|---|---|
| 2026-02-16 | 02-02 至 02-15 | 02-23 至 03-02 |
| 2026-03-02 | 02-16 至 03-01 | 03-09 至 03-16 |

1. 每个 ONU 每周至少 4 个合格日、每天至少 24 个有效点才纳入周变化。RX 先取日中位数再取周中位数，后周减前周，另算同星期同时隙配对变化。P10 是成员变化的第 10 百分位。目标或旁支的 RX 主分析分别要求至少 3 个配对成员且至少占冻结成员一半。同步下降只统计满足同等人数门槛的配对时隙，至少 96 个时隙才给出 P95。记录最少与中位共同成员数。斜率为有效日两两斜率中位数。
2. 累计计数每个后周时隙减自身前周有效日中位数的中位数，保留负偏、相邻下降和正偏。下降不能自动确认为重置。流量用同时段 log1p 差。包错误和丢弃按候选累计量处理，计数周期、流量暴露量、RX/TX 测量端点及单位仍须由数据方确认，不解释为光层误码或故障概率。
3. S2 查看有可靠归属的子分支，S3 查看冻结旁支及父级。唯一父 S2 不明确时父级退回 PON 并标记。共享读数另按 PON 和时隙聚合一次，避免用 ONU 数放大证据。连续无观测只代表缺行，同期旁支或同 OLT 其他入样 PON 也无行时标记，并提供排除共同缺行的对照。缺少同 OLT 对照不能证明采集正常。
4. 背景为未标注对象。按层排除目标周涉及的已知、候选和确认 PON。每层按每个目标 40 个、至少 100 个、上限为实际可用数，使用固定哈希顺序抽样。另按成员数 0.5 至 2 倍、前周覆盖差不超过 0.20，按 log2 规模绝对差加四倍覆盖绝对差选最近 40 个。有效背景不足 5 个时不算胜率。拓扑旁支与同对象另一周各为单独对照。另一周可能位于未来，只作事后核查。禁止将其、目标标签、重叠标记或抽样身份输入模型。
5. 每个 OM 的目标链接权重和为 1。先在工单内平均可用目标，再按层等权汇总工单。另报完全可用事件、去重对象、排除输入期既往 OM、首周同对象 OM 或同工单旁支重叠后的敏感性结果。多工单可能同属一个故障簇。胜率按预设恶化方向比较，平局计 0.5，缺值不参与且保留分母。两周都大于 0.5 仅供筛查，不能据此宣称显著性或选定模型。

小组敏感性分析单列为 `rx_small_sensitivity`。成员数在 3 个以上的对象沿用 RX 主门槛。只有 1 至 2 个成员的对象须全员两周配对有效，才纳入该行对照。单个 ONU 的波动无法证明多人共同受损，不能混入主口径。

## 回传包的阅读顺序

1. audit.json、windows.csv、preflight.csv、day_quality.csv、metric_quality.csv 先看实际范围、日期、时隙、有效值数、全相同读数和非零全相同读数。manifest.json 提供每个文件的哈希。
2. ledger.csv、links.csv、event_targets.csv 区分所有工单、可映射目标、无行、低支持和对照重叠。原始 mapping_status 单独保留，可映射按实际存在的目标计算。sample_inventory.csv 与 matched_pairs.csv 可复核抽样。
3. signal_summary.csv 与 two_week_screen.csv 分层检查效应和可用分母，先看 matched，再看随机、去共同缺行、旁支、同对象另一周。shared_metric_caution 提醒可能为共享测量，另看 pon_context.csv。该表一条 PON 每周每指标一次，不区分层级。
4. event_comparisons.csv、object_comparisons.csv、window_*.csv.gz 用于复查工单、对象和两周特征。检查相同方向是否在两周复现，以及剔除强影响工单或重复故障后的稳定性，才决定是否扩大滚动验证。
