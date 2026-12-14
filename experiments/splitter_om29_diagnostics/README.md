# 2026 年 8 月 OM 漏报逐对象诊断

适用于 10 月 30 日导出的 run_feature_contract_v1。只读取既有 A 模型、拓扑、全网榜单和缓存。结果写到独立目录。

## 新服务器首次运行

在已有仓库根目录逐行执行。每条命令独立成行，无需手动激活 Python 环境。首次安装前核实 Git 当前分支为 `main`。

```bash
cd /mnt/data/pon-fault-prediction/workspace/full_network_reverse_relation_store_bundle/pon-fault-prediction
git pull --ff-only origin main
bash experiments/splitter_om29_diagnostics/om29.sh setup
bash experiments/splitter_om29_diagnostics/om29.sh smoke
```

`setup` 支持 CPython 3.11 和 3.12。首次运行优先检查当前 python3。Oracle Linux 10 的系统 Python 3.12 对应独立环境 `$HOME/.venvs/pon-om29-py312`。已有的 `pon-om29-py311` 可继续使用。若两个目录同时存在，请用 `export OM29_VENV="$HOME/.venvs/pon-om29-py312"` 明确指定本次环境。脚本拒绝覆盖其他环境。网络中断后可重新执行 setup。依赖检查和单元测试通过后会显示 `[ready] OM29 environment verified`。后续重新登录可用 `bash experiments/splitter_om29_diagnostics/om29.sh check` 查看版本。

- 需要 venv 和 pip。可用 `OM29_PYTHON=/usr/bin/python3.12 bash experiments/splitter_om29_diagnostics/om29.sh setup` 指定基础解释器。脚本只在用户环境中安装依赖，不修改系统 Python。
- 冻结记录的 Python 是 3.11.0，NumPy 是 2.4.6，pandas 是 3.0.5，scikit-learn 是 1.9.0。脚本固定这三个库，其他依赖按本次验证组合固定。Python 版本不同会有跨版本提示。请以 smoke 及完整诊断中每个目标分数、观测数及最近决策第 50 名分数复算校验为准。
- 需要离线安装时，Python 3.12 请选择 cp312 Linux x86_64 包，解压到用户主目录。在 wheel 目录执行 `sha256sum -c SHA256SUMS` 核对后，从仓库根目录运行 `OM29_WHEELS="$HOME/om29_wheels312" bash experiments/splitter_om29_diagnostics/om29.sh setup`。该目录应直接包含 .whl 文件。离线包未包含 Python 和 lzop。

脚本默认使用 `/mnt/data/pon-fault-prediction` 下的工作目录和原始数据。smoke 关闭 raw 抽样，四条事件通过时日志含 `[done] mode=smoke events=4 objects=5 zero_targets=3 scores=125`。完整检查读取 .lzo 时需系统提供 lzop。确认 `command -v lzop` 返回程序路径后再启动。

```bash
nohup bash experiments/splitter_om29_diagnostics/om29.sh all >> ../run_om29_py312_v1.log 2>&1 &
tail -f ../run_om29_py312_v1.log
```

以上为 Python 3.12 示例。日志和 `run_om29_py312_v1` 输出目录位于仓库的上一级。Python 3.11 默认使用 `run_om29_py311_v1`，请将日志路径中的 py312 也换成 py311。回传日志中 `[review]` 指定的 `om29_all_review_*.zip` 和日志即可。旧版实验目录不会被覆盖。运行中请保持同一代码版本。可用 `OM29_ROOT`、`OM29_OUT` 自定义项目根目录和输出位置，并在同一实验的每次执行中保持一致。

## 已有 Python 环境时直接运行

使用原实验 Python 环境，在包含 `data` 与 `workspace` 的项目根目录执行。示例假定仓库名为 `pon-fault-prediction`，代码在 `workspace/full_network_reverse_relation_store_bundle` 下的仓库中。已手动同步代码时，无需另装定时任务。

```bash
ROOT="$PWD"
WORK="$ROOT/workspace/full_network_reverse_relation_store_bundle"
SCRIPT="$WORK/pon-fault-prediction/experiments/splitter_om29_diagnostics/run_diagnostics.py"
OUT="$WORK/run_om29_migrated_v1"
python3 -u -B "$SCRIPT" smoke --project-root "$ROOT" --output "$OUT" --raw-samples 0
```

出现 `[done] mode=smoke events=4 objects=5 zero_targets=3 scores=125` 后，在同一终端运行完整诊断。保持同一版本、同一工作目录和同一组输入，复用前四条事件的检查点。在任务结束前请勿对该工作区执行 git pull。

```bash
nohup python3 -u -B "$SCRIPT" all --project-root "$ROOT" --output "$OUT" >> "$OUT.log" 2>&1 &
tail -f "$OUT.log"
```

- `--project-root` 读取 `data/uni` 和 `workspace/full_network_reverse_relation_store_bundle`。分别在该工作目录和其 `pon-fault-prediction` 子目录查找 `run_feature_contract_v1` 与 `run_original_jun_aug_v2_1/cache`。若存在多份或已移动，请用 `--run`、`--cache-root` 指定唯一目录。`--cache-root` 应直接包含各 `YYYY-MM-DD` 子目录。模型位置改变时可传 `--package`，原始数据位置改变时可传 `--raw-root`。
- 先核对原始导出文件摘要，再在内存中映射到新缓存路径。原回放清单保持只读，每个必需文件继续要求大小和纳秒修改时间一致。迁移导致 `mtime_ns` 不一致时，请保留错误与原件，核对迁移副本的来源和文件内容，不要直接改时间或修改回放清单。
- `ranks` 不要求缓存或模型包，可使用单独的 `--output`。从旧版升级时请换用新输出目录。若要复现已有诊断，保留该次运行的代码版本和参数。

## 运行

使用[服务器同步工具](../../docs/EXPERIMENT_SYNC.md)时，在包含 run_feature_contract_v1 的工作目录使用实验虚拟环境，首次运行保存打印的版本路径。完整诊断支持 Python 3.11 或 3.12，读取 .lzo 时使用服务器上的 lzop。原回放环境为 Python 3.11.0、NumPy 2.4.6、pandas 3.0.5 和 sklearn 1.9.0。不同版本会在日志和审计中标明跨版本核验。

```bash
PON_CODE="$(readlink -f "$HOME/pon-code/current")"
OM29="$PON_CODE/experiments/splitter_om29_diagnostics"
echo "$OM29"
python3 -B "$OM29/run_diagnostics.py" ranks --output run_om29_ranks_v1
```

确认原模型包、回放清单中的缓存绝对路径及 raw 目录在新机可读后，在同一终端启动完整诊断。如果 raw 已迁移，在 all 后增加 `--raw-root` 和实际的 uni 根目录。若使用此前的离线 ZIP，可将 OM29 设置为解压后的 splitter_om29_diagnostics 绝对路径。

```bash
echo "$OM29" >> run_om29_diagnostics_v1.txt
nohup python3 -u -B "$OM29/run_diagnostics.py" all >> run_om29_diagnostics_v1.txt 2>&1 &
tail -f run_om29_diagnostics_v1.txt
```

all 先检查 8/140、8/412、8/147、8/6 共四个事件，再处理其余事件，最后执行 raw 抽样。Ctrl+C 可退出日志查看。中断后将 OM29 设为日志中原版本路径，再按相同参数续跑。每次报告独立带时间戳。按事件保存已核验结果，按目标及时隙保存成功的 raw 检查。失败或缺失的 raw 将重试。请留存旧目录，升级程序或更换输入路径时改用新的 --output。

可选的小样本检查使用以下命令。已运行 all 时可以跳过。

```bash
python3 -u -B "$OM29/run_diagnostics.py" smoke --raw-samples 0 --output run_om29_smoke_v1
```

- 默认 --run run_feature_contract_v1。读取其中 preaug_month_latest.json、scores/preaug/month、feature_contract.json、selection_audit.json、selection_commit.json 和 models/preaug/fit_audit.json。
- 默认模型路径为 run_feature_contract_v1/inference_packages/preaug_7f6674b6f1be5009.zip。若已迁移，首次运行可用 --package 指向同一发布包。固定核对模型、拓扑和特征提取器字节摘要，使用原输入列顺序和预处理器。
- 未指定项目根目录或新缓存目录时，按原 replay_manifest.csv 内绝对目录读取。核对文件大小、修改时间、时隙清单、数组形状和掩码。主窗口缺失会停止。续跑逐块核对实际读取的切片摘要。模型与主榜任一目标分数或主时刻第 50 名复算绝对误差超过 1e-10，或目标观测数有差异，停止发布本次报告。
- 默认 --raw-root /home/dt/pon-fault-prediction/data/uni。读取 YYYYMM 下的 olt_YYYYMMDDhhmm_uni_port.csv.lzo 或 .csv，也支持直接存在该根目录。8/6 涉及 7 月 31 日。默认 --raw-samples 2，可设 0、1、2、3。0 跳过抽样。单进程、按块读取，每个选中的快照需要顺序解压或扫描一次。
- 单独执行 ranks 只核验原榜单与目标轨迹，使用 Python 标准库。该模式无法验证缓存、raw 或特征归因。单元测试可用 `python3 -B "$OM29/test_diagnostics.py" -v` 运行。

## 验收与回传

正常全量完成时日志会出现以下两行，ZIP 路径以实际日志为准。

```text
[review] .../run_om29_diagnostics_v1/om29_all_review_<UTC时间>.zip
[done] mode=all events=29 objects=31 zero_targets=8 scores=775 raw=16/16 raw_status=complete
```

回传该次日志所指的 om29_all_review_*.zip 和 run_om29_diagnostics_v1.txt。出现 raw_status=partial 时照常回传，在 raw_probes.csv 中查看 missing_file、ambiguous_files 和 scan_error。complete 仅表示完成指定的快照扫描，时间错位和端口异常等证据另列。若在生成 ZIP 前中断或报错，回传当前日志即可。报告排除原始文件、原模型、完整拓扑、BSN 和检查点。

## 解读报告

| 文件 | 含义 |
|---|---|
| events.csv | 29 条日历事件。保留 7 条无观测和 22 条有观测漏报的事件分组，列出曾入榜和连续两次入榜情况 |
| objects.csv | 31 个事件与目标组合。diagnostic_note 和 follow_up 用中文解释观测事实与待查项。evidence_flags 可同时出现多项 |
| no_observation_objects.csv | 8 个主窗口内缺少任何记录的对象，含混合事件 8/6 的一个目标 |
| observed_event_objects.csv | 22 条有观测漏报事件的 24 个目标，与上表重叠 1 个。去重请按 event_id 和 object_id |
| trajectory.csv | 按对象逐 15 分钟记录 25 个决策点，含全网层内排名、分数、同层第 50 名、差值、观测、基准配对、对照与计数器变化 |
| feature_gap.csv | 最近一期逐特征解释。cutoff_minus_target_logit 为第 50 名减目标的对数几率贡献。正值表示该特征让目标落后，各项之和等于两者 logit 差。target_change_since_best 为当前贡献减最佳时刻贡献 |
| lr_drivers.csv | 固定提前档和最佳时刻各自最多 5 项正向与 5 项负向贡献，包含缺失指示变量 |
| slot_evidence.csv | 每目标 120 行，目标、原对照、同 PON 其余 ONU、零观测对象所在 OLT 其他 PON 的逐时隙记录数 |
| onu_coverage.csv | 每目标及对照成员的冻结行号、120 位观测和有效值掩码、基准支持量、近 24 个时隙的逐 ONU 偏差。掩码从最早到最近，b 前缀保护前导零 |
| prior_visibility.csv | 零观测目标在 T 前 24 小时至 7 天的额外分段核查，按可核实的回放日期读取，缺失标为 unavailable。仅作诊断 |
| raw_probes.csv | 默认 16 次抽查，分别报告地址、有效计数器、端口、时间一致性、其他 PON 成员和同 OLT 情况。抽样为 0 时省略 |
| slice_hashes.csv、diagnosis_audit.json、review_manifest.json | 切片摘要、运行版本、输入和分数校验、抽样完整性及回传文件校验 |

## 判断边界

- 事件以 OM 登记时间为准。T 取严格早于登记的最近 15 分钟整点，最后输入为 T−15 分钟。轨迹从 T−360 分钟到 T 共 25 点。offset_minutes 相对 T，actual_lead_minutes 相对登记时间。真正落在登记前 6 小时内的 24 点标为 within_6h。连续两次入榜取第二点确认，左边界已入榜时无法知道更早的首次入榜时间。
- 核心缓存每目标读取 120 个时隙，用于 25 个独立的 96 点历史窗口。每个决策点按每个 ONU 历史前 72 点的有效中位数计算自身偏差。主时刻的逐 ONU 24 点明细使用主时刻的同一基准，逐决策轨迹使用各决策自身的滚动基准。A 保留原始开闭区间，最近一小时取 −45、−30、−15 三点，覆盖率分母为四。诊断用完整小时和 6 小时统计，模型分数始终调用发布包的原特征代码。
- present 表示有对应 UNI 记录。数值支持、基准可配对、低于基准和相邻有效值下降分别统计。负偏差与计数器重置的因果关系待证。诊断曲线的 positive_fraction_paired 分母为有效配对数，原 A 特征分母为当点有记录的 ONU 数。
- S2 采用原 62 列自身特征，S3 为原 186 列自身、对照和差值。对照按 control_basis 和冻结成员取值。对照对象可能存在未登记异常。score_shortfall 为本层全网第 50 名分数减目标分数。全网名次来自原回放，分数贡献只解释该 LR 在本次比较中的行为。
- 缺观测时检查同 PON、同 OLT 及可核实的更早记录。raw 默认取 T−15 分钟及前半个 24 小时窗口中对照可见数最多的一点。多 UNI 行按地址去重，数值有效表示至少一行有有限值。时间、端口校验单列。抽查结果仅支持对应时隙，不能仅凭缺行认定物理故障、资产退出或错误拓扑。历史归属沿用当前 API 快照代理，8/140 仅解释已映射的一个目标。8/6 保留在 8 月日历口径内。
