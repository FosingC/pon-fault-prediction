# 下一轮实验代码：D1 / A1 / M1

本包实现2026-10-20设计的首轮三项实验。CNN/LSTM、GNN、指标和标签扩展仍是后续独立阶段，不包含在本包中。方案见 `NEXT_EXPERIMENTS_20261020.md`。

## 放置位置和环境

把ZIP中的 **splitter_next_experiments 整个目录** 解压到服务器原工作目录：

```text
/home/dt/pon-fault-prediction/work/kc_new/full_network_reverse_relation_store_bundle/
├── splitter_model_validation/             # 原代码，保留不动
├── run_splitter_model_validation_v1/      # 已完成的August，保留不动
├── original_model_jun_aug_extension/engine/
└── splitter_next_experiments/             # 本次新增目录
```

以下命令均在上面的 `full_network_reverse_relation_store_bundle` 中执行。继续使用成功运行August的原Python环境，不升级依赖、不替换原代码。数据台账和策略只需要pandas；训练/评分还需原numpy/scikit-learn/threadpoolctl及原引擎。M1读取真实模型pickle，只读取自己信任的原运行目录。

默认2 workers；新评分入口接受1–4 workers。4 workers会增加内存占用，原回放单worker峰值约3.1GiB，实际按本机预检结果决定。worker数量不改变训练样本或排序规则。

## 第一步：D1数据台账与A1告警策略

```bash
nohup bash splitter_next_experiments/run_next_audit.sh > run_next_audit.txt 2>&1 &
```

依次生成：

- `run_splitter_next_d1_v1/`：全部源OM逐事件资格、映射/无观测/首日边界审核队列。
- `run_splitter_next_a1_v1/`：现有冠军与C=.001的单点/两点确认对照。
- 两个目录同名的 `_review.zip`，不包含旧模型、raw或密集特征。

也可直接对已有review ZIP离线分析，路径有空格时加引号：

```bash
python3 -B splitter_next_experiments/run_next_experiments.py audit-data --source-run "run_splitter_model_validation_v1_review.zip" --output run_splitter_next_d1_v1
python3 -B splitter_next_experiments/run_next_experiments.py alert-policy --source-run "run_splitter_model_validation_v1_review.zip" --output run_splitter_next_a1_v1
```

D1保留85条源OM、84条原正式隔离事件，不能把首日事件静默删掉。审核队列是待核查事项，不会自动改映射、补正常或修改训练标签。脚本基于现有导出证据进行分类；真实无上报、键关联错误和历史拓扑替代问题仍需从源数据/关系记录核实。

A1在每层Top10/20/50中比较同一对象单点确认与连续两点确认。两点的实际告警时刻是第二点；一个连续episode只确认一次，缺时隙打断。原始最近榜单命中和OM前6小时内策略确认命中分别报告，不能混用分子/工作量。未知、未复核和未匹配已知OM都不是已确认误报。

## 第二步：M1冻结备选重训和事件验证

```bash
nohup bash splitter_next_experiments/run_next_m1.sh screen > run_next_m1_screen.txt 2>&1 &
```

顺序为：冻结输入→独立重训→独立加载/分块推理检查→两个真实时刻评分→与旧August冠军/强对照榜单核对→全部正式OM锚点评分→打包回传。

新增目录为 `run_splitter_next_m1_v1/`。原 `selection_audit.json`、`models_preaug.pkl`、旧缓存和旧结果不会被写入。当前原refit入口只重训冠军，本包另建备选入口，不能靠重复旧run_august补出MLP。

模型定义：

| 名称 | S2 | S3 |
|---|---|---|
| selected_preaug | 原冠军 | 原availability 186列冠军LR |
| same_samples_c_0p001 | 原同期间强对照 | 原同期间强对照 |
| s3_counter_lr_preaug | 固定原S2冠军 | counter 144列、原complex_gate记录的LR配置 |
| s3_mlp_preaug | 固定原S2冠军 | 已入围counter 144列MLP，三个种子概率均值 |
| s3_mlp_seed_* | 不提供S2 | 仅作种子波动诊断，不挑最佳种子替代ensemble |

MLP的hidden32/dropout=.25/weight decay=.001/lr=.001保持原值，各seed轮数从原July训练审计读取（当前3轮），不用August早停。训练仍为1–4月、6–7月同一批冻结行/权重；新任务逐个模型提交，打断后复用已提交的模型。

同counter LR用于判断结构收益；availability LR用于判断实际替换价值。S2保持冠军的两组组合才隔离S3替换效应；强对照原S2本就不同，报告中不要把这个组合差异都归因于S3。

当前主指标仍为全对象Top50。只改善Top10而牺牲Top50的候选单列研究结果，不自动发布冠军。

## 第三步：固定提前量验证

事件验证有价值后运行：

```bash
nohup bash splitter_next_experiments/run_next_m1.sh leads > run_next_m1_leads.txt 2>&1 &
```

计算严格早于OM及OM−15/30/60/90/120/180/360分钟的榜单。`leads`是固定截点评分，不是整月连续运行，也不能用于估计全月告警工作量。首日边界事件单列，不冒充原84条正式提前量结果。

## 第四步：整月连续回放

仅在事件结果值得进一步验证后执行：

```bash
nohup bash splitter_next_experiments/run_next_m1.sh month > run_next_m1_month.txt 2>&1 &
```

补齐August全部2,976个时刻，所有候选共用一次特征扫描；已有事件/提前量检查点直接复用。随后为四个主要组合生成策略工作量和覆盖对照，输出 `run_splitter_next_m1_v1_policy_review.zip`。

这一步可能运行较久，使用预检耗时与机器可用内存估算。不会自动启动新的raw缓存扫描。缺失raw/cache窗口会明确留缺口并抑制完整率，不补零、不自动放宽六月或其他缺失例外。脚本不自动扩展全网背景训练。

中断后重复原命令；签名、模型、源码、样本或cache戳变化会拒绝复用。输入有意变化时另起新output，不删除旧检查点绕过检查。`score_contract`/`score_audit`分别记录预期和已提交数量，预检2点不能当完整63点或整月。

## 输出与回传

M1关键输出：

```text
run_splitter_next_m1_v1/
├── next_contract.json
├── fit_audit.json / training_audit.csv
├── independent_inference_audit.json
├── control_parity_audit.json
├── models/                         # 每个新模型独立续跑
├── model_sets.pkl                  # 新模型集合，不覆盖旧权重
├── runtime/model_backends.py       # 冻结自定义模型定义
├── inference_manifest.json
├── checkpoints/<signature>/        # events/leads/month共享
├── m1_events_latest.json
├── m1_leads_latest.json
├── refit_202608_latest.json         # 新目录内的月回放入口
└── scores/<events|leads|month>/<signature>/
    ├── score_audit.json / window_audit.csv
    ├── source_cohort.csv
    ├── event_metrics.csv / paired_event_changes.csv
    ├── calendar_event_metrics.csv / calendar_all_source_coverage.csv
    ├── fixed_lead_metrics.csv / target_trajectories.csv.gz
    └── top50.csv.gz
```

正式隔离84条与全源85条分别保存。全源补充结果只有所需主锚点齐全才提供完整率，不能把未评分首日事件自动当正式漏报。原7月/8月均已用于开发，本轮不称独立测试。

请先回传D1、A1两个review ZIP及日志，再回传M1 screen的 `run_splitter_next_m1_v1_review.zip` 和 `run_next_m1_screen.txt`。screen结果审核后才决定是否补整月。收集可随时重跑：

```bash
python3 -B splitter_next_experiments/run_next_experiments.py collect --output run_splitter_next_m1_v1
```

模型导出与审核包分开，审核ZIP不携带pickle权重：

```bash
python3 -B splitter_next_experiments/run_next_experiments.py export-model --output run_splitter_next_m1_v1
```

导出的模型ZIP含权重、自定义backend、特征顺序、依赖版本及推理入口。解压后可以在没有raw、旧运行目录和训练矩阵的机器上加载，需相同Python/numpy/pandas/sklearn版本：

```python
from load_next_model import load, predict
models = load(".")
scores = predict(models, "s3_mlp_preaug", "S3", features)
```

`features`必须提供保存的列定义。score用于排序，不是已校准故障概率。

## 检查与验收范围

```bash
VALIDATION_CODE_DIR=splitter_model_validation python3 -B -m unittest discover -s splitter_next_experiments -p 'test_*.py' -v
```

本地数值测试使用合成训练数据和实际旧MLP/LR实现；D1/A1另使用真实August导出记录复核。没有本地原raw/cache/生产pickle，不能用本地测试替代服务器实际重训/特征数值核验。`check-controls`要求两个时刻重新生成的原冠军与强对照Top50身份、名次、观测计数和分数与旧回放一致，失败时停止扩展并回传日志。

服务器安装有旧引擎及其测试文件时，还应运行下面两个旧引擎数值检查；它们只改临时合成cache，验证未来样本不影响历史分数、缺时隙不补正常和检查点损坏处理：

```bash
PYTHONPATH=splitter_model_validation LEGACY_ENGINE=original_model_jun_aug_extension/engine python3 -B -m unittest -v test_integration.IntegrationTests.test_future_samples_and_resume_checkpoint_integrity test_integration.IntegrationTests.test_exact_sampling_temporal_folds_and_missing_slot_not_normal
```

这些检查的服务器结果尚待回传；若显示skipped，不能计作通过。
