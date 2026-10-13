# 当前验证运行手册

日期：2026-10-13。本手册针对服务器已有旧引擎、原run和覆盖优化结果的续跑；GitHub当前文档提交不含所有执行依赖。

## 1. 当前应使用的包

```text
splitter_model_validation_v1_partial_june_selection.zip
SHA-256: f64f1f5105db0f23b31fa63af1abd49ac22aa8e6f0d5d715b736ddd977ab6918
```

包内顶层是 `splitter_model_validation/`。它记录从初始版本到诊断修复、prepare续跑修复和已接受六月例外的精确迁移，原实验合同不重写以保留样本与评分签名。

依赖服务器目录：

```text
original_model_jun_aug_extension/engine/
run_original_jun_aug_v2_1/
run_coverage_first_v1/
```

另需要Python环境及 `lzop` 读取LZO raw。依赖缺失时在既有环境中安装 `splitter_model_validation/requirements.txt`。本阶段CPU运行，默认两个评分worker，BLAS线程限制为1。

## 2. 续跑当前benchmark

将交付包放到以下目录，在前一次出错进程已退出后运行：

```bash
cd /home/dt/pon-fault-prediction/work/kc_new/full_network_reverse_relation_store_bundle

unzip -o splitter_model_validation_v1_partial_june_selection.zip -d .

nohup bash splitter_model_validation/run_benchmark.sh \
  run_splitter_model_validation_v1 \
  > run_validation_benchmark.log 2>&1 &
```

不删除 `run_splitter_model_validation_v1`。脚本按顺序执行prepare、相同样本、缺缓存补齐、网格拟合、事件评分、三种子复验、复评分、选型、July连续回放及collect。相同输入已提交的任务会复用检查点。

June会保持常规 `complete=False`，同时应出现：

```text
[partial sensitivity] june scored=47/50 missing=3 selection_eligible=False
```

此信息表示使用已接受的精确例外，并非把June改为完整验证。March / April / July的选择所需事件评分仍必须完整，且模型哈希必须匹配。

阶段0的三个冻结基线若尚未完成，按原目录另外顺序运行 `run_baseline.sh`。不要同时对同一输出启动多个writer。

## 3. 完成后进入August

先检查 `selection_audit.json`、July回放的 `score_audit.json` 与回传结果。事件锚点45/45不等于July整月2,976/2,976。

只有July整月 `score_audit.json` 明确为完整且已提交全部2,976个决策时刻后，再运行August。脚本退出0本身不能替代这个完整性检查：

```bash
nohup bash splitter_model_validation/run_august.sh \
  run_splitter_model_validation_v1 \
  > run_validation_august.log 2>&1 &
```

它将冻结的入选配置按原训练办法加入July样本重训，生成另一个 `models_preaug.pkl`，再执行August开发回放。原候选模型包继续保留。

## 4. 回传和检查

脚本末尾生成 `run_splitter_model_validation_v1_review.zip`；也可随时手工collect：

```bash
python3 -B splitter_model_validation/run_experiments.py collect \
  --output run_splitter_model_validation_v1
```

回传review ZIP以及对应benchmark/August日志。ZIP包含轻量审计和报告，不包含raw、全网缓存、稠密特征或模型权重。未跑完也可以回传，但完整性必须保留。

| 重点输出 | 检查内容 |
|---|---|
| `refinement_audit.json` | 只由March/April选择复验配置；June为sensitivity-only |
| `selection_audit.json` | 每层冠军/最多两个回放候选、June例外、July开发用途 |
| `complex_model_gates.csv` | 两完整滚动折均不下降、合并增益、July守门 |
| `seed_stability.csv` | 完整评价阶段的三种子波动 |
| June当前签名目录的`partial_sensitivity_*.{csv,json}` | 47/50锚点、三条缺失、实际映射事件分母、禁止选型标记 |
| 当前回放`score_audit.json` / `window_audit.csv` | 主锚点和全日历完整性、当前权重哈希、缺失窗 |
| `paired_event_changes.csv` / `target_trajectories.csv.gz` | 新增/丢失与事件前排名 |
| `daily_workload.csv` / `ranking_episodes.csv.gz` | 持续占榜、进出、去重巡检负担 |

## 5. 已解决和仍应阻止的错误

| 情况 | 处理 |
|---|---|
| `Scores belong to different candidate weights` | 新代码分别诊断权重不符和窗口不完整；不能把二者混为一谈 |
| 升级后 `Prepare inputs changed` | 只在其他合同字段完全相同、代码迁移精确登记时续跑；不修改合同以掩盖真实输入变化 |
| 已接受June47/50 | 精确核对三个锚点与slot原因，产生敏感性报告并排除June选型 |
| 其他月份不完整/June新增缺口 | 仍停止选型；修复源数据或另行定义新实验，不静默丢弃锚点 |
| 源raw缺文件 | 重复cache命令无法制造数据；不能补零，保持缺口台账 |
| raw/模型/特征/合同变化 | 不能混用旧检查点；依错误和审计决定是否需要独立run目录 |

CLI月份阶段使用小写 `june`，不是 `June`。缺失raw slot编号0–95，对应每天00:00到23:45，间隔15分钟。

## 6. 维护约束

本次仍使用当前拓扑作为历史代理；API端点和认证配置在受控机器。精确模型训练月、特征列、哈希和数据版本要保存在资产审计里。

源码最新补丁的验证记录包含语法、迁移链与合成六月敏感性分母核查，尚无真实远端完成结果。下一位维护者应先阅读本次review与日志，再声称新的模型选型或整月效果已完成。
