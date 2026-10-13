# 当前项目文件架构

核查日期：2026-10-13。本图记录实际工作目录和已知依赖，未宣称所有服务器文件都已复制到 GitHub。

## 1. 数据流

```mermaid
flowchart TD
    U[UIM: ONU身份与BSN] --> A[BSN API: main_core]
    A --> C[Cable API: S6/S2/S3与端口]
    C --> T[SQLite关系表与冻结拓扑快照]
    O[所有源OM事件] --> L[解析身份与映射审核台账]
    T --> L
    R[每15分钟raw UNI] --> K[ONU日缓存与source/complete slots]
    T --> G[S2/S3目标群体与对照群体]
    K --> F[严格历史窗 自身基准 群体/差值特征]
    G --> F
    L --> S[冻结的OM锚点训练样本]
    F --> S
    S --> M[LR / HistGB / MLP 分层训练]
    F --> Q[全网分块评分]
    M --> Q
    Q --> B[S2/S3 TopK榜单]
    B --> E[事件覆盖 排名轨迹 工作量与资源审计]
```

API 连接顺序是 BSN → 响应中的 `main_core` → cable 查询。第二个请求使用 `exchange1`、`exchange2`、`cableCode`、`coreStart`、`coreEnd`，不能把第一响应中的任意 cable 分支直接当主干值。

物理对象键：

```text
pon_key   = olt_id | slot | port
ONU key   = pon_key + ont
object_id = pon_key :: stage :: splitter_core_id
```

真实 UIM / API 联结决定 splitter 群体。相同 splitter 名称出现在不同 PON 时仍是不同对象；全网榜单的候选为冻结拓扑中的全部可映射 S2 / S3，不能凭空排名未知拓扑对象。

## 2. 服务器运行树

项目根目录与原始数据：

```text
/home/dt/pon-fault-prediction/
├── data/
│   ├── uni/
│   │   ├── 202601 ... 202604/       # Jan–Apr 15分钟raw
│   │   └── 202606 ... 202608/       # Jun–Aug 15分钟raw
│   └── sr/
│       └── PON OM cases Jun-Aug2026.xlsx
└── work/kc_new/full_network_reverse_relation_store_bundle/
    ├── splitter_topology_multimonth/
    │   └── topology_store/topology_history.sqlite3
    ├── splitter_multimonth_pipeline/
    ├── full_network_model_eval/
    ├── original_model_jun_aug_extension/
    │   └── engine/                 # 新验证模块依赖的旧引擎
    ├── full_network_background_experiment/  # 历史独立实验
    ├── coverage_first_model_optimizer/
    ├── splitter_model_validation/   # 当前阶段0–2代码
    ├── run_4m_training/
    │   └── current_risk_models.pkl
    ├── run_original_jun_aug_v2_1/   # 当前验证的只读source
    ├── run_coverage_first_v1/       # 当前验证的只读optimizer
    └── run_splitter_model_validation_v1/  # 当前实验写入目录
```

上面组合了用户确认路径和当前 CLI / README 要求的目录。此次没有 SSH 读取服务器目录；实际存在性及数据版本仍需以服务器审计为准。May 31 原始数据未提供，June 1 的 24 小时历史不能凭空补齐。

## 3. 已核实的本地代码目录

以下目录位于本机 Downloads，核实的是代码与说明文件，不包含此次上传的全部源代码。

| 本地相对目录 | 关键文件 | 职责 / 状态 |
|---|---|---|
| `aaoe/splitter_topology_multimonth/` | `topology_collect.py`、`run_full_network.py`、`splitter_parser.py`、`legacy_mapper.py` | API拓扑获取、复用、观察历史、splitter解析与全网续跑 |
| `aaoe/splitter_multimonth_pipeline/` | `build_15m_cache.py`、`prepare_feature_days.py`、`merge_4month_caches.py`、`verify_legacy_cache.py` | 8原始指标缓存、拓扑对应、Jan–Apr缓存合并 |
| 同上 | `current_risk_ranking.py`、`train_jan_apr_ranking.py`、`training_protocol.py`、`score_current_risk.py` | 原范围特征、训练、收敛审计和独立评分 |
| `aaoe/full_network_model_eval/` | `full_network_eval.py`、`vendor/` | 冻结全网拓扑、availability缓存、候选评分与覆盖审计 |
| `splitter_model_validation_v1_bundle/splitter_model_validation/` | 见下一节 | 最新阶段0–2模块及六月例外 |
| `aaoe/splitter_stage_signal_experiment/` | stage曲线 / current ranking / deep benchmark | 历史研究实现；不能视为新计划真实序列或GNN阶段已完成 |

当前本地没有核实到 `original_model_jun_aug_extension/engine`、`full_network_background_experiment` 或 `coverage_first_model_optimizer` 的完整解包源码。不能因此断言服务器缺失，但也不能宣称目前仓库已独立封装所有依赖。

## 4. 当前验证模块

```text
splitter_model_validation/
├── run_experiments.py        # 统一CLI
├── common_io.py              # 冻结合同、相同样本、缓存overlay、校验和迁移
├── model_backends.py         # LR / HistGB / NumPy MLP与序列化状态
├── benchmark.py              # 网格、三种子复验、分层选型、六月敏感性
├── replay_reports.py         # 事件/整月评分、TopK、轨迹、工作量、POC模板
├── load_model.py             # 独立加载已有特征进行推理
├── run_baseline.sh           # 三个冻结对照的July回放
├── run_benchmark.sh          # 阶段1–2、选型、July候选整月回放
├── run_august.sh             # 加July后重训、August开发回放
├── run_all.sh                # 按顺序运行全部阶段0–2流程
├── code_migrations.json      # 精确登记可保留检查点的升级
├── LOCAL_VALIDATION.json     # 历史测试与最新补丁核查范围
├── requirements.txt
└── test_*.py                 # 历史发布版测试
```

模块从服务器旧 engine 导入：

```text
experiment_common.py
feature_engine.py
continuous_replay.py
full_network_eval.py
train_expanded_ranking.py
original_training.py
training_protocol.py
```

`prepare` 的默认输入是 `run_original_jun_aug_v2_1`、`run_coverage_first_v1` 和 `original_model_jun_aug_extension/engine`。新验证目录必须与它们并列，不能放进旧引擎或旧run目录内部。

## 5. 拓扑数据库

| SQLite表 | 作用 |
|---|---|
| `observations` | API请求、响应、时间、状态与错误观察历史 |
| `uim_bsn_bindings` | namespace内BSN到PON/ONU身份的当前绑定 |
| `bsn_splitter_current` | 可直接查询的BSN→cable/core→S6/S2/S3关系 |

当前关系表有 `(namespace, bsn)` 和 `bsn` 查询索引。记录 OLT ID / slot / port、exchange1/2、cable code、exchange、main DP、core、BSN、S6/S2/S3 标识与各端口 ID，以及来源和观察时间。

默认成功映射 TTL 7 天，无映射 TTL 1 天，复用前校验 UIM 身份。历史观察与冻结快照保留，不能把一次“无记录”当作永久故障或随意重试所有成功BSN。

## 6. 两类缓存

| 缓存 | 内容 | 用途 |
|---|---|---|
| 原训练/多月ONU缓存 | rx、tx、ds、us、offline、recv_error、discard、err_ratio共8指标 | availability / traffic / contrast / full特征候选 |
| 当前全网availability日缓存 | `offline.npy` 与 `present.npy`，每ONU×96时隙 | 当前186列availability全网回放 |

两数组不能生成完整 traffic 或光功率特征。`present`表示ONU在快照中是否出现；原始整网快照缺失和某ONU没有出现是两种不同情况。

日 `manifest.json` 保存 `source_slots` 与 `complete_slots`。评分窗口必须验证所需源时隙已存在并处理；源文件缺失不会补成正常观测。累计计数基准偏差保留NaN、负偏差和疑似重置。

## 7. 新实验输出树

```text
run_splitter_model_validation_v1/
├── experiment_contract.json
├── source_om_ledger.csv
├── positive_eligibility_audit.csv
├── boundary_exclusions.csv
├── samples/
│   ├── training_rows.pkl.gz
│   ├── sample_manifest.csv
│   └── sample_audit.json
├── overlay_cache/cache/YYYY-MM-DD/
│   ├── offline.npy
│   ├── present.npy
│   └── manifest.json
├── models/{march,april,june,july}/
├── events/<phase>/<signature前20位>/
│   ├── checkpoints/
│   ├── score_audit.json
│   ├── window_audit.csv
│   ├── event_metrics.csv
│   ├── event_summary.csv
│   └── partial_sensitivity_*.{csv,json}  # 仅June的已接受例外
├── replays/<model_set>_<YYYYMM>/<signature前20位>/
├── refinement_audit.json
├── selection_audit.json
├── complex_model_gates.csv
├── seed_stability.csv
├── selected_models.pkl
├── replay_candidates.pkl
├── models_preaug.pkl          # August前重训后生成
├── preaug_controls.pkl        # 加July重训的C=.001与C=.01对照
├── refit_audit.json
├── <phase>_latest.json         # 指向当前事件评分签名目录
└── <model_set>_<YYYYMM>_latest.json  # 指向当前整月回放目录
```

整月回放另外保存Top50压缩表、目标轨迹、首次/持续入榜、每日工作量、运行耗时和内存审计。具体回放目录以 latest 指针为准，不手工拼接猜测签名路径。

Git管理文档、代码和安全的版本定义；raw、UIM/BSN名单、API真实响应、拓扑数据库、缓存、特征分片、模型权重和对象级运行结果留在数据与运行存储中。此次仓库提交仅包含文档及来源清单。
