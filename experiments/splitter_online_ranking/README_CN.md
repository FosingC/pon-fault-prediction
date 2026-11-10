# PON/Splitter 在线风险榜

当前代码版本：v1.0.4。修复 raw slot 指纹生成缺少 `canonical_hash` 导入的问题；升级后可重试此前报 `NameError` 的时隙。

独立生产程序：每15分钟从 raw 缓存窗口并使用冻结的 `preaug_7f6674b6f1be5009` 模型（S2=A、S3=A）生成 S2 Top50 和 S3 Top50。它不训练模型、不发告警，也不设置每日对象限额。`risk_score` 是模型排序分数，不是经过校准的故障概率。

## 上线边界

- 评分候选来自当前活动拓扑中至少有一个精确 API S2/S3 关系的 splitter。UIM 中没有 splitter 关系的 ONU 会保留为同 PON 对照组；没有任何已映射成员的 splitter 无法从现有 API 结果推断，也不会被虚构进榜单。
- 每层最多50行，分层排序。过去24小时完全没有 ONU 观测的对象仍进入排序，`data_quality_mark` 会标为 `no_onu_observation_in_24h`。
- 决策时刻 T 使用 `[T-24小时, T-15分钟]` 的96个样本时隙。任何一个完整 raw 时隙缺失时，本次不发布，旧榜保留，状态列出缺失时间。
- 累计离线计数器保持原始值入 slot cache；在线特征和“当前计数器减 ONU 自身历史基准”完全由冻结模型包中的原始 A 特征引擎计算，保留模型包的列顺序、插补和缩放。
- CSV/LZO 输入须大小和修改时间稳定至少60秒。相同 slot 多文件内容完全相同则去重；内容不同则阻塞该 slot。可在配置中设置 `completion_marker_suffix`（例如 `.done`）；设置后程序还要求同名 `raw文件名 + suffix` 标记存在且已稳定。
- 每个 slot 独立原子提交，可中断续跑。raw 缓存保留7天；已生成的历史榜单不被覆盖。`replay` 只写回放目录，不替换实时 `latest.csv`。
- 首次回填最多使用2个并行 raw 解析 worker，数值库内部线程固定为1。watch 重启只重新扫描最近24小时15分钟，并复用之前提交的7天 slot 缓存。多出的一个时隙用于吸收文件到达延迟，避免漏掉96点窗口的首个样本；历史榜单需显式 replay。
- 每轮拓扑读取一份冻结的 UIM，全网按 BSN / PON / ONT 冲突检查、规范排序，再按完整 PON 分批；不会把一个 PON 拆到两个批次。API 每轮必须重新查询，旧响应仅作为审计缓存，不会让旧关系冒充本轮确认。跨 API、worker、分批和进程重启的1 RPS节流时钟持久化在独立 state SQLite。
- 运行审计分别记录 raw 文件就绪迟到、内容摘要、解析、特征生成、模型打分、排序、发布和端到端耗时；评分时采样当前进程 RSS 峰值。模型包在进程内验证后复用，避免每15分钟重复解包与反序列化。
- `replay` 开始时固定一个不可变拓扑版本，96个时刻不会因刷新完成而混用候选范围。回放存在任一缺 raw 或评分失败时返回 `partial` 和非零退出码；每次回放使用独立报告文件，不覆盖之前结果。
- 拓扑采集失败、任一批次不完整、校验失败时，继续使用旧的不可变拓扑版本。新版本通过完整性检查后原子切换。评分开始时只读一个版本，运行途中完成的刷新从下一个评分时刻生效。
- BSN/NIDEN 重绑定会分配新的 raw identity ID，避免把旧身份曲线拼到新身份；成员变化标记24小时过渡期。采集时间只是拓扑观测/切换时间，不代表真实接线变更的生效时间。

首次启动会以模型包内冻结的 ONU 键和 splitter 分组建立 `bootstrap_model_package_topology` 启动版，并标明其范围只覆盖模型包冻结拓扑，且完整性未验证。旧拓扑数据库只读用于导入请求观察记录和核对身份，不用它的可变 current 表冒充完整生产快照。bootstrap 榜单可能只覆盖模型包中的 PON；首轮全量 API 刷新完整并校验后才切到最新 UIM 范围。状态中的 `bootstrap_unverified` 不会被隐藏。

## Linux 环境

建议使用与模型包 manifest 完全一致的 Python 3.11、NumPy、pandas 和 scikit-learn 版本。推理包会拒绝版本或源码哈希不一致的环境。raw 含 `.lzo` 时，服务器 PATH 还需有 `lzop`。

将本目录放到 Linux 项目工作目录，复制配置模板并核对路径：模型 ZIP、raw 根目录、UIM、API 配置、只读旧拓扑数据库、独立生产 `state_dir`。`uim_path` 可以指向具体日期的 `.csv.gz` 文件（例如 `uim_20251207.csv.gz`），也可以指向存放 `uim_YYYYMMDD.csv.gz` 的目录；目录模式会在每次新拓扑轮次开始时选日期最新的文件。每轮会冻结所选文件，已开始的轮次不会中途切换。拓扑仍按96小时计划刷新，所以新 UIM 通常在下一轮生效；需要提前生效时可手动启动新轮次。压缩副本保留 gzip 格式。将 `api_config` 替换为服务器上实际存在的安全配置文件路径，模板中的 `/path/to/topology_api_config.json` 是占位值。API token 放 API 配置引用的环境变量中，不写到本目录。

```bash
cp splitter_online_ranking/online_config.example.json online_config.json
python3 -B splitter_online_ranking/run_online.py verify-model --config online_config.json
python3 -B splitter_online_ranking/run_online.py init --config online_config.json
python3 -B splitter_online_ranking/run_online.py backfill --config online_config.json
```

`verify-model` 只检查模型包和运行环境。`init` 还需要有效的 `api_config` 与只读拓扑数据库路径；必须先成功完成 `init`，再运行 `backfill`。`backfill` 不调用 API，但要求已有活动拓扑。

历史 `replay` 使用启动时已激活的单一拓扑版本，不会按回放日期自动切换 UIM。若用八月 UIM 做拓扑代理，应在隔离的 `state_dir` 中把 `uim_path` 指向八月日快照，完成拓扑刷新后再回放；其中 API 关系仍是当前查询结果，不代表真实的八月接线状态。完整八月回放还需要 7月31日00:00 到 8月31日23:30 的可用时隙，以覆盖首个决策时刻的24小时历史窗口。

`init` 不调用 API。它校验模型包、创建独立 SQLite/输出目录、导入相同 API namespace 下的旧 observations，并生成明确标记的 bootstrap 拓扑。首次完整拓扑刷新会从 watch 中启动；也可用以下命令手动开始或续跑：

```bash
python3 -B splitter_online_ranking/run_online.py topology-refresh --config online_config.json --force
```

运行入口：

```text
init                 校验并初始化生产状态
verify-model         验证推理包哈希、A 模型和运行依赖版本
backfill             回填最近24小时15分钟稳定 raw 并尝试首榜
run-once [--at T]    接入新 slot 并计算最近/指定决策时刻
watch                每30秒扫 raw、发布新榜、后台续跑到期拓扑轮次
topology-refresh     手动启动或续跑当前拓扑轮次
status               查看最后成功榜、缺失slot、数据延迟和拓扑陈旧状态
collect              生成不含 raw/API 密钥的审核 ZIP
parity-check         与现有 A/all_objects Top50 导出比对分数和排名
replay --start T --end T 计算历史榜单到单独回放目录
```

开始常驻 watch 前，用模型包冻结拓扑和原验证用的八月 `top50.csv.gz` 对两个已验证时刻分别做分数/排名对照。reference 文件应包含 `decision_time,model_name,board,stage,object_id,rank,risk_score`；程序会取 `model_name=A, board=all_objects`。请从原审核记录填入确实完整的两个时刻及各自文件，下面的值是占位符：

```bash
python3 -B splitter_online_ranking/run_online.py parity-check --config online_config.json --at "<已验证时刻1>" --reference "<对应的top50.csv.gz>"
python3 -B splitter_online_ranking/run_online.py parity-check --config online_config.json --at "<已验证时刻2>" --reference "<对应的top50.csv.gz>"
nohup python3 -B splitter_online_ranking/run_online.py watch --config online_config.json > splitter_online_ranking.log 2>&1 < /dev/null &
```

两阶段都必须 Top50 成员和名次完全一致，且每个入榜对象分数误差不超过 `1e-10`。reference 路径和 anchor 应换成原审核中确实完整的两个时刻。若 baseline 文件缺失或 schema 不一致，先从原完整回放导出符合上述列的 A/all_objects Top50。此 parity 只验证模型/特征与冻结拓扑基准，不能代替全网拓扑刷新后的覆盖评估。

parity 通过后启动 `watch`，让它先用标记为未验证的 bootstrap 拓扑产榜，同时后台执行首轮全量刷新。`status` 显示活动版本来源为 `complete_api_refresh` 且 `bootstrap_unverified=false` 后，再选择 raw 完整的一天做96时刻回放。为了避免与常驻评分争用同一个评分锁，先停 `watch`，运行回放，检查报告中96个 `success` 和同一个 `topology_version_pinned`，再重新启动 `watch`：

```bash
python3 -B splitter_online_ranking/run_online.py replay --config online_config.json --start "<完整日期> 00:00:00" --end "<完整日期> 23:45:00"
```

Windows/Bash 换行兼容：运行的是 Python 入口，不依赖 bash 脚本；源码统一 LF。不要将模型包解压后重新打包，文件哈希会失效。原 ZIP 保持只读，在线程序只在独立 `state_dir/model_runtime` 解压副本。

## 输出

```text
<state_dir>/output/latest.csv
<state_dir>/output/latest.json
<state_dir>/output/latest_status.json
<state_dir>/rankings/ranking_<决策时刻>_<生成时刻>.csv
<state_dir>/topology/active.json
<state_dir>/topology/versions/<不可变版本>/
<state_dir>/topology/rounds/<轮次>/
<state_dir>/topology_store/topology_history.sqlite3
<state_dir>/raw_slots/<slot>.npz
```

`latest_status.json` 在失败时会刷新状态，但 `latest.csv` 和它对应的 `latest.json` 只在成功评分后更新。主要质量标记包括无观测、部分观测、ONU 身份历史不足24小时、拓扑变更过渡期、bootstrap 拓扑未验证。

## 审核与测试

```bash
python3 -B splitter_online_ranking/run_online.py status --config online_config.json
python3 -B splitter_online_ranking/run_online.py collect --config online_config.json
python3 -m unittest discover -s splitter_online_ranking/tests -v
```

`collect` 包含榜单、服务状态、当前拓扑清单、UIM/关系审核表和文件哈希；不包含原始 telemetry、API secrets 或 API 原始响应。

首次完整 API 刷新可能超过96小时。每轮实际请求数取决于 API2 对明确 BSN 的反向覆盖；程序只承诺每96小时计划启动，不承诺每条关系96小时内完成。状态会区分计划逾期、轮次进度和最后一次完整激活时间。

## 本地验证限制

创建本包的工作区没有 `preaug_7f6674b6f1be5009.zip`、生产 raw、Linux `lzop` 和 API 配置，因此无法在此处执行冻结模型分数对照、Linux LZO 端到端回放或真实 API 拓扑刷新。部署机器上先运行 `verify-model`，再用计划中两个八月时刻比较风险分数与 Top50；该 parity 未通过前不能将本包视为生产验收通过。
