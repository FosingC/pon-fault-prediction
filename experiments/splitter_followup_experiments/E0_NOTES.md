# E0 留存与真实性能复测

v1.1修复：模型身份使用原始 `model_sets.pkl` 文件字节SHA和规范JSON元数据，
包括模型/层级、有序特征列、类型、配置、种子和训练来源。不再对加载后的pipeline
重新pickle来比较父/子进程身份；合法反序列化和hash随机化也可能改变pickle字节。
物理文件SHA覆盖实际权重，组件摘要只代表该文件内的身份及元数据，不称作单组件权重SHA。
原M1 loader对代码、冻结输入、精确依赖版本和物理权重的校验，以及评分/排名parity全部保留。
profile schema为 `splitter_followup_e0_v1_1`，旧失败输出保留，新运行用独立v1_1目录。

`profile_e0.py` 提供两个入口，命令行参数由上层 runner 管理：

- `run_profile(output, source_run, m1_run, legacy_dir, next_dir, anchors=None, workers=2, repeats=2, batch_size=2048)` 在独立输出目录复算冻结缓存中的窗口。默认锚点为 2026-08-26 06:30、06:45、07:00、07:15；默认分别使用 1 与 2 个评分进程，比较 7 模型研究集合和 `selected_preaug` + `s3_mlp_preaug` 最小集合。
- `archive_evidence(output, source_run, m1_run, next_dir)` 生成带时间戳与唯一 ID 的 M1 独立推理模型包 ZIP。模型包与 review ZIP 分开，内含模型权重及序列化预处理、输入列定义、推理 runtime 和加载脚本；ZIP 清单及每个成员的字节哈希会在写入后复核。

profile 每个新测量任务都调用 `runtime.common.read_window`，然后调用生产 `runtime.replay.score_arrays` 和 `compact_rankings`。评分 worker 将 BLAS 线程限制为每进程 1 个。它不会读取旧评分 checkpoint 来充当新计算。结果放在 `runs/`；`run_results.csv` 对本次调用的 `measured` 和 `reused` 分开列示，`reused` 行的本次测量耗时为空，旧测量值只放在 `stored_*` 字段中。输入规则、代码哈希和缓存 stamps 固定在 `profile_contract.json`，不匹配时应改用新的输出目录。

计时字段中，`cache_read_seconds` 只计真实 `read_window` 调用，状态/stamp 校验另列；`feature_iterator_next_seconds` 累计每次实际 `next()` 的时间，包含最后一次结束迭代的调用；`score_arrays_seconds` 是总评分时间；两者之差记录为 `score_loop_excluding_feature_iterator_next_seconds`，包含模型预测和评分循环，不能解释成纯预测时间。`compact_rankings`（包括 target 选择）与结果 CSV 写盘分别计时。每个已测 job 的 `aggregate_job_seconds` 明确求和缓存读取、前后校验、`score_arrays`、target 选择/排序、结果 CSV 写盘和首次 `run.json` 写入；该指标排除 worker/process 初始化与模型加载、IPC/结果序列化、调度等待及最终 `run.json` 小幅刷新，不能称为全链路生产延迟。`worker_batches.csv` 的 `batch_wall_seconds` 则包含进程启动/模型加载、IPC/队列、评分以及父进程排序和写盘，仍不覆盖 raw 到达至结果发布的生产链路。1/2 worker 比较只覆盖缓存读取和评分；排序及输出写盘由主进程串行完成。生产 `compact_rankings` 返回的 tie 行是 `list[dict]`，输出时规范化为固定列 DataFrame（即使无 tie 也保留列结构）。RSS 是进程生命周期峰值，IO 指标是平台相关 block-operation 计数，不是字节数。

每个重复只标为 `first` 或 `repeat`。程序不能控制或确认操作系统文件缓存状态，因此这些标签不代表冷缓存或热缓存。配置中的缓存 stamps 会在读取前后复核；不会改写源 run、M1 权重或缓存树。输出必须位于 source validation run、M1、legacy、next 代码、`original.source` 指向的底层缓存 run 根目录及被记录的具体缓存目录之外，以免误把输出放到底层 cache 父目录。

本地实现与合成 fixture 测试不能替代服务器复测。合成测试另直接导入本机 legacy `replay_reports.py`，核验生产 tie-list 返回值可规范化并写出稳定 CSV，同时检查 job aggregate 的计算口径。真实 raw/cache 和权重没有在开发工作站上，因此本地测试只证明调用、续跑、拒绝输入变化、最小/研究集合共同分数与排名校验、模型包成员哈希及路径保护；不会据此声称取得实际服务器性能或真实模型包。
