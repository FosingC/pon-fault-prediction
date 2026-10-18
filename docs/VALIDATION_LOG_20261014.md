# 验证记录（2026-10-14，Asia/Hong_Kong）

本记录按 GitHub 私有仓库 `FosingC/pon-fault-prediction` 的项目阶段审计逐步核验。审核基准为 `main` 提交 `a641efa482cd1b6e79f1c99fbf2d8f11081514d4`。本轮只验证本地交付包和可在本机复现的代码检查；不代表服务器模型训练或全月回放已完成。

2026-10-18补记：校正本记录的临时重跑计数；后续工作副本修复和完整依赖回归见[依赖升级记录](DEPENDENCY_UPGRADE_20261018.md)。本记录其余内容仍描述10月14日时点。

## 1. 交付包完整性 — 通过

检查文件：`splitter_model_validation_v1_partial_june_selection.zip`

| 检查 | 结果 |
|---|---|
| SHA-256 | `f64f1f5105db0f23b31fa63af1abd49ac22aa8e6f0d5d715b736ddd977ab6918`，与 GitHub `SOURCE_MANIFEST.json` 相同 |
| 文件大小 | 65,355 字节，与清单相同 |
| ZIP CRC | 通过 |
| 清单中的包内文件 | 18 个文件均存在，大小和 SHA-256 全部匹配 |

## 2. 静态源码与六月协议 — 通过

- 对原 ZIP 中 10 个 Python 文件逐个执行 `ast.parse`，全部通过。
- 3 段代码迁移记录连续；最终登记的源码 SHA-256 与 ZIP 内容一致。
- 在临时合成输出上调用六月部分敏感性报告：50 个预期锚点、47 个已评分锚点和 3 个指定缺口得到校验；1 个已映射但无评分锚点的事件没有进入命中率分母，未映射事件也被排除；报告仍标记 `selection_eligible=False`。通过。

合成检查只证明例外处理逻辑，不验证真实六月事件结果。

## 3. 单元测试 — 发现测试夹具过期；临时校正后通过

原始包测试结果：17 项中 12 项通过、4 项因缺少服务器旧引擎而跳过、1 项报错。失败位置为 `test_benchmark.py::test_complex_model_gate_requires_two_stable_months_pooled_gain_and_july`。

原因已确认是测试夹具与用户批准的六月规则不一致：当前代码定义滚动折为 March / April，复杂模型门槛输入为 March、April、July 三行；该测试仍传入四行 March、April、June、July。`June` 已是敏感性分析，不能参加模型门槛。现行门槛实现要求三行，与实验协议一致。

为检查其余逻辑，我只在 `/private/tmp` 解压的临时副本中把该测试夹具改成 March、April、July 三行并重跑。结果为 **共17项，13项通过、4项跳过**。原 ZIP、Downloads 中的交付源码和 GitHub 文件均未被修改。测试夹具的修正还没有纳入正式交付包；应用于后续包时应只改测试输入，不改模型选择逻辑。

跳过原因：本机没有 `original_model_jun_aug_extension/engine`，因此 4 项需要旧引擎及模拟输入的集成测试没有运行。

## 4. 服务器实验和业务证据 — 尚未验证

本机可访问目录中未找到当前 `run_splitter_model_validation_v1_review.zip`、完整运行日志或 July `score_audit.json` / `window_audit.csv` / `selection_audit.json`。本轮也没有服务器旧引擎、raw、缓存、拓扑库或模型权重。因此下列内容仍不能判定：

- March / April / June / July 的真实事件评分是否完整、模型哈希是否一致；
- `refine` 和 `select` 是否完成，S2 / S3 入选配置是什么；
- July 连续回放是否提交全部 **2,976 / 2,976** 个 15 分钟决策点；
- 三个冻结基线与候选在同一时间轴和全对象集合下的事件新增、丢失、提前量、榜单工作量及资源成本；
- August 开发回放，以及 OM 记录时间与物理故障发生时间的业务语义。

因此，当前只能确认本地交付物及部分代码政策检查；**不能据此认定模型提升已复现、全月回放已通过、可部署或能在物理故障前预警**。

## 5. 续验顺序

1. 服务器运行目录按 `RUNBOOK.md` 续跑阶段 0 基线（若尚未完成）和 `run_benchmark.sh`；不要清理已有检查点。
2. 回传 `run_splitter_model_validation_v1_review.zip`、benchmark 日志及基线日志。
3. 首先核验 March / April 的完整性、June 的 47/50 敏感性报告、候选权重哈希和 `selection_audit.json`。
4. 再核验 July 每个模型集合的 `score_audit.json` 与 `window_audit.csv`，要求完整交代 2,976 个时刻及所有缺口；随后审查逐事件新增/丢失、固定提前量和每日工作量。
5. 只有 July 整月达到协议要求后，才按 `RUNBOOK.md` 进入 August 开发回放。August 仍不是独立测试集。

## 可复现命令

交付包校验：

```bash
shasum -a 256 splitter_model_validation_v1_partial_june_selection.zip
```

服务器上的集成测试需设置真实旧引擎目录：

```bash
LEGACY_ENGINE=original_model_jun_aug_extension/engine \
  python3 -B -m unittest discover -s splitter_model_validation -p 'test_*.py' -v
```

在修正过期的测试夹具之前，原包中的这个命令会在 `test_benchmark.py` 失败；需把测试数据按三行 March / April / July 更新后再作为正式测试结果记录。