# Windows 拉取 → Linux 上传：后续交付规范

本规范用于源码传输。Windows 本身不会必然破坏代码；Git 的自动换行、编辑器保存、UTF-8 BOM、FTP 文本模式等都可能改变文件字节。

## 已落地的预防

- 根 `.gitattributes` 为 Python/Shell 源码规定 LF，Windows 原生 bat/cmd 使用 CRLF。无需改用户的全局 Git 配置。
- 根 `.editorconfig` 为源码声明 UTF-8（无 BOM）及 LF，并排除运行证据目录的格式化设置。编辑器需支持 EditorConfig 才会遵循。
- 数据、JSON/CSV/TXT 审计、缓存、模型、压缩包和 run/runtime 快照禁止 Git 文本换行转换。没有运行全仓 renormalize，也没有自动改写这些文件。
- Linux 服务器运行说明优先直接调用 Python；Shell 封装保留为可选便利入口。当前 feature screen/confirm 的 Python 入口已存在，无需改运行代码。
- 新增独立的 `tools/check_source_transfer.py`。纯标准库，可在 Windows/Linux 调用；不导入模型模块，不加载 pickle，不改输入，也不更新原实验契约。

Git 规则约束正常检出，但不能阻止编辑器或上传工具再次改写内容。已有 Windows 工作区的旧 CRLF 文件也不保证因 pull 新规则就自动重写。新版本应在干净工作副本中检查后交付；压缩包以二进制/SFTP 方式上传，服务器解压，减少逐文件文本转换。

## 当前已冻结实验如何继续

当前 `prepare` 已成功，继续使用相同虚拟环境和 Python 入口：

```bash
nohup python3 -B splitter_feature_contract_experiment/run_feature_contract.py screen --output run_feature_contract_v1 --workers 2 > run_feature_contract_screen.txt 2>&1 &
```

本次仅更新 Git/编辑器配置、独立工具、工具测试和说明；没有修改现有三个实验代码目录中的任何 Python 文件，不需要重跑 prepare 或重算缓存。

**已冻结代码及其依赖保持字节不变。** 不能为统一行尾而批量转换服务器旧 `.py`，也不能修改代码摘要算法、删除契约或重写原审计来绕过检查。CRLF→LF 也会改变原始 SHA；这项保护保留。如果后续必须改程序，使用新的版本/输出目录，保留旧代码和结果。不要将“格式整理”上传覆盖到正在运行的冻结程序目录。

## 后续新版本：上传前检查

假设 Windows 位于 GitHub 仓库根目录，代码在 `experiments/` 下：

```text
python tools/check_source_transfer.py check --root experiments/splitter_feature_contract_experiment .
```

返回 0 且 `passed: true` 表示选定源码没有 CRLF、孤立 CR、UTF-8 BOM 或非法 UTF-8。返回 1 是格式/字节检查不合格，2 是路径、参数或 I/O 错误。报告只列文件、哈希和问题，不打印源码内容。

如需绑定传输前后的同一批文件，可在上传前创建清单：

```text
python tools/check_source_transfer.py snapshot --root experiments/splitter_feature_contract_experiment . --manifest feature_source_manifest.json
```

清单必须是新文件；源码检查不通过时不会生成清单。将代码目录、此清单和独立工具原样传到服务器。目录可由 `experiments/` 移到服务器工作根，只要在每端指定正确的源码根即可。

服务器工作根目录验证：

```bash
python3 -B tools/check_source_transfer.py verify --root splitter_feature_contract_experiment --manifest feature_source_manifest.json --report feature_source_transfer_report.json
```

`verify` 检查清单内文件是否缺失、选定目录是否多了源码，以及原始字节 SHA 是否一致。只有原始字节一致才能通过。`line_endings_only` 只是定位差异，**不会当作通过**，也不会替代原训练/评分契约的代码检查。

可以只检查当前收到的源码而不创建/比较清单：

```bash
python3 -B tools/check_source_transfer.py check splitter_feature_contract_experiment --report feature_source_check.json
```

工具默认只读。只有显式指定的新 JSON 报告/清单可写；已有文件一律拒绝覆盖，报告不能写入 raw/cache/run 证据目录。工具只扫描明确指定的 Python/Shell 源码范围，进入前剪除 data/raw/cache/models/run/runtime 等存储目录；不读取真实缓存或模型。不要把工具或测试复制进旧 engine/实验代码目录：新增 `.py` 本身也可能改变原代码指纹。

## 后续编写代码的约定

1. 以 Python CLI 作为主执行入口，使用现有虚拟环境；多步骤流程由 Python 调度，子进程传参数列表，失败即停止，不依赖 Shell 字符串拼接。
2. 提供 Windows 中转、Linux 执行的完整示例；不将“Windows 中转”误写成“训练程序支持 Windows”。当前训练仍使用 Linux 的进程/锁等能力。
3. 新源码保持 UTF-8 无 BOM、LF；Shell 必须在此格式下通过语法检查。路径含空格需要正确处理。
4. 发布前记录代码包的原始字节 SHA、文件清单和检查结果；Windows 拉取后与上传落地后可再次验证。
5. 当前被冻结的字节 SHA 策略保持不变；若将来引入新的格式无关源码指纹，必须是独立的新契约版本，不能回改旧证明。

## 本次验证

13 项工具/传输测试通过：CRLF/孤立 CR/BOM/非法 UTF-8 检测、默认只读、路径含空格、二进制/证据目录不读取不改动、字节变化/缺失/新增/路径逃逸拒绝、报告不能覆盖、实际冻结摘要函数不受根工具新增影响等。

另外在临时 Git 仓库设置 `core.autocrlf=true`，实际 add/checkout 后 Python/Shell 仍为 LF，而数据及已冻结 runtime Python 的原 CRLF 字节保持不变。这是 Git 行为模拟，并非完整的真实 Windows 服务器执行验证。

完整测试输出见 `WINDOWS_TRANSFER_TESTS_20261027.txt`；现有三个实验目录的 42 个 Python 文件在本次更新前后 SHA 完全一致，证据见 `WINDOWS_TRANSFER_VALIDATION_20261027.json`。没有新的模型训练或覆盖率结论。
