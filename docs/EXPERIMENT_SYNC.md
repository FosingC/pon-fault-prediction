# 在 Linux 服务器自动同步离线实验代码

在 Mac 上完成修改、测试并提交到私有仓库 `FosingC/pon-fault-prediction` 的 `main` 后，服务器每两分钟检查一次。未提交的 Mac 文件不会同步。服务器只准备代码，实验由你手动启动。同步器不会启动训练、回放、拓扑采集或线上服务，也不会上传服务器数据。

## 首次安装

使用运行实验的普通用户。准备稳定可用的 Python 3.9 或更高版本、Git、可用的用户 crontab 和无需交互的仓库只读权限。安装会记录 Python 的绝对路径，建议先退出临时虚拟环境。安装或暂停时请避免同时编辑用户定时任务。

使用全新的专用目录 `~/pon-code/repo`，保留原项目和运行目录。示例使用 SSH。若服务器使用 HTTPS，将 clone 的地址换成 `https://github.com/FosingC/pon-fault-prediction.git`，继续使用已有凭据管理方式。不要把口令或令牌写入地址或日志。

```bash
mkdir -p "$HOME/pon-code"
git clone --branch main --single-branch git@github.com:FosingC/pon-fault-prediction.git "$HOME/pon-code/repo"
python3 -I -B "$HOME/pon-code/repo/tools/pon_sync.py" install
```

看到 `[installed]` 表示首版已校验并加入当前用户的 crontab。安装会先在精简环境中尝试获取 main，登录终端中的临时 SSH 代理、代理变量和密码提示不会传给定时任务。若已有专用克隆且来源与路径均正确，直接运行最后一行。脚本只管理带 `# pon-experiments-sync-v1` 标记的任务，写入前将原列表备份为仅本人可读写的 `~/pon-code/crontab.before`。备份可能含其他任务的私有设置，请勿回传。

首次安装后检查一次，再等约三分钟查看 `checked_utc` 是否推进，确认定时调度生效。状态记录最近一次同步尝试，暂停后会保留。

```bash
crontab -l | grep -F '# pon-experiments-sync-v1'
python3 -I -B "$HOME/pon-code/repo/tools/pon_sync.py" status
```

## 启动实验

在原先存放 `run_feature_contract_v1` 的**父目录**打开终端，使用已有实验环境。每个新任务先固定一次代码路径，保留打印出的路径供续跑。不要在运行中反复通过 `current` 读取新版本。

```bash
PON_CODE="$(readlink -f "$HOME/pon-code/current")"
echo "$PON_CODE"
python3 -B "$PON_CODE/experiments/splitter_om29_diagnostics/run_diagnostics.py" ranks --output run_om29_ranks_v1
```

`ranks` 只核对已保存的榜单和轨迹。它不读取模型、原始快照或缓存，无法证明数据迁移完整。后续参见 [OM29 运行与回传](../experiments/splitter_om29_diagnostics/README.md)。如果回放清单的绝对缓存路径在新机器上失效，先核实迁移后的目录与文件元数据，保留原清单。其他历史实验仍需各自原有的数据、依赖目录和命令参数。将结果和日志写入快照之外的工作目录。

## 日常维护

| 操作 | 命令 |
|---|---|
| 立即同步一次，或服务器未提供 cron 时手动同步 | `python3 -I -B "$HOME/pon-code/repo/tools/pon_sync.py" sync` |
| 查看最近检查时间、版本、文件数和错误 | `python3 -I -B "$HOME/pon-code/repo/tools/pon_sync.py" status` |
| 暂停定时检查，保留已下载版本 | `python3 -I -B "$HOME/pon-code/repo/tools/pon_sync.py" pause` |
| 恢复检查并立即同步 | `python3 -I -B "$HOME/pon-code/repo/tools/pon_sync.py" install` |
| 查看最近的更新或错误 | `tail -n 20 "$HOME/pon-code/sync.log"` |

专用 Git 克隆包含仓库内容。同步器只 fetch，不自动更新安装时的工作区，也不运行下载的实验代码。排查版本时查看 `status` 或 `readlink -f "$HOME/pon-code/current"`。克隆中的 HEAD 仍指向安装版本。

发布范围由 [实验目录清单](../tools/experiment_sources.txt) 与本机安装时的清单共同限制。只有指定目录内的 Python、Shell、Markdown 和指定的测试列清单进入版本目录。跳过旧 TXT 日志和其他 JSON，遇到符号链接、模型、CSV、其他不支持的文件、超限文件或带 CRLF 的脚本会停止发布。单文件最大 2 MiB，单版合计最大 32 MiB。增加目录或升级同步器时，需人工审阅专用克隆内的变更。现有目录内更新代码不需要重新安装。

每个通过校验的版本存入 `~/pon-code/releases/<commit>`，完成后原子切换 `current`。下载或校验失败时，查看最近状态并修复原因，下一次检查会重试。旧版本持续保留，定期检查磁盘空间。重现实验时直接使用日志记录的完整版本路径，勿覆盖原输出或移除仍需续跑的版本。

开发机可用 `python3 -B tests/test_pon_sync.py -v` 在临时 Git 仓库中验证。测试模拟 crontab，不改本机调度。
