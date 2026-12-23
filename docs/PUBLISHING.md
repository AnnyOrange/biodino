# 发布到 GitHub

## 为什么使用独立发布目录

原工作仓库同时承担实验调度，已跟踪部分运行报告和本机操作说明。
`.gitignore` 不会移除已经跟踪的文件，也不会清理 Git 历史。
因此发布工具从当前工作树生成独立源码快照，包含未提交的新代码，不复制原 `.git`。
原工作仓库与运行中的任务保留原路径。发布目录使用专门的 `.gitignore`，
避免原工作站规则忽略源码脚本或子目录 README。

## 检查并导出

在原工作仓库根目录执行：

```bash
python scripts/prepare_github_release.py --check
python scripts/prepare_github_release.py --destination ./outputs/github_release/biodino
```

目标目录必须不存在，以避免覆盖已有内容。需要重新导出时使用新目录名。
导出以 Git 跟踪文件和未忽略的新文件为候选，再应用公开源码白名单。
未知扩展名和被忽略的本地文件不会自动发布。

导出排除所有 README、`docs/`、整个 `Evaluation Rules/`、`.github/workflows`、
`outputs/00_reports`、`plot/`、专门绘图脚本、其它 Markdown 记录、运行输出、
缓存、权重、数据、notebook 输出、实验 plans、本机 AGENTS
与编辑器配置；阻止符号链接、大于 10 MiB 的单文件、二进制内容及部分常见凭据格式。
凭据检查是启发式检查，不保证识别所有秘密；代码中的集群路径与机器别名仍可能存在。
SHA256 清单 `release-manifest.json` 记录每个发布文件，以及原工作仓库的基准 commit。
这不等于冻结实验环境或重新验收科学结果。

## 上传源码快照

在 GitHub 创建一个空仓库，然后在**发布目录**执行（替换远程地址）：

```bash
git init -b main
git add .
git diff --cached --stat
git commit -m "Prepare BioDINO source release"
git remote add origin git@github.com:YOUR_ACCOUNT/YOUR_REPOSITORY.git
git push -u origin main
```

这些命令用于新的空远程仓库。同步到现有远程时，应基于远程 main 创建独立工作目录，
用本发布快照更新文件并提交正常的非强制推送；这只清理当前目录树，不清除 Git 历史。
原工作仓库的 origin 不会被发布工具修改。

## 发布检查范围

本次整理检查源码打包、必要文件、排除规则、常见凭据模式和文件完整性。
不安装或替换当前训练环境，不启动训练、远程调度或完整评测。
许可证、上游版权与模型卡按原文件保留。
