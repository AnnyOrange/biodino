# scripts 导航

本目录包含通用工具和实验专用脚本，按职责索引，保留现有文件路径。
项目目录总览见 [代码导航](../docs/REPOSITORY.md)，评测范围见
[评测说明](../docs/EVALUATION.md)。

## 如何找脚本

| 文件名前缀 | 常见职责 |
| --- | --- |
| `run_`、`launch_` | 任务执行、实验启动 |
| `watch_`、`ensure_`、`supervise_` | 保活、监督与恢复 |
| `manage_`、`accelerate_`、`admit_` | 编排、资源分配与任务入队 |
| `prepare_`、`build_`、`make_` | 数据、配置或报告准备，具体行为需读源码 |
| `audit_`、`check_`、`validate_` | 协议、数据或结果核查 |
| `analyze_`、`summarize_`、`report_` | 分析与汇总 |
| `plot_`、`export_` | 绘图与导出 |
| `unified_paper_` | 统一评测的共享组件和任务实现 |

前缀仅帮助检索，不保证脚本无副作用。带日期的文件表示实验来源，不能仅凭日期
认定已停用或可删除。以下索引说明代码职责，不证明某项任务正在运行或已经完成。

## 统一评测共享组件

| 职责 | 文件 |
| --- | --- |
| 持久队列、任务领取与 worker 生命周期 | [unified_paper_queue.py](unified_paper_queue.py) |
| GPU 策略与禁用槽 | [unified_paper_gpu_policy.py](unified_paper_gpu_policy.py) |
| GPU 准入与预留 | [unified_paper_gpu_admission.py](unified_paper_gpu_admission.py) |
| 主机 RAM 准入 | [unified_paper_host_admission.py](unified_paper_host_admission.py) |
| cgroup 内存限制读取 | [unified_paper_memory.py](unified_paper_memory.py) |
| 统计进程池资源控制 | [unified_paper_statistics_resources.py](unified_paper_statistics_resources.py) |
| 监控与汇总 | [watch_unified_paper.py](watch_unified_paper.py) |

## 实验入口索引

| 实验范围 | 入口 / 编排 |
| --- | --- |
| 20TB selected29 补测 | [worker](run_20tb_selected29_fill_worker_20261021.py)、[结果管理](manage_20tb_selected29_fill_20261021.py) |
| historical screening45 约 8k 补测 | [执行](run_screening45_8k_20261024.py)、[监控](watch_screening45_8k_20261024.py) |
| hxw S+ / B / H+ 20TB | [训练监督](supervise_sbh_20tb_hxw_20261027.py)、[监控](watch_sbh_20tb_hxw_20261027.py)、[受限预算评测](run_sbh_screening45_bounded_20261030.py) |
| H100 L 多 seed | [执行](run_l_seed_repeats_h100_20261028.py)、[LC25000 分组评测](run_lc25000_h100_grouped_20261029.py) |
| 100TB / 1PB 七类补测 | [执行](run_unified_paper_seven_family_20261029.py)、[监控](watch_seven_family_20261029.py)、[报告](report_seven_family_20261029.py) |
| 发布源码目录 | [prepare_github_release.py](prepare_github_release.py)、[发布说明](../docs/PUBLISHING.md) |

这些实验的协议、预算和执行资源各自独立。使用前读取对应源码及本地
`AGENTS.md` 的最新授权，并核验当前状态和真实进程。源码导航不构成启动授权。

## 修改与整理边界

新增可复用的模型、数据和指标逻辑优先放入 `dinov3/` 的对应模块；实验参数与
机器编排放在实验入口中。新增入口应写明用途、输入、输出和是否启动远程任务。

迁移已有脚本前，检查 Python 导入、子进程命令、cron、远程部署及锁定源码清单的
路径依赖；涉及源码哈希的实验需遵守原校验流程。先保留兼容入口，再逐项迁移。
资源准入和进程回收组件应配合 `../tests/` 的相关回归测试验证。

历史脚本的归档需要核验实际调用方、未完成队列和复现依赖。缓存清理另按消费者与
结果校验执行，不能作为代码目录整理的一部分批量删除。
