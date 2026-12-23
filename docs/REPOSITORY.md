# 目录导航

源码保持原路径，以兼容脚本导入、锁定源码校验和仍在运行的实验。

本页按职责查找代码；实验脚本索引见 [scripts 导航](../scripts/README.md)。
安装见 [INSTALL.md](INSTALL.md)，评测范围见 [EVALUATION.md](EVALUATION.md)，
发布流程见 [PUBLISHING.md](PUBLISHING.md)。

## 目录职责

| 层次 | 目录 | 查找内容 |
| --- | --- | --- |
| 模型 | `dinov3/models/`、`dinov3/layers/`、`dinov3/hub/` | 模型构造、网络层、预训练模型接口 |
| 训练 | `dinov3/train/`、`dinov3/loss/` | 训练循环、EMA、优化参数与损失 |
| 数据 | `dinov3/data/` | 数据集、采样、增强与重打包 |
| 配置 | `dinov3/configs/` | 模型和训练 YAML |
| 分布式基础设施 | `dinov3/distributed/`、`dinov3/fsdp/`、`dinov3/checkpointer/` | 分布式初始化、模型分片与保存恢复 |
| 科学评测 | `dinov3/eval/` | 任务实现、指标与特征评测 |
| 实验编排 | `scripts/` | 启动、调度、资源准入、汇总与实验专用工具 |
| 回归测试 | `dinov3/tests/`、`tests/` | 模型、数据、任务协议及调度资源保护测试 |
| 协议与说明 | `Evaluation Rules/`、`docs/` | 版本化评测约定、安装和使用说明 |
| 本地运行产物 | `outputs/`、`benchmark_runs/`、`logs/` | 结果、状态、日志及运行记录；不作为源码入口 |

两个测试目录均有现存测试，查找回归覆盖时需同时检查。

## 常用入口

| 目的 | 入口 |
| --- | --- |
| 训练 | `dinov3/train/train.py` |
| 训练配置 | `dinov3/configs/train/` |
| 模型构造 | `dinov3/models/`、`hubconf.py` |
| 多通道 patch embedding | `dinov3/layers/patch_embed.py` |
| 数据工厂 | `dinov3/data/loaders.py` |
| 数据重打包 | `dinov3/data/repackage/` |
| k-NN / linear 评测 | `dinov3/eval/knn.py`、`dinov3/eval/linear.py` |
| 生物医学综合评测 | `dinov3/eval/bio_benchmark.py` |
| 分割线性探针 | `dinov3/eval/bio_segmentation/scripts/run_linear_probe_pipeline.py` |
| CTC 评分 | `dinov3/eval/bio_tracking/ctc_metrics_requested.py` |
| 稀疏 mask 匹配 | `dinov3/eval/bio_tracking/ctc_mask_matching.py` |
| 主机 / GPU 准入 | `scripts/unified_paper_host_admission.py`、`scripts/unified_paper_gpu_admission.py` |
| 发布快照 | `scripts/prepare_github_release.py` |

## scripts 的使用边界

`run_*` / `launch_*` 通常是实验入口；`watch_*` / `ensure_*` / `manage_*`
通常负责调度与恢复；`plot_*` / `summarize_*` / `export_*` 通常负责分析导出。
这只是导航约定，具体行为以源码为准。

带日期、主机名、集群路径的脚本保留用于追溯实验。它们可能启动远程任务、
修改队列或依赖未发布的运行状态，不能作为通用 quickstart 直接执行。
已有的运行报告、集群授权、现场 incident 记录与缓存留在本机。

## 发布边界

发布包含当前工作树的源码、测试、当前 V4 协议和公共文档；排除 `.git` 历史、
`.github/workflows`、`outputs/00_reports`、`plot/` 及专门绘图脚本、旧协议记录、
本机 `AGENTS.md`、编辑器配置、运行输出、实验 plans、notebooks 的嵌入输出、
权重、数据和缓存。不会移动或删除原工作目录中的文件。
协议文件引用的内部运行结果不会随源码发布，因此链接到这些结果的证据需另行提供。
