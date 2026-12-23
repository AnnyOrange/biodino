# BioDINO / DINOv3

基于 DINOv3 的生物医学图像自监督训练与评测研究代码，包含显微图像
WebDataset 数据处理、多通道训练，以及分类、回归、分割和跟踪等评测工具。
本仓库是研究分支；上游模型说明见 [MODEL_CARD.md](MODEL_CARD.md)。

## 从这里开始

1. [安装与最小使用示例](docs/INSTALL.md)
2. [代码目录与常用入口](docs/REPOSITORY.md)
3. [评测协议与复现边界](docs/EVALUATION.md)
4. [生成 GitHub 发布目录](docs/PUBLISHING.md)

查找实验调度、资源准入和带日期的入口，见 [scripts 导航](scripts/README.md)。

## 20TB / ViT-7B 训练

见 [20TB / 7B 训练 README](README_20TB_7B.md) 与
[独立 YAML 配置](dinov3/configs/train/microscopy_continual_vit7b16_20tb_draft.yaml)。
面向合作者的 8–16 张 B200，官方权重起训、249,978 次更新；
完整 checkpoint（含 optimizer）和 EMA 导出全部保留。超参数仍在讨论，尚未启动。

## 安装

需要 Python 3.11 或更新版本；训练需要匹配 GPU 环境的 PyTorch。
在仓库根目录执行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

依赖清单是研究环境的基础依赖，没有冻结全部版本。不同任务还可能需要可选依赖、
外部工具或独立数据授权，详见安装说明。本次仓库整理不代表已重新验证全部实验。

## 项目结构

| 目录 | 内容 |
| --- | --- |
| `dinov3/models/`、`dinov3/layers/` | 模型与网络层 |
| `dinov3/train/`、`dinov3/loss/` | 训练循环、优化与损失 |
| `dinov3/data/` | 数据读取、增强、WebDataset 重打包 |
| `dinov3/configs/` | 训练与模型配置 |
| `dinov3/eval/` | 基础评测与生物医学任务 |
| `scripts/` | 实验入口、分析工具和历史集群调度脚本 |
| `Evaluation Rules/` | 版本化评测协议及修正说明 |
| `tests/` | 部分资源控制与评分回归测试 |
| `docs/` | 项目使用与发布说明 |

`scripts/` 中很多带日期的脚本是特定实验的记录，包含机器名、路径与任务预算。
使用前必须配置自己的数据和资源；训练的通用入口是 `dinov3/train/train.py`。
权重、原始数据、运行输出和特征缓存不随源码发布。

## 评测说明

historical screening45、selected29 和完整 V4-ID 是不同范围，不能合并宣称完成。
Multimodal CellSeg 的历史错误配对分数已撤回；当前修正版划分为
`neurips22-author-public52-v2`（1000 train / 101 val / 52 test）。
请先阅读 [评测说明](docs/EVALUATION.md)，再选择对应版本的配置。

## 许可与来源

保留上游 DINOv3 的 [LICENSE.md](LICENSE.md)、版权声明和
[MODEL_CARD.md](MODEL_CARD.md)。模型权重与数据不因本仓库发布而获得额外授权。
第三方实现的来源见各文件头部；本次整理没有更改现有许可证。
