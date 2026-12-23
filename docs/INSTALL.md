# 安装与使用

## 基础环境

使用 Python >= 3.11。先在自己的环境中安装适配 GPU/CUDA 的 PyTorch，
再执行 `python -m pip install -e .`。基础依赖见根目录 `requirements.txt`；
`requirement.txt` 保留为兼容旧命令的入口。

开发工具可通过 `python -m pip install -e '.[dev]'` 安装。
依赖没有完整锁版本，不能据此声称逐样本复现实验；应另外保存实际环境与配置。
本仓库没有提供 `conda.yaml`。

## 构造模型（不下载权重）

在仓库根目录执行：

```python
import torch

model = torch.hub.load(".", "dinov3_vits16", source="local", pretrained=False)
model.eval()
```

`pretrained=False` 仅构造随机初始化模型，不代表加载了 BioDINO 权重。
已有权重需要根据模型架构与 checkpoint 格式单独加载。

## 数据准备

多通道 WebDataset 工具位于 `dinov3/data/repackage/`：

```bash
python dinov3/data/repackage/preprocess_repack.py --help
python dinov3/data/repackage/compute_channel_stats.py --help
```

训练数据前缀由 `dinov3/data/loaders.py` 解释；`packwds:` 对应重打包后的数据。
通道数、通道选择及归一化统计必须和数据一致。

## 训练命令模板

下面只是入口模板，不是已认证的实验配方。设置自己的可用 GPU、数据和权重，
并先检查显存、主机内存及配置中的归一化统计。

```bash
export CUDA_VISIBLE_DEVICES=<your-allocated-gpu-list>
export NPROC=<number-of-allocated-gpus>
export DATA_SHARDS='/path/to/packed/shards-{000000..000999}.tar'
export TEACHER_WEIGHTS='/path/to/compatible/vitl16_teacher.pth'

torchrun --nproc_per_node="$NPROC" -m dinov3.train.train \
  --config-file dinov3/configs/train/microscopy_continual_vitl16.yaml \
  --output-dir ./outputs/my_experiment \
  train.dataset_path="packwds:$DATA_SHARDS" \
  student.resume_from_teacher_chkpt="$TEACHER_WEIGHTS"
```

`<...>` 项必须替换后执行。配置中的 batch、累积次数、学习率与训练预算必须一起检查。
有效全局 batch = 每卡 batch × GPU 数 × 梯度累积次数。
现有 YAML 是研究配置，部分包含原集群的默认路径；通过参数覆盖或复制到自定义配置。

## 可选功能

- 生物医学评测以各任务入口的参数和锁定配置为准。
- 外部 foundation model 可能需要 `timm` 等额外依赖和独立权重。
- 检测、深度估计、文本模型与 CUDA 扩展并非基础安装即可全部运行；
  文本 tokenizer 所需的 BPE 词表不包含在当前源码快照中。
- 原集群的队列、reservation、cron 和 vendor 工具不会由安装过程创建。
