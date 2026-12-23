# 20TB / DINOv3 ViT-7B 训练

**状态：超参数讨论稿，未启动训练。**

配置：[microscopy_continual_vit7b16_20tb_draft.yaml](dinov3/configs/train/microscopy_continual_vit7b16_20tb_draft.yaml)。
已经确定的要求：保留每个保存点的完整模型与 optimizer，以及所有 EMA 导出。
已确定：合作者的 8–16 张 B200、官方 7B 权重起训、与 L 相同的 249,978 次更新。
学习率、warmup、microbatch 和保存间隔仍待讨论；下列数值是当前提案。

## 1. 训练目标与数据

从兼容的官方 ViT-7B/16 权重进行生物医学继续预训练，使用 DINO + iBOT + KoLeo，
不启用 GRAM、LoRA、domain routing 或 bio residual。student 和 teacher 均为 3 通道。
这是一份新的训练提案，不是对旧 7B 任务的恢复指令。

延用仓库历史 20TB route2 配方：

| 数据部分 | 混合采样权重 | 环境变量 |
| --- | ---: | --- |
| curated 1TB | 0.09 | `DATA_1TB_DIR` |
| curated 4TB | 0.21 | `DATA_4TB_DIR` |
| route2 r0 | 0.5581 | `DATA_ROUTE2_DIR` |
| route2 r9 | 0.1419 | `DATA_ROUTE2_DIR` |

合作者的数据来源（Hugging Face）：

| 训练数据流 | 抽样比例 | 数据集仓库 | 解压后的 shard 匹配规则 |
| --- | ---: | --- | --- |
| curated 1TB | 9% | [microscopy-100k-patched](https://huggingface.co/datasets/annyorange/microscopy-100k-patched) | `filtered_mixed_train_w*.tar` |
| 新增 4TB | 21% | [4tb](https://huggingface.co/datasets/annyorange/4tb) | `filtered_mixed_train*.tar` |
| route2 r0 | 55.81% | [dataset-1-20](https://huggingface.co/datasets/zijinganny/dataset-1-20) 与 [dataset-2-20](https://huggingface.co/datasets/AnnyZijing/dataset-2-20) 共同提供 | `filtered_projection_20TB_nested-r0*.tar` |
| route2 r9 | 14.19% | 同上两个仓库 | `filtered_projection_20TB_nested-r9*.tar` |

两个 route2 仓库是下载来源，不按仓库名称推断各自对应 r0 或 r9；按实际
shard 文件名归类到 `DATA_ROUTE2_DIR`，并确认 r0、r9 两组都存在。
1TB 与 4TB 合计占 30%，route2 合计占 70%。这四个比例是训练采样权重，
不是各仓库的下载体积比例；下载后的图像数据不包含在交付包里。

使用 `mixwds_robust:` 和 `pct=1,99`。采样权重之和为 1；它们是 sampler 配置权重，
不能理解为按 TB 数均匀遍历。20TB 是数据范围名称，不代表每个 epoch 恰好遍历 20TB。
RGB mean/std 沿用该历史混合配方；改变数据组成后需重新核查统计。

数据配比与统计的代码依据：`scripts/launch_7b_20tb_hxw_20261015.sh`。
7B 的 GB1024 / LR3e-5 / beta2=0.999 / clip=3 设置依据：
`scripts/switch_7b_to_b1024_20261019.py`。这些旧脚本仅作为配方依据，**不要用来启动本方案**：
它们会覆盖预算、保存策略或使用固定集群路径。

## 2. 超参数提案

| 参数 | 当前配置 | 讨论依据 / 待定项 |
| --- | --- | --- |
| 有效全局 batch | 1024 | 与 L 对照，也延续此前修正后的 7B 配方 |
| 单卡 microbatch / 累积 | 64 / 2（8 卡）；64 / 1（16 卡） | 吞吐目标，需在 B200 实测峰值后确认 |
| 总更新次数 | 61 × 4098 = 249,978 | 已确认与 L 的长预算对照；不是旧 7B 的 3000 更新 |
| 数据访问次数 | 255,977,472 | 更新次数 × GB1024；不是唯一图像数 |
| 优化器 | AdamW，betas=(0.9, 0.999) | 延用修正后的 7B 配方 |
| 峰值 LR / 最低 LR | 3e-5 / 1e-6 | 建议先用 7B 已有配方；若要求 LR 也与 L 一致，可讨论 1e-4 |
| LR 日程 | warmup 后 cosine，固定 batch scaling | warmup 3 × 4098 = 12,294 更新 |
| Weight decay | 0.04 → 0.2 | cosine 日程 |
| 梯度裁剪 | 3.0 | 与修正后的 7B 配方一致 |
| Layer-wise decay / patch embed LR multiplier | 0.98 / 0.2 | 沿用 7B HS6 配方；并非全部超参数与 L 相同 |
| EMA momentum | 0.992 → 1.0 | 原有 cosine 日程 |
| Teacher temperature | 0.04 → 0.07 | warmup 30 × 4098 = 122,940 更新，需讨论是否过长 |
| 最后一层冻结 | 1 × 4098 更新 | 沿用按 epoch 表达的设置，换预算后需一起确认 |
| Crops | 2 个 global 256；8 个 local 112 | `bio_safe` 增强 |
| DINO / iBOT / KoLeo 权重 | 1.0 / 1.0 / 0.1 | 不启用 GRAM |
| Drop path | 0.4 | 沿用 7B 配方 |
| 精度与分布式 | FSDP，bf16 compute / fp32 reduce；FP8 关闭 | 以目标机器实际可用环境核验 |
| 激活重计算 | 开启，普通模式 | 先保留内存余量；full 模式作为显存不足时的备选 |
| Teacher / AdamW CPU offload | 均关闭 | B200 优先让计算与状态留在 GPU，避免 CPU 传输瓶颈 |
| Seed | 0 | 单次训练提案 |

梯度累积不会扩大每个 microbatch 内的 KoLeo 样本组。
即便全局 batch 相同，不同 microbatch / GPU 数也不能声称逐样本数值等价。
若实测 microbatch 64 不够稳妥，统一降为 32：8 卡累积 4 次，16 卡累积 2 次。
不要只为增大 microbatch 打开 CPU offload；先比较端到端吞吐与峰值内存。

## 3. 保存所有 checkpoint 和 optimizer

```yaml
train:
  sharded_eval_checkpoint: true
evaluation:
  eval_period_iterations: 4098
checkpointing:
  period: 4098
  max_to_keep: null
  sharded: true
```

- 每 4098 次 **optimizer update** 保存一份完整训练状态，同时导出 EMA。
- `max_to_keep: null` 在当前 `keep_last_n_checkpoints()` 中直接返回，不删除任何保存点。
- 完整 DCP 包含 `model`、`optimizer`、`iteration`；模型状态包括 student、teacher 和训练 head 等。
- EMA 导出只用于评测，不包含 optimizer，不能代替完整恢复 checkpoint。
- 保留全部 `.metadata` 和 `.distcp` 文件；单独一个 shard 不是可恢复 checkpoint。
- 不使用旧 supervisor、retention cron 或清理脚本，否则它们可能覆盖本配置或删除旧状态。

当前预算恰好有 **61 个完整保存点 + 61 个 EMA 导出点**。文件结构示例：

```text
$TRAIN_OUTPUT_DIR/
  config.yaml
  training_metrics.json
  raw_loss_metrics.jsonl
  ckpt/
    4097/       # 已完成 4098 次更新；目录使用 zero-based iteration
      .metadata
      *.distcp
    8195/
    ...
    249977/     # 最后一个完整保存点
  eval/
    training_4097/sharded_teacher_checkpoint/
    ...
    training_249977/sharded_teacher_checkpoint/
```

“全部保留”指所有定期保存点，不是每一步都保存。当前循环只在保存间隔触发保存，
不会因中途退出自动补存末尾；改变总步数时须保证最终步落在保存点上。
导出先于完整状态保存，看到 EMA 目录不代表同一步的 optimizer 已写完。
DCP 写入完成后才从临时目录重命名到数字目录；验收还应检查元数据、分片长度及真实恢复。

### 存储预算

7B 的参数和 AdamW 状态很大。可先按每份完整状态 **100–140 GiB**、
每份 EMA **25–35 GiB** 做规划估算（不是本配置实测值）。61 个点约需 **7.4–10.4 TiB**，
另预留临时写入、日志与文件系统余量。应在第一个完整保存点后按实际大小重新计算。
磁盘不足时应在保存点安全停训并扩容，不能自动删除旧 checkpoint 来继续跑。

更密集地保存可以减少故障回滚步数，也会增加存储和 I/O。
4098 只是当前提案；若需要约 488 更新一份的细曲线，容量会显著增加，且需处理最终保存点。

## 4. 配置路径与启动模板

以下命令需在超参数和机器分配确定后使用。配置仅引用本地路径，不负责下载或跨楼传权重。
不要把 GPU 编号模板当作当前集群使用授权。

```bash
export DATA_1TB_DIR='/path/to/curated_1tb'
export DATA_4TB_DIR='/path/to/curated_4tb'
export DATA_ROUTE2_DIR='/path/to/route2_15tb'
export INIT_7B_WEIGHTS='/path/to/compatible_official_7b.pth'
export TRAIN_OUTPUT_DIR='/path/to/new_20tb_7b_run'
# 由实际批准分配填写；默认配置假定 8 卡。
export CUDA_VISIBLE_DEVICES='YOUR_ALLOCATED_GPU_LIST'
export NPROC=8
export PYTORCH_ALLOC_CONF=expandable_segments:True
# 默认每 rank 一个 DCP 文件；若实测保存期主机 RAM 过高，再讨论改为 0（更多文件）。
export DINOV3_DCP_SINGLE_FILE_PER_RANK=1
```

首次启动必须使用新的空输出目录，以免覆盖已有训练状态：

```bash
torchrun --standalone --nproc_per_node="$NPROC" -m dinov3.train.train \
  --config-file dinov3/configs/train/microscopy_continual_vit7b16_20tb_draft.yaml \
  --output-dir "$TRAIN_OUTPUT_DIR" --seed 0 \
  --no-resume --expected-start-iteration 0
```

`8 × 64 × 2 = 1024`。如果改成 16 卡、每卡 batch 64，需要在命令末尾追加
`optim.gradient_accumulation_steps=1`；不能只改卡数却不检查有效 batch。
使用配置中给出的 shard 匹配规则前，应核实每一组都匹配真实数据，数据授权和划分一致。

### 两节点、每节点 8 张 B200

如果 16 卡是两台机器，每台机器都运行下列命令，各自设置 `NODE_RANK=0` / `1`；
`MASTER_ADDR` 是双方可达的 rank 0 地址，`MASTER_PORT` 相同。两端需相同代码、
环境、初始化权重与数据映射，并使用所有 rank 可访问的同一个 checkpoint 文件系统。
不要把单节点 `--standalone --nproc_per_node=16` 用在两节点场景。

```bash
torchrun --nnodes=2 --nproc_per_node=8 \
  --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  -m dinov3.train.train \
  --config-file dinov3/configs/train/microscopy_continual_vit7b16_20tb_draft.yaml \
  --output-dir "$TRAIN_OUTPUT_DIR" --seed 0 \
  --no-resume --expected-start-iteration 0 \
  optim.gradient_accumulation_steps=1
```

跨节点训练必须先确认 NCCL 通信与网络性能；不能假定 16 卡必定比单机 8 卡划算。
不继承历史 5090 启动脚本中的 `NCCL_P2P_DISABLE=1` / `NCCL_IB_DISABLE=1`。

## 5. 从完整状态恢复

使用同一训练目录、同一日程与数据配置，去掉 `--no-resume`。
例如从 `ckpt/4097/` 恢复：

```bash
torchrun --standalone --nproc_per_node="$NPROC" -m dinov3.train.train \
  --config-file dinov3/configs/train/microscopy_continual_vit7b16_20tb_draft.yaml \
  --output-dir "$TRAIN_OUTPUT_DIR" --seed 0 \
  --expected-start-iteration 4098
```

程序自动寻找 `ckpt/` 下最新数字目录，加载模型与 optimizer，从下一次更新继续。
如果最新保存点不同，`--expected-start-iteration` 应改为真实值；不匹配时应排查，不能绕过。
恢复前核实最近的 DCP 完整，保留完整日程；不能拿 EMA 权重启动新 optimizer 后称为恢复。
当前入口在恢复前仍执行模型初始化，因此原初始化权重路径应继续可访问。

完整模型/optimizer 恢复不代表数据迭代器和 RNG 逐样本重放；当前通用保存调用没有显式保存这些状态。
单独从某个历史点分叉时应使用新输出目录，避免同名 checkpoint 被 `overwrite=True` 覆盖。

## 6. 启动前要定下来的事情

1. 已确认官方权重起训、249,978 次更新，保留全部模型和 optimizer 保存点。
2. 确认 8 卡还是 16 卡、节点拓扑、主机 RAM、网络与可用存储；据此实测 microbatch。
3. 是否先比较两档 LR 的早期验证曲线，再定正式长训练的 LR。
4. LR：沿用 7B 的 `3e-5`，还是把 `1e-4` 作为受控比较。
5. Warmup、teacher 温度和冻结阶段：按上述长预算，还是换成明确的较短更新数。
6. 保存间隔：全部保留已确定；保存频率需兼顾恢复代价、评测密度和磁盘容量。

每个 EMA 导出最终需要接入对应评测队列，但本 README 和 YAML 本身不会启动队列。
历史 screening45 与完整 V4-ID 必须分别标记，不能把仅有权重或部分结果当作评测完成。

## 7. 资源充足时建议怎么做

首选 16 张互联良好的 B200，目标 `16 × 64 × 1 = GB1024`；
如果跨节点网络成为瓶颈，则比较单机 8 卡 `8 × 64 × 2` 的实际 images/s 和 GPU-hours。
标准 DGX B200 配置为 8 卡共 1440 GB GPU 显存、NVLink/NVSwitch 互联；
合作方机器的实际配置仍需核实，不能把单节点规格推广为跨节点带宽。
规格来源：[NVIDIA DGX B200 User Guide](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html)。

推荐顺序：

1. 在目标机器做独立的加载、稳定更新、完整 DCP 写入和恢复验证，记录训练期与保存期峰值。
   这些临时验证与正式 run 分目录，不把短跑结果冒充正式实验。
2. 先用 BF16、无 CPU offload、现有裁剪和损失配置建立基线。
   FP8、compile、减少重计算等作为单独吞吐候选验证，不同时改变数据/精度/优化器。
3. 为了训练效果，优先比较 `3e-5` 和 `1e-4` 两档 LR，使用相同官方起点、
   数据配方、种子、完整 61-epoch 日程与验证指标。
   若保留当前 12,294 更新 warmup，首轮比较可到 16,392 更新，
   通过 `train.max_updates=16392` 限制运行，**不能把 optim.epochs 改成 4 来压缩日程**。
   两个候选都保存完整状态，选定候选后从其状态续跑至总计 249,978 更新。
   早期结果不保证最终最佳；额外调参计算需单独计入，不能声称总计算与 L 完全相同。
4. 如严格要求超参数也和 L 一致，应先复核 L 的实际配置，使用相同 LR 等设置作主对照；
   本文的 7B 专用 LR、layer decay、drop path 等构成不同配方，需要如实说明。
5. 给数据读取、保存与评测预留资源。新增 checkpoint 自动排队评测；
   评测队列需在合作者环境独立配置，不能直接运行本仓库的历史集群脚本。

这里给出的是可检验的实验方案，没有依据宣称某一档 LR 已经是最佳。
