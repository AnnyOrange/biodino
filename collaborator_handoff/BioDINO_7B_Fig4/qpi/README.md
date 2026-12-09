# Fig.4 QPI 实验交接包（给 ViT-7B 合作方）

本目录让合作方用**自己的冻结 ViT-7B DINOv3 式 backbone**（embed_dim 4096、40 个 block，用
`dinov3.eval.bio_segmentation.model_utils.load_dinov3_backbone(ckpt, config_yaml)` 加载）
重跑我们 Fig.4 的 QPI（定量相位成像）实验。**协议、划分、超参数与我们完全一致**；只有路径和
backbone 变成参数。四个 MorphoGenie VAE 编码器以及我们的 BioPanorama（L，lw5 step 79543）的特征
已经随包提供（`data/features/`），合作方**不需要** MorphoGenie 的 VAE 权重，也不需要我们的权重。

## 重要说明（请在任何汇报中保留）

- 这是在 MorphoGenie **公开代码示例的划分**（`train_test_split(test_size=0.3, random_state=1)`，
  按路径排序的图像列表）上做的**配对比较**，**不是**对论文 Fig. 6b 的复现。论文 Fig. 6b 的逐图像
  划分与决策树设置无法从公开文件恢复，论文里的 F1 数值不能与这里的分数直接相比。
- **CCy（细胞周期 G1/S/G2）对 BioPanorama 是一个有保留/负面的结果**：BioPanorama 不优于最好的
  MorphoGenie 编码器，S 期召回只有约 0.39–0.46。LC 是三种细胞系的识别，不能说明病人或亚型层面的泛化。
- **微调（`finetune_ccy_suxin.py`）和 FINO 不属于本协议**，不要运行，也不要把它们的结果与冻结特征
  结果合并。本包只包括冻结 backbone + 线性/决策树读出。
- T-cells、Batches 为补充实验，有供体/批次混杂的限制（见 `reference/s20/LIMITATIONS.md`）。

## 目录

```
qpi/
  README.md                     本文件
  SHA256SUMS                    本目录下所有文件的 sha256
  code/
    qpi_common.py               路径/环境变量、图像列表、身份校验
    verify_qpi_data.py          校验下载的 QPI 图像（数量、顺序、标签、paths_sha256、逐图 sha256）
    extract_qpi_features.py     对新 backbone 提取特征（唯一需要 GPU 的步骤）
    score_qpi_features.py       CCy/LC 主评分（树 + 线性探针，标签比例曲线，5 次抽样）
    robustness_lc.py            LC 20 次配对抽样 + 2000 次 bootstrap
    plot_qpi_label_curves.py    CCy/LC 标签曲线图
    plot_lc_robustness.py       LC 20 次抽样曲线图
    plot_lc_lda.py              LC 测试细胞的 LDA 投影与 silhouette（Fig. 4d，CPU，约 1 分钟）
    score_qpi_s20.py            补充：T-cells、Batches
    check_scoring_reproduces.py 在我们提供的 BioPanorama 特征上复算，确认评分环境（CPU）
    run_qpi_new_encoder.sh      一键串起提取→评分→稳健性→画图
  data/
    features/                   <encoder>_to_<task>.npz/.json，encoder ∈ {BioPanorama, CCy, LC, CPA, EMT}，
                                task ∈ {CCy, LC, Batches, TCells}（共 40 个文件）
    CCy_split.json, LC_split.json   固定的训练/测试图像路径与 paths_sha256
    scores_protocol.json        我们评分时写出的 protocol.json
    qpi_image_sha256.txt        我们使用的 68,088 张 PNG 的逐图 sha256（相对 ProcessedDatasets 的路径）
  reference/                    我们的结果（BioPanorama 与四个 MorphoGenie 编码器）
    all_scores.csv/json, label_budget_curves.png
    lc_robustness/              summary.csv/json, draw_scores.csv, five_percent_stats.json, protocol.json, png
    s20/                        all_results.csv/json, 各划分 JSON, LIMITATIONS.md, image_audit.json
    BioPanorama_reference_REPORT.md  我们的原始报告（权威说明）
```

特征文件格式：`paths`（相对 ProcessedDatasets 的路径，按路径排序）、`labels`（字符串）、`mean`
（DINOv3 式：L2 归一化后的 float16 向量；MorphoGenie：10 维后验均值）以及 MorphoGenie 才有的 `sample`
（固定随机种子采样的 10 维编码，评分用的就是它，与官方推理脚本一致）。DINOv3 式编码器评分用 `mean`。

## 1. 数据下载

数据来自 MorphoGenie 的 figshare：<https://doi.org/10.6084/m9.figshare.30040564>。只需要
`ProcessedDatasets.zip`（477,812,348 字节，md5 `929cb9fa586b27c3e18cc668b010442d`，
sha256 `c9c158f63af6ede71d9581df72958a6896388968e2ad25b2c9128e41b1eb261f`；我们当时的下载地址为
`https://ndownloader.figshare.com/files/57613768`）。解压后只用以下子目录：

```
ProcessedDatasets/
  CCy/{G1,G2,S}/...png                    2,722 张（主实验）
  LC/Selected/{H1975,H2170,H526}/Proc/...png   5,997 张（主实验）
  T-Cells/{CD4,CD4CD25,CD8,CD8CD25}/...png    10,587 张（补充）
  Batches/WithCellTypes/<Batch>/<细胞系>/...png 48,782 张（补充）
```

其余子目录（EMT、LiveCell、CPA2、Drug_BF 等）不用。MorphoGenie 的 `Models.zip`（VAE/GAN 权重）不需要。

```bash
unzip ProcessedDatasets.zip 'ProcessedDatasets/CCy/*' 'ProcessedDatasets/LC/*' \
      'ProcessedDatasets/T-Cells/*' 'ProcessedDatasets/Batches/*' -d /path/to/morphogenie
export QPI_DATA_ROOT=/path/to/morphogenie/ProcessedDatasets
```

## 2. 校验划分与图像

图像列表 = 在各任务根目录下 `sorted(rglob('*.png'))`，路径相对 `ProcessedDatasets`；
`paths_sha256 = sha256('\n'.join(相对路径))`。`CCy_split.json` / `LC_split.json` 里记录了它
（CCy `df05d96c…a4df`，LC `f0208b6c…1af51`）以及完整的 train/test 路径列表（CCy 1,905/817，
LC 4,197/1,800）。

```bash
python code/verify_qpi_data.py --qpi-root "$QPI_DATA_ROOT" --tasks CCy LC --hash
# 补充实验另加: --tasks CCy LC TCells Batches
```

全部 `OK` 才继续。`extract_qpi_features.py` 每次运行前也会做同样的列表/顺序/标签/paths_sha256 检查，
不一致直接拒绝运行；评分脚本会核对生成的划分与 `data/*_split.json` 逐项相同。

## 3. 环境

- 提取：合作方自己的 dinov3 仓库（需包含 `dinov3.eval.bio_frozen_eval.encoder.Dinov3CkptEncoder`、
  `dinov3.eval.bio_segmentation.model_utils.load_dinov3_backbone`、`dinov3.configs.get_default_config`），
  torch + torchvision + PIL + omegaconf，单卡 GPU。
- 评分：numpy、scipy、scikit-learn、matplotlib，只用 CPU。我们的版本：python 3.12、numpy 2.4.3、
  scipy 1.17.1、scikit-learn 1.8.0。

### 参数 / 环境变量

| 环境变量 | 命令行 | 含义 | 默认 |
| --- | --- | --- | --- |
| `QPI_DATA_ROOT` | `--qpi-root` | ProcessedDatasets 目录 | 必填（提取、校验） |
| `DINOV3_REPO` | `--repo` | dinov3 仓库根目录（可 `import dinov3`） | 必填（提取） |
| `QPI_CKPT` | `--ckpt` | backbone 权重（合并的 .pth 或 DCP 目录） | 必填（提取） |
| `QPI_CONFIG` | `--config` | backbone 配置 yaml，**`student.fp8_enabled` 必须为 false** | 必填（提取） |
| `QPI_NEW_ENCODER` | `--encoder`（提取）/ `--new-encoder`（评分） | 新编码器名 | `BioDINO7B` |
| `QPI_FEATURE_DIR` | `--out-dir`（提取）/ `--features-dir`（评分） | 特征目录 | `qpi/data/features` |
| `QPI_OUT_DIR` | `--out-dir`（评分/画图） | 评分输出目录 | `./qpi_outputs` |
| — | `--include-biopanorama` | 评分时把我们的 BioPanorama 也作为一列 | 关 |

新编码器的特征放在 `QPI_FEATURE_DIR`；四个 MorphoGenie 与 BioPanorama 若不在该目录，自动从
`qpi/data/features` 读取。名称 `BioPanorama/CCy/LC/CPA/EMT` 被保留，不能用作新编码器名。

**fp8 保护**：提取脚本把配置与仓库默认配置合并后检查 `student.fp8_enabled`，为 true 就拒绝运行。
（我们此前一次官方 7B 评测因为配置里带着 `fp8_enabled: true` 而全部作废。）

## 4. 步骤

```bash
cd qpi
export QPI_DATA_ROOT=/path/to/ProcessedDatasets
export DINOV3_REPO=/path/to/dinov3_repo
export QPI_CKPT=/path/to/7b/teacher_checkpoint.pth
export QPI_CONFIG=/path/to/7b/config.yaml          # student.arch vit_7b, fp8_enabled: false
export QPI_NEW_ENCODER=BioDINO7B
export QPI_OUT_DIR=$PWD/qpi_outputs
PY=python

# 0) 评分环境自检（CPU，几分钟；见第 6 节）
$PY code/check_scoring_reproduces.py

# 1) 提取 7B 特征（GPU；每次一个任务）
for t in CCy LC; do
  CUDA_VISIBLE_DEVICES=0 $PY -u code/extract_qpi_features.py --task $t --workers 2 --batch-size 32 \
     2>&1 | tee qpi_outputs/logs/extract_$t.log
done
# 可选补充：--task TCells、--task Batches

# 2) CCy/LC 主评分（CPU）
$PY -u code/score_qpi_features.py --include-biopanorama 2>&1 | tee qpi_outputs/logs/score.log

# 3) LC 20 次配对抽样稳健性（CPU；需先完成第 2 步，且使用相同的 --include-biopanorama）
$PY -u code/robustness_lc.py --include-biopanorama 2>&1 | tee qpi_outputs/logs/robustness_lc.log

# 4) 画图
$PY code/plot_qpi_label_curves.py
$PY code/plot_lc_robustness.py

# 4b) LC 的 LDA 投影（Fig. 4d；CPU；新编码器 vs MorphoGenie-LC）
$PY code/plot_lc_lda.py

# 5) 可选补充（需 TCells、Batches 特征）
$PY -u code/score_qpi_s20.py --include-biopanorama 2>&1 | tee qpi_outputs/logs/score_s20.log
```

（先 `mkdir -p qpi_outputs/logs`。也可直接 `GPU=0 code/run_qpi_new_encoder.sh`，
`QPI_EXTRA_FLAGS=--include-biopanorama`，`QPI_TASKS="CCy LC TCells Batches"` 时自动跑补充评分。）
不加 `--include-biopanorama` 则只比较新编码器与四个 MorphoGenie 编码器，结果与加不加无关
（每个编码器单独拟合，抽样索引只依赖标签）。

### 固定的协议（不要改）

- 特征：`Dinov3CkptEncoder(n_last_blocks=1, use_avgpool=True, autocast_dtype=bfloat16,
  image_size=224, resize_size=256, channel_policy='auto')`；PIL `.convert('RGB')`（灰度复制成 3 通道）；
  resize 256（短边，bicubic）→ 中心裁剪 224 → ImageNet 归一化；最后一个 block 的 CLS 与 patch token
  均值拼接（7B：4096+4096=8192 维），L2 归一化，存 float16；`torch.manual_seed(1)`。
  这与我们给 BioPanorama 的提取完全相同（L：2048 维）。注意：`load_dinov3_backbone` 对 `vit_7b`
  会把权重转为 bf16（L 为 fp32 权重 + bf16 autocast），这是 7B 加载器的固有行为。
- 划分：`train_test_split(arange(N), test_size=0.3, random_state=1)`。
- 读出：`DecisionTreeClassifier(criterion='gini', max_depth=3, random_state=1)`；
  `StandardScaler → LogisticRegression(C=1, max_iter=10000)`；只用训练集拟合。
- 标签比例：训练池的 1%、2%、5%、10%、20%、50%、100%，按类均衡抽样（每类 `max(2, round(n*f))`），
  `np.random.default_rng(1000 + draw)`；主评分 5 次（100% 为 1 次），LC 稳健性 20 次；测试集固定。
- 指标：macro-F1（另有 accuracy、weighted-F1、各类召回、混淆矩阵）。
- LC bootstrap：5% 线性探针，2000 次按类分层重采测试细胞，每次随机取一个配对抽样，
  `default_rng(20261116)`；`best_of_four` 始终是四个 MorphoGenie 编码器中最好者。

## 5. 计算量估计

CCy 2,722 + LC 5,997 = 8,719 张 224×224 图像的单次前向（补充：T-cells 10,587、Batches 48,782）。
7B 每张约 3.4 TFLOP，主实验总计约 30 PFLOP：单张 H100/A100 约数分钟（加上加载权重的时间）；
bf16 权重约 13–14 GB，batch 32 的显存约 20–25 GB，不够可减小 `--batch-size`（不影响结果）。
我们的 L 在 H100 上 CCy 约 13 秒。评分全部在 CPU：主评分约数分钟到十几分钟，LC 稳健性
（20 次 × 2 种读出 × 7 个比例）约为主评分的 4–5 倍；8192 维的逻辑回归会比 2048 维慢。

## 6. 评分环境自检

```bash
python code/check_scoring_reproduces.py                 # 主评分，默认写临时目录
python code/check_scoring_reproduces.py --robustness --s20 --out-dir /tmp/qpi_check   # 全部
```

它用我们提供的 BioPanorama 与 MorphoGenie 特征重跑评分，逐项与 `reference/` 比较：主评分
`all_scores.csv`、补充 `s20` 和 LC 20 次抽样的汇总均值容差 0.002 macro-F1；LC 逐次抽样
（`draw_scores.csv`）容差 0.005——2048 维逻辑回归在不同会话/BLAS 线程下不是逐位稳定的，我们自己的
参考文件 `draw_scores.csv` 与 `all_scores.csv` 前 5 次抽样之间就差到 0.00112。全部通过打印 `PASS`。

我们 2026-11-24 在本地 CPU（python 3.11、numpy 2.4.3、scipy 1.17.1、scikit-learn 1.8.0）跑过
`--robustness --s20`：**PASS**。`all_scores` 620 项逐位相同（最大差 0）；`s20` 40 项最大差 0.00043；
LC 逐次抽样 1,210 项最大差 0.0030（只出现在 BioPanorama 线性探针，重算的前 5 次与 `all_scores` 逐位相同）；
LC 汇总均值 70 项最大差 0.0003（5% 线性 BioPanorama 0.9113 对参考 0.9116）。输出见
`reference/local_check_20261124/`。

## 7. 输出

`$QPI_OUT_DIR/`：
- `CCy_split.json`、`LC_split.json`（必须与 `data/` 中相同，脚本会检查）
- `all_scores.csv`：`task, encoder, head, label_fraction, repeat, n_train, n_test, accuracy, macro_f1, weighted_f1`；
  `all_scores.json` 另含 `recall_by_class`、`confusion`；`protocol.json`（含所用特征文件的元数据）
- `label_budget_curves.png/pdf`
- `lc_robustness/`：`draw_scores.csv`（`head, label_fraction, draw, model, n_train, n_test, macro_f1`）、
  `summary.csv/json`（`head, label_fraction, model, n_draws, mean, sd, min, max`）、
  `five_percent_stats.json`（新编码器减去各编码器的配对差、bootstrap 区间、`max_abs_replication_delta`）、
  `protocol.json`、`lc_label_budget.png/pdf`
- 可选 `s20/`：`all_results.csv/json`、各划分 JSON、`LIMITATIONS.md`

## 8. 需要发回给我们的文件

1. `data/features/BioDINO7B_to_*.json`（特征元数据：数量、维度、权重/配置路径与 sha256、backbone
   embed_dim/n_blocks、fp8 检查结果、耗时、GPU、torch 版本）。如方便，也请发回 `.npz`（CCy+LC 约 100 MB 量级）。
2. `qpi_outputs/all_scores.csv`、`all_scores.json`、`protocol.json`、两个 split JSON
3. `qpi_outputs/lc_robustness/` 全部文件
3b. `qpi_outputs/lc_lda/lda_metrics.json` 和 `qpi_outputs/lc_lda/lda_coordinates.csv` 两个文本文件（Fig. 4d）。
    **不需要传特征文件（.npz）或权重。** 若 CSV 也不便传出，只传其中 `encoder == BioDINO7B` 且 `split == test`
    的 1,800 行（路径、细胞系、两个坐标）。我们据此重算 silhouette 与 `lda_metrics.json` 核对，并统一重画 Fig. 4d；
    同时核对其中 MorphoGenie-LC 的 silhouette 0.308 / 15-NN 0.847 与我们的一致。
4. （可选）`qpi_outputs/s20/`
5. 所有日志（`qpi_outputs/logs/*.log`）以及 `check_scoring_reproduces.py` 的输出
   （`check_scoring_reproduces.json`）、`verify_qpi_data.py` 的输出
6. 所用 7B 配置 yaml（确认 `student.fp8_enabled: false`）和仓库 commit

## 9. 参考结果（BioPanorama = 我们的 L/lw5 step 79543，100% 训练标签，macro-F1）

| 任务 / 读出 | BioPanorama | Morpho CCy | Morpho LC | Morpho CPA | Morpho EMT |
| --- | ---: | ---: | ---: | ---: | ---: |
| CCy，深度 3 树 | 0.648 | 0.648 | 0.669 | **0.676** | 0.631 |
| CCy，线性探针 | 0.640 | 0.667 | 0.658 | 0.658 | **0.682** |
| LC，深度 3 树 | **0.846** | 0.810 | 0.825 | 0.803 | 0.785 |
| LC，线性探针 | **0.969** | 0.853 | 0.852 | 0.791 | 0.850 |

LC 5% 标签、线性探针、20 次配对抽样：BioPanorama **0.9116 ± 0.0099**，最好的 MorphoGenie
（CCy）**0.8443 ± 0.0064**；BioPanorama − CCy 配对差 0.0672 ± 0.0125（20 次全为正）；
相对每次重采中最好的四者之一，bootstrap 95% 区间 0.0384–0.0888（以同一固定测试集为条件，
不代表独立实验或病人层面的推断）。CCy 上 BioPanorama 不领先（见上表与 `reference/BioPanorama_reference_REPORT.md`）。
补充实验参考值见 `reference/s20/all_results.csv`。

LC 的 LDA 投影（`plot_lc_lda.py`，同一 70/30 划分，标准化与 LDA 只在 4,197 个训练细胞上拟合，
在 1,800 个测试细胞的二维坐标上计算）：BioPanorama silhouette **0.590**、15-NN 准确率 0.965；
MorphoGenie-LC silhouette **0.308**、15-NN 准确率 0.847（`python code/plot_lc_lda.py --new-encoder BioPanorama`
可复现）。LDA 只做可视化与描述，不参与任何模型选择。

## 与我们原始脚本的差异（仅路径与编码器参数化）

原始脚本在 `scripts/qpi_fig4_20261116/`（suxin 上运行）。改动：硬编码的 suxin 路径改为参数/环境变量；
提取脚本删除 MorphoGenie VAE 分支（改用随包特征），新增可命名的 DINOv3 式编码器、fp8 保护、
图像列表身份校验和更多元数据；评分/稳健性/补充脚本里原本写死的参考编码器 `BioPanorama` 改为
`--new-encoder`，编码器列表 = 新编码器 [+ BioPanorama] + 四个 MorphoGenie；生成的划分与随包划分逐项比较。
所有协议常数（划分种子、树/逻辑回归参数、比例、抽样种子、bootstrap 次数与种子）未改。
