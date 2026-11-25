# Fig. 4 7B 复刻：合作方使用说明

你需要做的事只有一件：**把你们的 ViT-7B 放进来**（填 3 个路径），然后按顺序运行三个实验。数据清单、划分、预处理、读出头、超参数、评测代码都已锁定，与我们 BioPano-L 的实验完全相同。**7B 全程冻结，不训练；三个实验里被训练的只是骨干后面的小读出头。**

---

> **GitHub 里只有代码和文档。** 原始图像请按各实验 README 从公开来源自己下载。各实验的 `data/`（锁定的样本清单与划分、下载校验值、输入参考 SHA、MorphoGenie 基线特征）和 `reference/`（官方 EmbryoNet 预测、我们的参考分数）不在 git 里，由我们单独提供（完整交接包 `BioDINO_7B_Fig4_20261124/`，附 `SHA256SUMS`）；拿到后把它们放到本目录对应的 `tryptag/`、`qpi/`、`embryonet/` 下，代码按相对路径读取。样本清单与划分也可以用代码从下载的数据重新生成，再用参考 SHA 核对与我们一致。

## 1. 包里有什么

```
BioDINO_7B_Fig4_20261124/
├─ COLLABORATOR_GUIDE.md     ← 本文件（先读这个）
├─ README.md                 三个实验总览、规则、披露
├─ SHA256SUMS                全部文件校验
├─ common/
│   └─ check_backbone.py     第 0 步：检查 7B 能按三个实验的方式加载
├─ tryptag/                  锥虫蛋白定位（未见物种）
│   ├─ README.md             详细步骤
│   ├─ code/                 extract_v2.py（提特征）、mil_v2.py（打包/读出头）、orchestrate.py（选择+评测一条龙）、
│   │                        records_v2.py、overall_metrics.py、check_inputs.py、verify_downloads.py …
│   ├─ data/                 manifest_v2.jsonl、gene_splits.csv、labels_v2.jsonl、本体、下载清单、输入参考 SHA
│   └─ reference/            我们 BioPano-L 的结果（Fig.4c CSV、3 个 seed 的评测记录）
├─ qpi/                      无标记定量相位成像（未见模态）
│   ├─ README.md
│   ├─ code/                 run_qpi_new_encoder.sh（一键）、extract_qpi_features.py、score_qpi_features.py、
│   │                        robustness_lc.py、check_scoring_reproduces.py、verify_qpi_data.py …
│   ├─ data/                 CCy/LC 划分清单、图像 SHA、MorphoGenie 4 个基线及 BioPano 的特征（features/）
│   └─ reference/            我们的分数
└─ embryonet/                胚胎发育表型（时序）
    ├─ README.md
    ├─ code/                 paths.py、prepare_v2.py、check_inputs.py、train_v2.py、schedule_v2.py（一键）、score_v2.py …
    ├─ data/                 manifest/划分（.json.gz）、数据包清单
    └─ reference/            官方 EmbryoNet 与我们 ViT-L 的预测及结果、裁剪图参考 SHA
```

## 2. 第 0 步：准备你们的 7B

**要求：**
- **权重**：`teacher_checkpoint.pth`（或 DCP 目录），即你们要评测的 EMA/teacher 权重。
- **配置 yaml**：该权重对应的配置，必须满足：
  - `student.arch: vit_7b`（40 个 block、4096 维、patch 16）
  - **`student.fp8_enabled: false`**。这一条最重要：开着 fp8 提出来的特征是错的。我们之前一次官方 7B 评测就因此全部作废，所有入口脚本都会检查它，开着就拒绝运行。
  - EmbryoNet 从 `crops.rgb_mean / crops.rgb_std` 读归一化，请确认配置里有。
- **dinov3 代码仓库**：需能 `from dinov3.eval.bio_segmentation.model_utils import load_dinov3_backbone`。

**只在这里填一次路径：**

```bash
export PKG=/path/to/BioDINO_7B_Fig4_20261124        # 本包
export DINOV3_REPO=/path/to/dinov3                  # 你们的 dinov3 仓库根目录
export MODEL_7B_CKPT=/path/to/teacher_checkpoint.pth
export MODEL_7B_CONFIG=/path/to/config.yaml         # fp8_enabled: false

# 三个实验各自用的变量名（直接复制，不用改）
export QPI_CKPT=$MODEL_7B_CKPT        QPI_CONFIG=$MODEL_7B_CONFIG        QPI_NEW_ENCODER=BioDINO7B
export BIODINO7B_CKPT=$MODEL_7B_CKPT  BIODINO7B_CONFIG=$MODEL_7B_CONFIG   # EmbryoNet
# TrypTag 用命令行参数 --repo $DINOV3_REPO --ckpt $MODEL_7B_CKPT --config $MODEL_7B_CONFIG
```

**自检（几分钟，1 张卡）：**

```bash
python $PKG/common/check_backbone.py --repo $DINOV3_REPO --ckpt $MODEL_7B_CKPT --config $MODEL_7B_CONFIG
# 期望：fp8_enabled False；depth=40 embed_dim=4096 patch_size=16；EmbryoNet layers [19, 29, 39]；最后一行 PASS
```

不是 PASS 请先联系我们，不要继续。

## 3. 数据放在哪

三个实验都用公开数据。每个子目录的 README 给出下载地址和校验值；如果我们给你开通了服务器访问，也可以直接用我们已经下好的副本：

| 实验 | 公开来源（体积） | 我们服务器上的副本（需开通访问） |
|---|---|---|
| TrypTag | Zenodo，210 个 processed 压缩包 + 2 个注释文件（约 3.0 TB），清单 `tryptag/data/tryptag_archives.csv` | lyx-xr `/data/xuzijing/fig4_ood_20261113/TrypTag/archives/` 与 `.../metadata/` |
| QPI | figshare MorphoGenie `ProcessedDatasets`（约 8.8 GB） | 主楼 `/mnt/huawei_deepcad/xuzijing/data/fig4_ood_20261113/MorphoGenie/QPI/ProcessedDatasets/` |
| EmbryoNet | KonDATA BagIt 包 32/33/34/35（青鳉、刺鱼训练/测试）+ 15（索引） | suxin `/home/suxin/usb_device/biodino_fig4_datasets/EmbryoNet/` |

无论数据从哪里来，**都要先跑各实验的校验**（下面每步的第一条命令）。

## 4. 运行顺序（建议 QPI → EmbryoNet → TrypTag，从轻到重）

### 4.1 QPI（最轻：约 9 千张图，1 张卡）

```bash
export QPI_DATA_ROOT=/path/to/ProcessedDatasets  QPI_OUT_DIR=$PWD/qpi_outputs
python $PKG/qpi/code/verify_qpi_data.py --qpi-root $QPI_DATA_ROOT --tasks CCy LC --hash   # 数据与划分一致
python $PKG/qpi/code/check_scoring_reproduces.py                                         # 评分环境复现我们的数字（CPU）
GPU=0 QPI_EXTRA_FLAGS="--include-biopanorama" bash $PKG/qpi/code/run_qpi_new_encoder.sh  # 提 7B 特征 → 评分 → LC 稳健性 → 画图
```
产出在 `$QPI_OUT_DIR`：`all_scores.csv`、`lc_robustness/`、图。详见 `qpi/README.md`。

### 4.2 EmbryoNet（中等偏重：骨干每个 epoch 在线前向）

```bash
export EMBRYONET_DATA_ROOT=/path/to/kondata_tars  EMBRYONET_CROPS=/path/to/crops  EMBRYONET_WORK=/path/to/work
cd $PKG/embryonet/code
python archives.py --verify 34 35 32 33                       # 数据包 MD5
for sp in medaka stickleback; do for s in train test combine; do python prepare_v2.py $sp $s; done; done
python check_inputs.py                                         # manifest 逐行 + 54 张裁剪图像素 SHA，必须通过
python schedule_v2.py --gpus 0 1 2 3 --per-gpu 1               # 验证集选 epoch → 3 个 seed（17/23/42）
python score_v2.py                                             # 与官方/我们 ViT-L 同表打分
```
显存不够可加 `--batch 16`（有效 batch 仍为 64），请注明。详见 `embryonet/README.md`。

### 4.3 TrypTag（最重：约 280 万个细胞 × 3 路前向，8 张卡）

```bash
export ROOT=/path/to/tryptag_work  DATA=/path/to/tryptag_data     # DATA 下有 archives/ 和 metadata/
python $PKG/tryptag/code/verify_downloads.py --root $DATA
mkdir -p $ROOT && cp -r $PKG/tryptag/code $ROOT/code
cp $PKG/tryptag/data/{manifest_v2.jsonl,labels_v2.jsonl,ontology_nodes.json} $ROOT/ && cp -r $PKG/tryptag/data/budget_subsets $ROOT/
cd $ROOT
python code/check_inputs.py --manifest manifest_v2.jsonl --archives-dir $DATA/archives    # 必须 INPUT PIPELINE MATCHES
for g in 0 1 2 3 4 5 6 7; do                                                               # 提冻结特征
  python code/extract_v2.py --manifest manifest_v2.jsonl --out features --gpu $g --shard $g --nshards 8 \
     --repo $DINOV3_REPO --ckpt $MODEL_7B_CKPT --config $MODEL_7B_CONFIG --archives-dir $DATA/archives --batch 64 &
done; wait
python code/mil_v2.py pack --labels labels_v2.jsonl --features features --out pack256       # 打包（内存峰值约 100 GB）
python code/orchestrate.py --root $ROOT --pack pack256 --tag s256_7b --feat-on-gpu --max-cells 256   # Dev 选配置 → seed → 标注预算 → Test 评一次
CFG=$(python -c "import json;print(json.load(open('runs_s256_7b/SELECTION.json'))['choice'].replace(':','_'))")
python code/overall_metrics.py --root $ROOT --runs runs_s256_7b/${CFG}_s0 runs_s256_7b/${CFG}_s1 runs_s256_7b/${CFG}_s2 --out fig4c_overall_metrics_7b.csv
```
`--feat-on-gpu` 每个进程约需 90 GB 显存（B200/H200 可以；80 GB 卡去掉该参数，会慢很多）。详见 `tryptag/README.md`。

## 5. 不要做的事

- 不要开 fp8；不要改任何超参数、划分、细胞数、阈值。
- 不要看了 Test/测试集结果再调任何东西；模型/epoch 只在验证集（TrypTag 的 Dev）上选，阈值只在 Cal 上定。
- 不要跑 LoRA/微调/FINO 之类的变体并混进主结果；本次只复刻冻结骨干的主结果。
- EmbryoNet 的取层（19/29/39）、TrypTag/QPI 的取层（最后一层 CLS + patch 均值）已固定，不要改。

## 6. 发回给我们（不需要图像和特征）

| 实验 | 文件 |
|---|---|
| 通用 | `check_backbone.py` 的输出；权重 SHA256；配置 yaml；各实验校验命令的输出；日志 |
| QPI | `$QPI_OUT_DIR` 下的 `all_scores.csv/json`、`lc_robustness/`、特征的 `.json` 元数据（不要 `.npz`） |
| EmbryoNet | `$EMBRYONET_WORK/results/biodino7b_*` 下各 `result.json`、`predictions.npz`，以及 `results/report/` |
| TrypTag | `runs_s256_7b/`（SELECTION.json、SUMMARY.json、各子目录的 run.json / records_*.json / pred.npz）、`fig4c_overall_metrics_7b.csv`、`pack256/pack.json` |

## 7. 我们的参考结果（BioPano-L，同一套代码）

| 实验 | 指标 | BioPano-L |
|---|---|---|
| TrypTag | 整体覆盖率 / 精确率 / 召回率 | 98.8% / 90.9% / 74.3%；节点 macro-AP 0.673 |
| QPI | LC 宏 F1（线性）；LC 只用 5% 标签；CCy 宏 F1（线性） | 0.969；0.912 ± 0.010；0.640 |
| EmbryoNet | 青鳉 8view/track 准确率 / 宏 F；刺鱼 | 0.878 ± 0.036 / 0.799；0.906 / 0.854 |

所有耗时、显存数字都是按我们的 ViT-L 推算的，**没有在 7B 上实测**；遇到显存或速度问题请先告诉我们，不要自行改协议参数。
