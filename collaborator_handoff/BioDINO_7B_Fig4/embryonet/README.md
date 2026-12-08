# EmbryoNet（Fig. 4f/g）主实验复现包：frozen_attn_reg，v2 论文口径，换成你们的 ViT-7B

2026-11-24 整理。目的：用你们自己的冻结 ViT-7B（DINOv3 结构，4096 维、40 个 block、patch 16，
用 `dinov3.eval.bio_segmentation.model_utils.load_dinov3_backbone(ckpt, config_yaml)` 加载）
重跑我们 Fig. 4 EmbryoNet 的主实验 `frozen_attn_reg`。**协议、标签、划分、超参数与我们完全相同，只有路径和主干网络变成参数。**

## 0. 目录

| 路径 | 内容 |
|---|---|
| `code/paths.py` | 所有主机路径（环境变量或命令行参数），其余脚本都从这里取 |
| `code/archives.py` | 读取 KonDATA BagIt TAR 里的官方 ZIP（加了 `--verify` 校验 MD5） |
| `code/prepare_v2.py` | 读标注、裁剪 256×256、生成 `<species>_{train,test}.json` 和 `<species>_manifest.json`（含内部验证划分） |
| `code/check_inputs.py` | 训练前的输入检查：逐行比对 manifest、核对 54 张裁剪图的像素 SHA256 |
| `code/train_v2.py` | 训练/测试（新增主干键 `biodino7b` 与模式 `biodino7b_frozen_attn_reg`） |
| `code/schedule_v2.py` | 调度：每个物种 1 个验证运行 + 3 个最终 seed |
| `code/score_v2.py` | 打分（EmbryoLogic 轨迹校正；single/8view × raw/track；青鳉前期 ≤250 / 后期） |
| `code/biopano_frozen_decoder.py` | 分类头代码的独立副本，仅供阅读（train_v2 不导入它） |
| `data/<species>_{manifest,train,test}.json.gz` | 我们的 manifest（每行含 sample_id、标签、split、帧号、时间、框、轨迹 ID…；`crop_path` 是我们机器上的路径） |
| `data/embryonet_archives.csv`、`data/medaka_only_manifest.json` | 需要下载的 KonDATA 包：DOI、文件名、字节数、MD5、下载地址 |
| `reference/results/<species>/official/` | 官方 EmbryoNet ONNX 的预测（`predictions_native.npz`、`predictions_selected.npz`）与 `result.json`、`validation_full.json` |
| `reference/results/<species>/frozen_attn_reg/` | 我们 ViT-L（20TB lw5 ck79543）的 frozen_attn_reg：验证运行与 seed 17/23/42 的 `predictions.npz`、`result.json`、`progress.json` |
| `reference/SUMMARY_V2_reference_runs.md`、`reference/scores_long_reference_runs.csv` | 用本包 `code/score_v2.py` 对上面的参考预测重新打分的结果（与我们报告中的数字逐行一致，见第 6 节） |
| `reference/crop_reference_sha256.json` | 54 张裁剪图（每个物种×split 取 sample_id 最小的 9 个）的文件与像素 SHA256 |
| `reference/suxin_sha256_prepared_json.txt` | 我们机器上原始（未压缩）manifest JSON 的 SHA256 |
| `reference/original_code/` | 我们实际运行的原始脚本（未改动，含硬编码路径），可与 `code/` 对比差异 |
| `reference/PROTOCOL_v2_paper_README_ours.md` | 我们内部的协议说明（权威版本，含与官方 GUI 的对应关系） |
| `SHA256SUMS` | 本目录全部文件的 SHA256 |

## 1. 环境

我们的环境：Python 3.11.15、torch 2.10.0+cu128、torchvision 0.25.0、numpy 2.4.3、scikit-learn 1.8.0、
opencv-python 4.13.0、Pillow 12.1.1、scipy 1.17.1、PyYAML、omegaconf。另需你们的 dinov3 代码（提供
`dinov3.eval.bio_segmentation.model_utils.load_dinov3_backbone`）。`GroupShuffleSplit` 的结果和裁剪像素可能依赖
scikit-learn / OpenCV 版本，所以训练前必须做第 4 节的检查。

所有路径都可以用环境变量或命令行参数给出（命令行优先）：

```bash
export EMBRYONET_DATA_ROOT=/path/to/kondata_tars        # --data-root   放 BagIt TAR 的目录
export EMBRYONET_CROPS=/path/to/embryonet_crops         # --crops       裁剪图输出（约 35 万张 PNG）
export EMBRYONET_WORK=/path/to/embryonet_v2_work        # --work        manifest 与 results/
export DINOV3_REPO=/path/to/dinov3                      # --dinov3-repo 你们的 dinov3 仓库根目录
export BIODINO7B_CKPT=/path/to/your_7b_checkpoint.pth   # --backbone-ckpt  (.pth 或 DCP 目录)
export BIODINO7B_CONFIG=/path/to/your_7b_config.yaml    # --backbone-config 该权重的训练配置
cd code
```

## 2. 下载数据（KonDATA，Capek et al., Nat Methods 2023）

需要 4 个 BagIt TAR（详见 `data/embryonet_archives.csv`），原样放进 `$EMBRYONET_DATA_ROOT`，文件名必须是 CSV 中
`filename_expected_by_archives_py` 一列：

| DOI | 内容 | 文件名 | 字节数 | KonDATA MD5 |
|---|---|---|---|---|
| 10.48606/35 | 青鳉官方训练包 | `35_EmbryoNet_Training-data_Medaka.bagit.tar` | 21,929,211,904 | f43db8663c170b32d2f962a95e3898b8 |
| 10.48606/34 | 青鳉官方测试包 | `34_EmbryoNet_Test-data_Medaka.bagit.tar` | 4,790,552,576 | 2047d013a63c30f4110fb6889e59c8e6 |
| 10.48606/32 | 刺鱼官方训练包 | `32_EmbryoNet_Training-data_Stickleback.bagit.tar` | 126,683,145,216 | 9feac5e399220d3f1924ca2162c5aaf5 |
| 10.48606/33 | 刺鱼官方测试包 | `33_EmbryoNet_Test-data_Stickleback.bagit.tar` | 15,919,222,784 | bd6be57442a3b1f732dd3d688dccb379 |
| 10.48606/15 | 数据集索引（可选，代码不读） | `15_EmbryoNet_Datasets_index.bagit.tar` | 25,088 | fff0c700c8d24248b739e0620393f34f |
| 10.48606/31 | 官方 ONNX 模型（可选，官方基线预测已随包提供） | `31_EmbryoNet_Models.bagit.tar` | 415,286,784 | d2ea7289bea623871921ac7b416f7c51 |

只做青鳉时只需 34、35（约 27 GB）；刺鱼的训练包有 127 GB。下载地址在 CSV 的 `download_url` 列（KonDATA radar-backend）。
`archives.py` 也支持按 512 MiB 分块下载后的 `<文件名>.chunk0000…` 形式。校验 MD5：

```bash
python archives.py --verify 34 35 32 33
```

## 3. 数据准备（与我们完全相同）

```bash
python prepare_v2.py medaka train
python prepare_v2.py medaka test
python prepare_v2.py medaka combine
python prepare_v2.py stickleback train
python prepare_v2.py stickleback test
python prepare_v2.py stickleback combine
```

（`schedule_v2.py` 发现 train/test JSON 都在而 manifest 不在时也会自动执行 combine。）

规则（全部在 `prepare_v2.py` 内，不要改）：

- 官方训练/测试包原样使用：青鳉 35/34，刺鱼 32/33。
- 青鳉标签：`matvey_relabel_json`。第 1–250 帧原标为 UNKNOWN，按论文“转变点在第 1 帧”的约定改成该孔的处理类别（`Normal/`→NORMAL，`Nodal/`→NODAL）；BOOM 保持原标注。类别 NORMAL/NODAL/BOOM。
- 刺鱼测试：只用 `relabeled_json`。刺鱼训练：优先 `relabeled_json`；`D_json`、`Classified_result_1_json_corrected` 中只保留 BOOM，UNKNOWN 等其余类别屏蔽。类别 NORMAL/NODAL/BOOM/UNKNOWN。
- `confidence == False` 的框剔除并计数。时间 = 帧号 / 图像文件夹内文件数（官方 C++ `findAge()`；青鳉为 450）。
- 按标注框裁剪，`cv2.resize` 到 256×256（INTER_LINEAR），PNG 保存。
- 内部验证：官方训练包内按采集位置（日期文件夹 + 孔）`GroupShuffleSplit(n_splits=128, test_size=.18, random_state=17)`，取第一个使两边类别都齐全的划分；结果写在每行的 `split` 字段。

预期行数：

| 物种 | train | validation | test |
|---|---|---|---|
| 青鳉 | 181,729 帧 / 470 胚胎 | 39,104 / 141 | 42,678 / 102 |
| 刺鱼 | 64,392 / 147 | 12,853 / 20 | 9,783 / 9 |

## 4. 输入检查（训练前必须通过）

```bash
python check_inputs.py            # = manifests + crops
```

- `manifests`：把你们的 `$EMBRYONET_WORK/<species>_manifest.json` 与 `data/<species>_manifest.json.gz` 逐行比较（除 `crop_path` 外所有字段，包括顺序、标签、split、时间、框），并检查裁剪文件都存在。
- `crops`：对 54 个 sample_id 比较解码后的像素 SHA256（`cv2.imread` 的 BGR uint8）；PNG 文件本身的 SHA256 也会报告，但换 libpng/zlib 后可能不同，以像素为准。
- 只有输出 `ALL INPUT CHECKS PASSED` 才开始训练。若 manifest 只是因 scikit-learn 版本导致划分不同、而像素一致，可以用我们的 manifest（路径改到你们的裁剪目录），并在回传时说明：

```bash
python check_inputs.py remap      # 旧文件改名为 *.own_prepare
python check_inputs.py manifests
```

像素不一致时请不要继续，把 `check_inputs.py` 的完整输出发给我们。

## 5. 训练与测试：主实验 `biodino7b_frozen_attn_reg`

`biodino7b_frozen_attn_reg` = 我们的 `frozen_attn_reg`，只把主干换成 `biodino7b`：

- 输入：256×256 整框（不做中心裁剪，16×16 个 patch），用**你们权重配置里的** `crops.rgb_mean / crops.rgb_std` 归一化；
- 主干完全冻结、eval 模式、no_grad，**每个 epoch 都实时前向**（不缓存特征，因为训练时有随机翻转/90° 旋转）；
- 分类头 `TimeTokenHead`：取第 `layers_for(40) = (19, 29, 39)` 层（0 起计：1/2、3/4、最后一个 block）的 patch token + 最后一层 CLS；时间 Fourier 编码 → FiLM 调制 token 与 CLS、并调制 4 个注意力池化 query → MLP。**层号规则 `(d//2-1, 3d//4-1, d-1)` 是事先固定的**（L 为 11/17/23，H+ 为 15/23/31），不针对 7B 调；代码加载后会检查 depth=40、embed_dim=4096、patch 16，不符就报错；
- 分类头参数：4096 维时 8,305,155（青鳉 3 类）/ 8,305,412（刺鱼 4 类）；ViT-L 为 3,561,987；
- AdamW，头部学习率 1e-4、权重衰减 0.1、dropout 0.3；有效 batch 64（微批 32 × 累积 2）；100 epoch cosine 调度（前 5% 线性 warmup）；梯度裁剪 1.0；bf16 autocast；
- 验证运行：只用 train，seed 17，每 epoch 在 validation 上算宏平均 F1（相同时比交叉熵），patience 8；
- 最终训练：train+validation，seed 17/23/42，调度长度仍是 100 epoch，训练到验证选出的 epoch 为止；
- 测试：每张图 8 个视角（与官方 C++ 相同顺序），保存单视角概率与 8 视角平均概率（`predictions.npz`）。
- **fp8 保护**：若权重配置（或与默认配置合并后）`student.fp8_enabled: true`，`train_v2.py` 拒绝运行。评测加载器会遵守这个开关，fp8 提取的特征无效（我们自己就因此作废过一次官方 7B 的结果）。

### 一键调度（推荐）

```bash
python schedule_v2.py --gpus 0 1 2 3 --per-gpu 1
```

先跑两个物种的验证运行，写出 `best_epoch` 后再启动 3 个最终 seed（3 个 seed 可以并行在不同 GPU 上）。
`$EMBRYONET_WORK/STOP` 文件存在时不再启动新任务；`results/status.json` 记录状态；每个任务的日志在 `results/<species>/<mode>/<run>/run.log`。

### 等价的手动命令

```bash
W=$EMBRYONET_WORK; M=biodino7b_frozen_attn_reg
for SP in medaka stickleback; do
  # 1) 验证运行（选 epoch）
  python train_v2.py $W/${SP}_manifest.json $W/results/$SP/$M/validation $M 17 --patience 8
  BEST=$(python -c "import json;print(json.load(open('$W/results/$SP/$M/validation/result.json'))['best_epoch'])")
  # 2) 3 个最终 seed（train+val，100 epoch 调度，训练到 BEST）
  for SEED in 17 23 42; do
    python train_v2.py $W/${SP}_manifest.json $W/results/$SP/$M/seed_$SEED $M $SEED \
        --patience 8 --final --schedule-epochs 100 --epochs $BEST
  done
done
```

显存不够时可以加 `--batch 16`（累积 4，有效 batch 仍为 64），请在回传时注明；其余参数不要改。

### 打分

```bash
python score_v2.py            # 读 $EMBRYONET_WORK/results 与本包 reference/results，输出到 $EMBRYONET_WORK/results/report/
```

`SUMMARY_V2.md` 会同时列出官方（native / selected）、我们的 ViT-L `frozen_attn_reg` 和你们的 `biodino7b_frozen_attn_reg`，
均为同一测试行、同一套 EmbryoLogic 轨迹校正。`score_v2.py` 会断言每个预测文件的 `sample_id` 顺序与 manifest 测试行一致。
主结果口径：**8view/track**（官方 GUI 默认）；同时报告 8view/raw、single，以及青鳉前期（第 1–250 帧）/ 后期。
`±` 为 3 个 seed 的总体标准差（`np.std`，ddof=0）。

## 6. 参考数字（我们的结果；已用本包代码复核）

用 `code/score_v2.py` 对 `reference/results` 重新打分（`python score_v2.py --manifest-dir ../data --out /tmp/check`），
官方与 frozen_attn_reg 的 80 行逐 seed 结果、以及 `SUMMARY_V2.md` 相应行与我们报告**完全一致**。准确率 / 宏平均 F：

| 物种 | 模型 | 8view/track | 8view/raw |
|---|---|---|---|
| 青鳉 | ViT-L frozen_attn_reg（3 seed） | **0.878±0.036 / 0.799** | 0.827±0.017 / 0.792 |
| 青鳉 | 官方，验证集选的时间分母（×20） | 0.781 / 0.730 | 0.698 / 0.696 |
| 青鳉 | 官方，发布的原始尺度 | 0.532 / 0.470 | 0.606 / 0.594 |
| 刺鱼 | ViT-L frozen_attn_reg（3 seed） | 0.906±0.034 / 0.854 | 0.911±0.043 / 0.859 |
| 刺鱼 | 官方（native = selected） | **0.973 / 0.970** | 0.944 / 0.916 |

青鳉 8view/track 前期 / 后期：frozen_attn_reg 0.869 / 0.889，官方 ×20 0.775 / 0.789。
刺鱼上官方更好（差距主要在 NODAL 召回 1.000 对 0.667），论文中如实说明。
我们 ViT-L 的验证运行：青鳉选中 epoch 3（共 11 个 epoch 后早停；epoch 3 仍在 warmup 内），刺鱼选中 epoch 7（共 15 个 epoch）。
7B 会按同一规则自行选 epoch，不要沿用我们的 epoch。

官方基线说明：官方模型时间分母未公开；“验证集选的分母”只在内部验证集上从 450×{1, 4/3, 2, 3, 5, 10, 20} 中选（青鳉选中 ×20，刺鱼选中 ×1），测试集未参与。官方的检测与跟踪被换成了标注框和标注 ID，与我们的模型完全相同。详见 `reference/PROTOCOL_v2_paper_README_ours.md`。

## 7. 需要披露的事后改动

注意力池化分类头（`frozen_attn` / `frozen_attn_reg`）是在**看过刺鱼测试结果之后**重新设计的（当时 CLS+均值 MLP 头的刺鱼 Nodal 召回 0.56，LoRA/全量微调也只有约 0.59，判断瓶颈在分类头）。`_reg` 版本的超参数（lr 1e-4、dropout 0.3、wd 0.1）只在内部验证集上选。7B 直接使用同一个头和同一组超参数、事先固定的层号规则，没有任何针对 7B 的调参；但头部设计本身的事后性质对 7B 同样适用，论文中需要一并说明。

## 8. 计算量与显存（估算，未在 7B 上实测）

- 主干每个 epoch 都要实时前向：青鳉验证运行每 epoch 训练 181,729 帧 + 验证 39,104 帧 ≈ 22.1 万次前向；最终运行每 epoch 220,833 帧，测试 42,678 帧 × 8 视角 = 341,424 次。刺鱼每 epoch 77,245 次，测试 9,783 × 8 = 78,264 次。
- 若 7B 选中的 epoch 与 ViT-L 相近（青鳉验证 11 epoch、选 3；刺鱼验证 15 epoch、选 7），总共约 850 万次 7B 前向（青鳉验证 243 万 + 最终 3×100 万；刺鱼验证 116 万 + 最终 3×62 万）。选中的 epoch 越大，最终运行越长。
- 7B 在 256×256（261 个 token）上每张图约 3.5 TFLOP。按 H100 上约 100 张/秒估算：青鳉验证每 epoch 约 40 分钟、整个验证运行约 7 小时，每个最终 seed 约 3 小时；全部主实验约 25 H100 GPU 小时（A100 约 3 倍）。我们的 ViT-L 在 H100 上（每卡叠 8 个任务）每个 epoch 约 24 分钟。这些是数量级估计，请先看 `run.log` 里的 `elapsed` 再安排。
- 显存：我们仓库的 `load_dinov3_backbone` 会把冻结的 `vit_7b` 转成 bf16（权重约 13.4 GB）；若你们的加载器保留 fp32，权重约 27 GB。no_grad 前向的激活不大（微批 32），分类头和 AdamW 状态约 0.1 GB。估计 40 GB 卡可以跑默认微批 32，24 GB 卡需 `--batch 16`。模型先在 CPU 上构建再 `.cuda()`，单个任务加载时主机内存峰值可能达到权重的 2 倍（约 30–55 GB），在同一台机器并行多个任务时要注意。
- DataLoader 为 2 个 worker 读 PNG；7B 下这不是瓶颈。

## 9. 回传给我们

1. `check_inputs.py` 的完整输出；你们 `<species>_manifest.json` 的 SHA256（若用了 `remap`，请说明）。
2. `$EMBRYONET_WORK/results/<species>/biodino7b_frozen_attn_reg/` 下 `validation/` 与 `seed_17/ seed_23/ seed_42/` 的 `result.json`、`progress.json`、`parameter_update.json`、`run.log`、`predictions.npz`（`trainable.pth` 每个约 33 MB，可选）。
3. `$EMBRYONET_WORK/results/report/` 下的 `SUMMARY_V2.md`、`scores_long.csv`、`scores.json`。
4. 7B 权重的标识（文件名 / SHA256）、配置 YAML（确认 `fp8_enabled: false`）、GPU 型号、软件版本、是否改过 `--batch`。

`result.json` 的 `backbone` 字段会记录主干路径、配置 SHA256、depth/embed_dim/层号与主干 dtype；`parameter_update.json` 应为 `{"head": true, "backbone": false}`（代码会在第一次更新后自动检查主干未被更新）。

## 10. 与我们原始脚本的差异（仅路径与主干）

- 所有 `/home/suxin/...`、`/data_2/suxin/...` 路径改为 `paths.py` 的参数；`BACKBONES` 字典改为按需解析的环境变量。
- `train_v2.py`：新增主干键 `biodino7b` 与模式 `biodino7b_frozen_attn_reg`（超参数与 `frozen_attn_reg` 逐项相同）、7B 结构检查、fp8 保护、`result.json` 多记录主干信息；v1 模式才用到的两个 dinov3 导入改为可选。
- `schedule_v2.py`：默认只跑主实验模式；不运行官方 ONNX（预测已随包提供）；最终 seed 等验证运行选出 epoch 后再启动（我们当时是提前跑、按选出的 epoch 取保存的头，结果相同，`--run-ahead` 可恢复）；GPU 打包参数可调；不再使用 `python -s` 和清空 PYTHONPATH。
- `score_v2.py`：打分代码与常量不变；结果可从多个目录读取（默认你们的 `results/` 再加本包 `reference/results`），manifest 可读 `.json.gz`。
- `prepare_v2.py`、`archives.py`：只改路径（`archives.py` 另加 `--verify`）。
- 用 `diff reference/original_code/<file> code/<file>` 可以看全部改动。

## 补充：标签预算（label efficiency）

**2026-12-08 起请用 `LABEL_BUDGET_611.md`**：按全部 611 个官方训练胚胎抽 25/50/75%、子集内选 epoch 后重训、100% 即主实验（脚本 `code/paper_budget_611.py`、`code/stats_611.py`；BioPano-L 参考结果 `reference_label_budget/biopano_l_611/`）。以下旧版仅作记录：主实验之外，按训练胚胎比例（5/10/25/50/75/100%）的学习曲线见 **`LABEL_BUDGET.md`**（脚本 `code/run_lowdata.py`、`code/score_lowdata.py`、`code/stats_lowdata.py`；新增模式 `biodino7b_frozen_meanfilm`；我们 BioPano-L 的参考结果在 `reference_label_budget/biopano_l/`）。
