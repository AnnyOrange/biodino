# BioPano-7B ld094 E4880：逐样本测试预测导出（用于 bootstrap 误差棒）

## 目的

全局分类和回归都只拟合一次冻结特征上的线性探针，没有 seed 方差。论文中的误差棒用测试集分组 bootstrap（2,000 次重抽）。为了让 BioPano 与 FM11 使用同一组重抽样本，并能做配对比较，请只回传逐样本的**预测值**，bootstrap 由我们统一计算。

回传文件约 2 MB，只含预测数值和 SHA256 指纹。**不含图像、特征或模型权重**，样本 ID、真值和分组也不回传，因为我们持有相同的清单，用指纹核对即可。

## 需要什么

对已登记的 checkpoint（ld094 E4880，update 26383 的 EMA teacher，SHA256 `faf076b685a165f22c7d76a74bdc183e2c881963338f96e3d9fa7e525d6d56ce`），导出两部分：

1. **已登记的全局任务**：读取评测已写出的 `outputs/02_eval_runs/unified_paper/results/biodino_7b/global/<数据集>/test_predictions.npz`，涵盖全部分类数据集和回归数据集（Ridge α=1）。只保留预测列。多标签数据集（chestmnist）另保留逐标签分数（float32），供 AUC/AP 使用。
2. **回归 α 网格**：BBBC005（修正标签）、BBBC013、CoNIC 计数、LIVECell 计数，用 12 月 4 日 α 验证时已有的 `train_features.npz` / `test_features.npz`，在固定测试集上导出全部 11 个 α（1e-4 … 1e6）的 Ridge 预测和余弦 kNN（k=20、T=0.07）的预测。拟合代码与 [α 网格脚本](../../../scripts/sweep_shared_regression_alpha_20261204.py) 相同，划分与 12 月 7 日交付的 `heldout_locked_alpha.csv` 相同。BBBC013 仍是每个外层行由同化合物另外 3 行训练，并记录每个样本的外层行。

本步骤只用 CPU，不重新运行编码器。

## 运行

从本分支的仓库根目录运行。`--results-root` 指向保存 `biodino_7b/global/...` 的目录；若特征缓存与结果目录不在同一处，用 `--feature-root` 另行指定。

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python scripts/export_biopano_predictions_20261209.py \
  --results-root outputs/02_eval_runs/unified_paper/results \
  --model biodino_7b \
  --checkpoint-sha256 faf076b685a165f22c7d76a74bdc183e2c881963338f96e3d9fa7e525d6d56ce \
  --corrected-bbbc005-manifest collaborator_handoff/FM_evaluation/regression_alpha/bbbc005_corrected_manifest.json \
  --output-dir biopano_ld094_e4880_predictions
```

如 checkpoint 文件在手边，可改用 `--checkpoint /path/to/teacher_checkpoint.pth`，由脚本计算 SHA256。

若四个回归数据集的特征缓存已被清理，脚本会在 `receipt.json` 的 `missing` 中列出，其余部分照常导出。此时请按 [α 验证说明](../regression_alpha/README.md) 中的命令先重新生成这四个数据集的特征，再运行本脚本。

## 回传

请回传 `biopano_ld094_e4880_predictions/` 下的两个文件：

| 文件 | 内容 |
|---|---|
| `predictions.npz` | `cls__<数据集>__prediction`、`cls__chestmnist__score`、`reg__<数据集>__prediction`（已登记任务）；`grid__<数据集>__ridge`（测试样本数 × 11 个 α）、`grid__<数据集>__knn`、`grid__<数据集>__y`、`grid__bbbc013__outer_held_row` |
| `receipt.json` | checkpoint 与脚本 SHA256、库版本；每个数据集的样本顺序、真值和分组的 SHA256；评测原先记录的指标，以及由导出预测重算的同名指标（`recomputed_matches_reported` 应全部为 true）；网格部分每个 α 的测试 R² 和 MAE |

运行结束时脚本会打印文件大小、`mismatch` 和 `missing`。两者都应为空列表；若非空，请连同终端输出一起发来。

## 本地验证

我们已用 GigaPath 的已有结果和特征运行本脚本：30 个已登记数据集由导出预测重算的指标与原记录逐位一致，网格部分在 α=1、α=1000 和 kNN 上与 12 月 7 日跨模型表中的 GigaPath 测试成绩一致。单个模型的导出文件约 1.7 MB。
