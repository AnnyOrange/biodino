# BioPano-7B ld094 E4880：回传逐样本结果（误差棒、p 值）与分类 few-shot / kNN

checkpoint：ld094 E4880，update 26383 的 EMA teacher，SHA256 `faf076b685a165f22c7d76a74bdc183e2c881963338f96e3d9fa7e525d6d56ce`，登记名 `biodino_7b`。

## 这次要什么，与 12 月 7 日的交付有何不同

12 月 7 日的交付给了回归在锁定 α、α=1 和 kNN 下的**汇总**测试 R²/MAE，α 不需要重新选择，也**不需要**对全部 α 重新测试。这次只补三件事：

1. **CoNIC 与 LIVECell 在 α=10000 下的测试结果**。这两个数据集在锁定的 α=1000 下略低于 FM11 中最强的模型，而验证集上 α=10000 时 BioPano 领先，所以补测 α=10000 的测试集。其余 α 不需要。
2. **逐样本预测（或逐图计数），用于误差棒和 p 值**。论文中的柱状图使用测试集分组 bootstrap（2,000 次重抽）给出误差棒，并用配对 bootstrap 给出与 FM11 的 p 值。线性探针只拟合一次，没有 seed 方差，因此需要逐样本结果；为了让 BioPano 与 FM11 使用同一组重抽样本，bootstrap 和 p 值由我们统一计算，不需要你们计算。覆盖范围：
   - 回归：锁定 α（BBBC005 α=1；BBBC013 A/B/E/F/H 行 α=1000、C/D/G 行 α=10000；CoNIC 与 LIVECell α=1000）、CoNIC/LIVECell 的 α=10000，以及 kNN（k=20、T=0.07）。这些模型与划分都与 12 月 7 日相同，脚本会核对锁定 α 和 kNN 的 R² 与当时交付的数值一致。另含 Allen cell volume（登记的 α=1）。
   - 分类：主图的 12 个数据集（登记的探针）。
   - 语义分割：cellpose、livecell、monuseg、tissuenet 的 E20 seed0，只回传每张测试图的像素混淆计数（真值 × 预测，忽略标签 255），不回传掩膜。逐图计数加总可逐位复现登记的 mDice。
3. **分类 kNN 与 few-shot（20 次抽样，用于箱线图）**：在上述 12 个分类数据集上，用与 FM11 完全相同的抽样做 kNN 与每类 5/10/20 样本的 few-shot。分类器仍是原来的 sklearn 逻辑回归，没有改动。

**传输量最小化**：回传总计不到 1 MB，只含预测类别/数值、逐图计数、分数与 SHA256 指纹。**不含图像、特征、掩膜或模型权重**；样本 ID、真值和分组也不回传，我们持有相同清单，用指纹核对顺序。

以下命令均在本分支仓库根目录运行，**请按顺序执行三步**：第 2 步会重写部分结果目录，第 1 步必须在它之前完成。

## 第 1 步：逐样本结果（CPU）

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python scripts/export_biopano_predictions_20261209.py \
  --results-root outputs/02_eval_runs/unified_paper/results \
  --model biodino_7b \
  --checkpoint-sha256 faf076b685a165f22c7d76a74bdc183e2c881963338f96e3d9fa7e525d6d56ce \
  --corrected-bbbc005-manifest collaborator_handoff/FM_evaluation/regression_alpha/bbbc005_corrected_manifest.json \
  --output-dir biopano_ld094_e4880_return/predictions
```

读取的文件（都是评测已写出的）：

- 分类与 Allen：`results/biodino_7b/global/<数据集>/test_predictions.npz`。
- 回归：12 月 4 日 α 验证时 4 个回归数据集的 `train_features.npz` / `test_features.npz`。只做 CPU 上的 Ridge 拟合，不重新提特征。若这些特征已被清理，`missing` 会列出，请按 [α 验证说明](../regression_alpha/README.md) 先重新生成这 4 个数据集的特征再运行本步。
- 分割：`results/biodino_7b/segmentation/<数据集>/<划分>/E20/seed0/test_semantic_predictions.npz`。若你们的分割结果目录没有这个文件，`missing` 会列出，请告诉我们，不要重跑分割。

结束时打印的 `mismatch` 与 `missing` 都应为空列表。`mismatch` 会检查三件事：由导出结果重算的分类、Allen 指标和分割 mDice 与登记值一致；回归锁定 α 与 kNN 的 R² 与 12 月 7 日交付一致。

## 第 2 步：补齐 12 个分类数据集的特征（GPU，仅在缺失时）

第 3 步的 kNN 需要完整训练集的特征。12 个数据集为：

`bbbc048-cellcycle bloodmnist breastmnist chammi-cp-task1 chammi-hpa-task1 chammi-hpa-task2 cyclops-protein-loc midog25-atypical organamnist organcmnist pneumoniamnist retinamnist`

先检查 `results/biodino_7b/global/<数据集>/` 下是否仍有 `train_features.npz`（有官方测试集的数据集还需要 `test_features.npz`；bbbc048-cellcycle、cyclops-protein-loc、midog25-atypical 按分组切分，只有 `train_features.npz`）。都在就跳过本步。

`run_unified_paper_global.py` 在 `component_result.json` 已存在时会直接返回，不会重新提特征。因此缺特征的数据集需先备份原结果目录、移走 `component_result.json`，再重跑。重跑与登记时的探针完全相同：

```bash
R=outputs/02_eval_runs/unified_paper/results/biodino_7b/global
for d in bbbc048-cellcycle bloodmnist breastmnist chammi-cp-task1 chammi-hpa-task1 chammi-hpa-task2 \
         cyclops-protein-loc midog25-atypical organamnist organcmnist pneumoniamnist retinamnist; do
  [ -f "$R/$d/train_features.npz" ] && continue
  mkdir -p registered_backup_20261210/$d && cp -a "$R/$d/." registered_backup_20261210/$d/
  rm -f "$R/$d/component_result.json"
  UNIFIED_PAPER_PYTHON="$(command -v python)" python scripts/run_unified_paper_global.py \
    --model biodino_7b --dataset "$d" || break
  python -c "import json,sys; a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2])); \
print(sys.argv[3], 'balanced_accuracy', a['balanced_accuracy'], b['balanced_accuracy'])" \
    registered_backup_20261210/$d/component_result.json "$R/$d/component_result.json" "$d"
done
```

每个数据集打印的两个 balanced accuracy 应一致。若不一致，请停止并把输出发给我们。

## 第 3 步：分类 kNN 与 few-shot（CPU 即可，有 GPU 时 kNN 自动用 GPU）

```bash
OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 python scripts/export_biopano_fewshot_knn_20261209.py \
  --results-root outputs/02_eval_runs/unified_paper/results \
  --model biodino_7b \
  --checkpoint-sha256 faf076b685a165f22c7d76a74bdc183e2c881963338f96e3d9fa7e525d6d56ce \
  --output-dir biopano_ld094_e4880_return/fewshot_knn
```

- kNN：余弦相似度，k=20，按 softmax(相似度/0.07) 加权投票。
- few-shot：每类 5/10/20 个训练样本，StandardScaler + LogisticRegression（`class_weight=balanced`、`max_iter=10000`），抽样 seed 0–19（脚本默认值，无需额外参数）。第 s 次抽样用 numpy `default_rng(s)` 在每个类别内打乱，所以每次抽到的训练图与 FM11 完全相同；每次抽样的样本下标记录为 `support_sha256`，供我们核对。
- 每完成一个数据集就写一次 `fewshot_knn.json`；中断后重跑即可。结束时打印的 `missing` 应为空列表。

## 回传

请把 `biopano_ld094_e4880_return/` 整个目录打包发回（不到 1 MB）：

| 文件 | 内容 |
|---|---|
| `predictions/predictions.npz` | `cls__<数据集>__prediction`（12 个分类数据集）、`reg__allen-cell-volume__prediction`；`grid__<数据集>__ridge_locked`、`grid__<数据集>__knn`、`grid__<数据集>__y`（4 个回归数据集）、`grid__{conic-cell-count,livecell-cell-count}__ridge_alpha1e4`、`grid__bbbc013__outer_held_row`；`seg__<数据集>__confusion`（图数 × 类别 × 类别）与 `seg__<数据集>__sample_index` |
| `predictions/receipt.json` | checkpoint 与脚本 SHA256、库版本；每个数据集的样本顺序、真值和分组的 SHA256；登记指标与由导出结果重算的同名指标；回归锁定 α、α=10000、kNN 的测试 R² 与 MAE |
| `fewshot_knn/fewshot_knn.json` | 每个数据集的 kNN 分数，few-shot 每个 shot（5/10/20）、每次抽样（20 次）的 balanced accuracy 与 macro F1，以及顺序、标签和 `support_sha256` 指纹 |
| `fewshot_knn/knn_predictions.npz` | 12 个数据集 kNN 的逐样本预测类别 |

若任何一步报错或 `mismatch`、`missing` 非空，请连同终端输出一起发来。

## 本地验证

我们已用 GigaPath 的已有结果和特征运行两个脚本：

- 第 1 步：12 个分类数据集与 Allen 由导出预测重算的指标与原记录逐位一致；4 个分割数据集由逐图计数重算的 mDice 与原记录一致（差异小于 1e-14）；回归锁定 α 与 kNN 的测试 R² 与 12 月 7 日跨模型表中的 GigaPath 数值一致。导出文件约 0.2 MB。
- 第 3 步：seed 0–4、每类 5/10/20 样本共 180 次 few-shot 抽样的 `support_sha256` 和分数与 FM11 few-shot 战役中 GigaPath 的原结果逐位一致；FM11 的 seed 5–19 已由我们用同一脚本补算。kNN 有 10 个数据集逐位一致，bbbc048-cellcycle 与 organamnist 相差不到 0.00005（原结果在 GPU 上计算，验证在 CPU 上，浮点运算顺序不同，个别近乎平票的样本结果翻转），不影响比较。
