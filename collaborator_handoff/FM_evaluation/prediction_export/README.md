# BioPano-7B ld094 E4880：回传逐样本预测与分类 few-shot / kNN

## 目的

1. **bootstrap 误差棒**：全局分类和回归都只拟合一次冻结特征上的线性探针，没有 seed 方差。论文中的误差棒使用测试集分组 bootstrap（2,000 次重抽）。为了让 BioPano 与 FM11 使用同一组重抽样本，并能做配对比较，请只回传逐样本的**预测值**，bootstrap 由我们统一计算。
2. **回归 α**：12 月 7 日交付的留出测试只有锁定 α、α=1 和 kNN。本次补全 4 个回归数据集在全部 11 个 α（含 CoNIC、LIVECell、BBBC013 的 α=10000）下的测试预测。
3. **分类 few-shot / kNN 箱线图**：在 12 个分类数据集上，用与 FM11 完全相同的抽样做 kNN 与每类 1/5/10/20 样本的 few-shot，抽样 50 次。

回传共约 3 MB，只含预测数值、分数和 SHA256 指纹。**不含图像、特征或模型权重**；样本 ID、真值和分组也不回传，我们持有相同清单，用指纹核对。

checkpoint：ld094 E4880，update 26383 的 EMA teacher，SHA256 `faf076b685a165f22c7d76a74bdc183e2c881963338f96e3d9fa7e525d6d56ce`，登记名 `biodino_7b`。以下命令均在本分支仓库根目录运行。**请按顺序执行三步**：第 2 步会重写部分结果目录，第 1 步必须在它之前完成。

## 第 1 步：逐样本预测与回归 α 网格（CPU）

读取评测已写出的 `outputs/02_eval_runs/unified_paper/results/biodino_7b/global/<数据集>/test_predictions.npz`，以及 12 月 4 日 α 验证时 4 个回归数据集的 `train_features.npz` / `test_features.npz`。

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python scripts/export_biopano_predictions_20261209.py \
  --results-root outputs/02_eval_runs/unified_paper/results \
  --model biodino_7b \
  --checkpoint-sha256 faf076b685a165f22c7d76a74bdc183e2c881963338f96e3d9fa7e525d6d56ce \
  --corrected-bbbc005-manifest collaborator_handoff/FM_evaluation/regression_alpha/bbbc005_corrected_manifest.json \
  --output-dir biopano_ld094_e4880_return/predictions
```

- **已登记任务**：全部分类与回归数据集（Ridge α=1）只保留预测列；多标签的 chestmnist 另保留逐标签分数（float32），供 AUC/AP 使用。BBBC005 的已登记预测是旧标签版本，我们会改用下面网格部分的修正标签结果，无需处理。
- **回归 α 网格**：BBBC005（修正标签）、BBBC013、CoNIC 计数、LIVECell 计数在固定测试集上导出 11 个 α（1e-4 … 1e6）的 Ridge 预测与余弦 kNN（k=20、T=0.07）预测。拟合代码与 [α 网格脚本](../../../scripts/sweep_shared_regression_alpha_20261204.py) 相同，划分与 12 月 7 日的 `heldout_locked_alpha.csv` 相同；BBBC013 仍是每个外层行由同化合物其余 3 行训练。
- 若 4 个回归数据集的特征已被清理，`receipt.json` 的 `missing` 会列出，其余部分照常导出。此时请按 [α 验证说明](../regression_alpha/README.md) 先重新生成这 4 个数据集的特征，再运行本步。
- 结束时打印的 `mismatch` 与 `missing` 都应为空列表。

## 第 2 步：补齐 12 个分类数据集的特征（GPU，仅在缺失时）

kNN 需要完整训练集的特征。12 个数据集为：

`bbbc048-cellcycle bloodmnist breastmnist chammi-cp-task1 chammi-hpa-task1 chammi-hpa-task2 cyclops-protein-loc midog25-atypical organamnist organcmnist pneumoniamnist retinamnist`

先检查 `results/biodino_7b/global/<数据集>/` 下是否仍有 `train_features.npz`（有官方测试集的数据集还需要 `test_features.npz`；bbbc048-cellcycle、cyclops-protein-loc、midog25-atypical 按分组切分，只有 `train_features.npz`）。都在就跳过本步。

`run_unified_paper_global.py` 在 `component_result.json` 已存在时会直接返回，不会重新提特征。因此缺特征的数据集需先备份原结果目录、移走 `component_result.json`，再重跑。重跑与登记时的探针完全相同，会重新写出同样的结果与特征：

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

每个数据集打印的两个 balanced accuracy 应一致（重跑的是同一冻结特征和同一探针）。若不一致，请停止并把输出发给我们。

## 第 3 步：分类 kNN 与 few-shot（CPU 即可，有 GPU 时 kNN 自动用 GPU）

```bash
OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 python scripts/export_biopano_fewshot_knn_20261209.py \
  --results-root outputs/02_eval_runs/unified_paper/results \
  --model biodino_7b \
  --checkpoint-sha256 faf076b685a165f22c7d76a74bdc183e2c881963338f96e3d9fa7e525d6d56ce \
  --output-dir biopano_ld094_e4880_return/fewshot_knn
```

- kNN：余弦相似度，k=20，按 softmax(相似度/0.07) 加权投票。
- few-shot：每类 1/5/10/20 个训练样本，StandardScaler + LogisticRegression（`class_weight=balanced`、`max_iter=10000`），抽样 seed 0–49。第 s 次抽样用 numpy `default_rng(s)` 在每个类别内打乱，所以每次抽到的训练图与 FM11 完全相同；每次抽样的样本下标记录为 `support_sha256`，供我们核对。
- 每完成一个数据集就写一次 `fewshot_knn.json`，中断后可重跑（已完成的数据集会被重新计算并覆盖）。结束时打印的 `missing` 应为空列表。

## 回传

请把 `biopano_ld094_e4880_return/` 整个目录打包发回：

| 文件 | 内容 |
|---|---|
| `predictions/predictions.npz` | `cls__<数据集>__prediction`、`cls__chestmnist__score`、`reg__<数据集>__prediction`（已登记任务）；`grid__<数据集>__ridge`（测试样本数 × 11 个 α）、`grid__<数据集>__knn`、`grid__<数据集>__y`、`grid__bbbc013__outer_held_row` |
| `predictions/receipt.json` | checkpoint 与脚本 SHA256、库版本；每个数据集的样本顺序、真值和分组的 SHA256；评测原记录的指标与由导出预测重算的同名指标（`recomputed_matches_reported` 应全部为 true）；网格部分每个 α 的测试 R² 和 MAE |
| `fewshot_knn/fewshot_knn.json` | 每个数据集的 kNN 分数，few-shot 每个 shot、每次抽样的 balanced accuracy 与 macro F1，以及训练/测试顺序、标签和 `support_sha256` 指纹 |
| `fewshot_knn/knn_predictions.npz` | 12 个数据集 kNN 的逐样本预测类别（用于 bootstrap） |

若任何一步报错或 `mismatch`、`missing` 非空，请连同终端输出一起发来。

## 本地验证

我们已用 GigaPath 的已有结果和特征运行两个脚本：

- 第 1 步：30 个已登记数据集由导出预测重算的指标与原记录逐位一致；网格部分在 α=1、α=1000 和 kNN 上与 12 月 7 日跨模型表中的 GigaPath 测试成绩一致。
- 第 3 步：seed 0–4 共 240 次 few-shot 抽样的 `support_sha256` 和分数与 FM11 few-shot 战役中 GigaPath 的原结果逐位一致。kNN 有 10 个数据集逐位一致，bbbc048-cellcycle 与 organamnist 相差不到 0.00005（原结果在 GPU 上计算，验证在 CPU 上，浮点运算顺序不同，个别近乎平票的样本结果翻转），不影响比较。
