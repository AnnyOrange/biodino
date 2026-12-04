# BioDINO-7B ld094 E4880 回归 α 验证

请对 BioDINO-7B ld094 E4880 的已登记 checkpoint 提供四个数据集的岭回归验证曲线。每个数据集最终使用一个 α，同一数据集上的所有模型共用它。沿用已登记的冻结特征、图像预处理和样本划分。已有特征时，网格在 CPU 上完成。

- 数据集为 BBBC005（修正后的细胞计数标签）、BBBC013、CoNIC 计数和 LIVECell 计数。
- 每折用训练子集拟合 `StandardScaler` 和带截距的 `Ridge`。候选为 `1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6`。同折附上余弦 kNN（`k=20`、温度 `0.07`）。
- BBBC005、CoNIC 和 LIVECell 在固定外层训练集内做五折分组验证。分组分别为 `plate/count/field`、原始 source image 和采集位点时间序列。BBBC005 需用修正后固定清单，其划分指纹为 `393b3cad45489020224e5c8567c7d6f0cc0c54e82d449f8ac7ae34e8b3a3cfb1`。
- BBBC013 预测 `log1p(dose)`。对每种化合物分别保留一个外层重复行，在其余三行内做留一行验证。回传时保留 `outer_held_row`，以便同一外层折内跨模型比较。若要求八个外层折共用一个经数据选出的 α，需事先指定独立的校准数据或重新锁定外层留出行。现有嵌套验证可用于每个外层折共用一个跨模型 α。

## 运行与交付

运行本分支的 [网格脚本](../../../scripts/sweep_shared_regression_alpha_20261204.py)。输入按 `<cache-root>/<model>/global/<dataset>/` 组织，每个目录包含带 `features`、`labels`、`model`、`paths` 的 `train_features.npz` 及对应 `sample_manifest.json`。BBBC005 缓存需要覆盖固定划分的全部 9,600 张图。CoNIC 另需数据包里的 `conic_cell_count.csv`。

如果缓存已清理，先按 [FM 评测说明](../README.md) 把 ld094 E4880 的 EMA 权重和训练配置绑定到独立 workspace。在已配置的仓库根目录运行下列命令生成四个数据集的特征。命令使用登记名 `biodino_7b`，如配置使用了自定义登记名，请替换成相应名称。

```bash
for dataset in bbbc005 bbbc013 conic-cell-count livecell-cell-count; do
  UNIFIED_PAPER_PYTHON="$(command -v python)" python scripts/run_unified_paper_global.py \
    --model biodino_7b --dataset "$dataset" || break
done
```

保留生成的 `train_features.npz`，再从同一个仓库根目录运行网格搜索。

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python scripts/sweep_shared_regression_alpha_20261204.py \
  --input outputs/02_eval_runs/unified_paper/results \
  --output ld094_e4880_ridge_validation.csv \
  --datasets bbbc005 bbbc013 conic-cell-count livecell-cell-count \
  --corrected-bbbc005-manifest collaborator_handoff/FM_evaluation/regression_alpha/bbbc005_corrected_manifest.json \
  --conic-count-csv /path/to/conic_cell_count.csv
```

请回传 `ld094_e4880_ridge_validation.csv` 和 checkpoint 标识、SHA256。CSV 包括 `dataset,model,outer_held_row,validation_fold,n_validation,method,alpha,r2,mae`。收齐预先确定的模型后，建议以跨模型等权平均的验证 R² 选择每个数据集的 α，并预先用固定规则处理并列。用锁定的 α 在固定留出集汇报 R²、MAE 及同样样本和特征上的 kNN 对照。
