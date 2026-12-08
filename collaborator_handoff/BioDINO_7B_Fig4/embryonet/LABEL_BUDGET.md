# EmbryoNet 标签预算（label efficiency）补充实验

> **2026-12-08：本说明已被 `LABEL_BUDGET_611.md` 取代，请改用新协议。** 本版的预算是 470 个内部训练胚胎的百分比，且用预算外的 141 个验证胚胎选 epoch、不重训，“100%”只相当于官方训练包的 77%。新协议按全部 611 个官方训练胚胎抽样、子集内选 epoch 后重训，100% 即主实验。下面内容仅作记录保留。

2026-11-27 补充。主实验（`README.md`）只用全部训练胚胎；本补充按训练胚胎比例画出学习曲线，和我们 BioPano-L 的同一实验直接比较。**协议、划分、头和超参数与我们完全一致，只换主干。**

## 1. 要跑什么

| 项 | 设置 |
|---|---|
| 物种 | 青鳉（medaka） |
| 训练胚胎比例 | 5%、10%、25%、50%、75%、100%（470 个训练胚胎中按胚胎整体抽样） |
| 抽样次数 | 5–75% 每档 10 次（draw 0–9），100% 3 次（draw 0–2） |
| 训练 seed | draw 0/1/2 → 17/23/42；draw 3–9 → 100+draw |
| 分类头（mode） | `biodino7b_frozen_meanfilm`、`biodino7b_frozen_attn_reg`（与我们的 `frozen_meanfilm`、`frozen_attn_reg` 头和超参数完全相同，主干换成 7B） |
| 选 epoch | 在内部验证胚胎上选，测试该 epoch；**不**在 train+validation 上重训 |
| 总运行数 | 5 档 × 10 次 × 2 头 + 100% × 3 次 × 2 头 = **106 次**（最小版本：只跑 `biodino7b_frozen_attn_reg`，53 次） |

注意：因为不重训，100% 这一档的数字**不等于**主实验的数字（我们 BioPano-L：预算曲线 100% 的 8view/track 准确率 0.814，主实验 0.878）。两者分开报告。

## 2. 怎么跑（与主实验同一个 `--work` 目录，先完成主实验的数据准备）

```bash
cd code
# 训练（默认 6 档 × 2 头；每卡 1 个作业，空闲显存 ≥ 40 GB 才启动；可用 --gpus/--per-gpu/--min-free-mib 调整）
python run_lowdata.py --work $EMBRYONET_WORK --crops $EMBRYONET_CROPS \
    --dinov3-repo $DINOV3_REPO --backbone-ckpt $BIODINO7B_CKPT --backbone-config $BIODINO7B_CONFIG
# 只跑最小版本
python run_lowdata.py ... --modes biodino7b_frozen_attn_reg
# 打分与统计（输出到 <work>/results_lowdata/）
python score_lowdata.py --work $EMBRYONET_WORK     # lowdata_long.csv、LOWDATA_SUMMARY.md
python stats_lowdata.py --work $EMBRYONET_WORK     # lowdata_stats.csv、LOWDATA_STATS.md（与官方模型的 t 检验和分层 bootstrap）
```

- 结果目录：`<work>/results_lowdata/medaka/frac_<百分比>/<mode>/draw_<d>/`（`result.json`、`predictions.npz`、`progress.json`、`run.log`）。已有 `result.json` 的运行会跳过，可断点续跑；在 `<work>` 下放 `STOP` 文件停止派发新作业。
- 官方模型的预测从 `<work>/results/medaka/official/` 读，没有就读本包 `reference/results/medaka/official/`。

## 3. 核对

- `score_lowdata.py`、`stats_lowdata.py` 与我们实际使用的脚本只差路径读取方式；用它们对我们 BioPano-L 的预测重新打分，`LOWDATA_SUMMARY.md` 与 `LOWDATA_STATS.md` **逐字节相同**（2026-11-27 在 suxin 上核对）。
- `train_v2.py` 新增的 `biodino7b_frozen_meanfilm` 只在模式表里加了一行，取 `frozen_meanfilm` 的池化方式、学习率、dropout、权重衰减。

## 4. 参考结果（我们的 BioPano-L）

`reference_label_budget/biopano_l/`：`LOWDATA_SUMMARY.md`、`LOWDATA_STATS.md`、`lowdata_long.csv`、`lowdata_stats.csv`，含全部 6 档（5/10/25/50/75/100%，2026-11-30 补齐 50% 与 75%）。

我们 BioPano-L 的青鳉 8view/track 准确率（10 次抽样均值；100% 为 3 次；官方模型用全部数据为 0.781）：

| 训练胚胎 | frozen_attn_reg | frozen_meanfilm |
|---|---|---|
| 5% | 0.586 | 0.619 |
| 10% | 0.632 | 0.641 |
| 25% | 0.686 | 0.687 |
| 50% | 0.764 | 0.720 |
| 75% | 0.801 | 0.781 |
| 100% | 0.814 | 0.768 |

## 5. 请回传

`<work>/results_lowdata/` 下的 `lowdata_long.csv`、`LOWDATA_SUMMARY.md`、`lowdata_stats.csv`、`LOWDATA_STATS.md`，以及每次运行的 `result.json`（`predictions.npz` 可选，便于我们独立重算）。
