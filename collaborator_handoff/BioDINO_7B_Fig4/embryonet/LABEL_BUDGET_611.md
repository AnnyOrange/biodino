# EmbryoNet 青鳉标签预算（论文口径，按全部 611 个官方训练胚胎）——BioDINO-7B 补跑说明

2026-12-08 整理。**本说明取代 `LABEL_BUDGET.md`（11-27 版）。**请用这里的协议跑 7B 的 25%、50%、75% 三档；
100% 直接用你们已经跑完的主实验，不需要重跑。

## 1. 为什么换协议

旧版（`LABEL_BUDGET.md`）的预算是 **470 个内部训练胚胎**的百分比，而且每一档都用另外 141 个内部验证胚胎的
标签选 epoch、不重训。这样有两个问题：

1. 旧版的“100%”其实只用了官方训练包的 77%（470/611），和用全部训练数据的官方 EmbryoNet 不对等；
2. 每个点除了预算内的胚胎，还用到了 141 个验证胚胎的标签，“用了多少标注”说不清楚。

新协议下，**每个点用到的全部标签就是它的预算**，100% 就是主实验（全部 611 个胚胎，选 epoch 后重训），和
EmbryoNet、7B 主实验完全对等。

## 2. 实验设置（与我们 BioPano-L 完全相同，只换主干）

| 项 | 设置 |
|---|---|
| 物种 | 青鳉（medaka），官方测试包（DOI 10.48606/34，102 个胚胎）不动 |
| 抽样池 | 官方训练包（DOI 10.48606/35）的**全部 611 个胚胎**（63 个孔）= 主实验 manifest 中 split 为 `train` 或 `validation` 的行 |
| 预算 | 25%（152 个胚胎）、50%（305 个）、75%（459 个），每档 10 次抽样（draw 0–9）；100% = 主实验 seed 17/23/42 |
| 抽样方式 | 按 处理组（Normal / Nodal 孔）× 结局（死亡 / 存活）分层，每层至少 1 个胚胎；随机种子固定（`20261203 + 100×百分比 + draw`） |
| 选 epoch | **只在抽到的子集内部**按孔留出约 18% 的孔（`GroupShuffleSplit`，`random_state = 17 + draw`，两边都必须含 3 类）选 epoch（宏 F1，平局取交叉熵低者，patience 8） |
| 重训 | 选出 epoch 后，用**整个子集**重训到该 epoch（100 epoch 余弦日程，与主实验相同），在官方测试包上测一次 |
| 训练 seed | draw 0/1/2 → 17/23/42；draw 3–9 → 100 + draw |
| 主干与头 | 你们的冻结 7B + `biodino7b_frozen_attn_reg`（与我们 `frozen_attn_reg` 的头和超参数逐项相同；就是你们主实验用的模式） |
| 运行数 | 30 个子集 × 2（选 epoch 运行 + 重训运行，两者同时启动，重训运行每个 epoch 存一次可训练参数，选出 epoch 后取对应那一份评估，结果与“训到该 epoch 就停”相同）= **60 次** |

## 3. 前提

主实验已经按 `README.md` 跑完，即 `$EMBRYONET_WORK` 下有：

- `medaka_manifest.json`（`prepare_v2.py` 生成的主实验 manifest；第 4 节的 `verify` 会核对抽样是否与我们一致）；
- `results/medaka/biodino7b_frozen_attn_reg/seed_{17,23,42}/predictions.npz`（100% 档）；
- 官方 EmbryoNet 预测：`results/medaka/official/predictions_selected.npz`；没有的话脚本自动改用本包的
  `reference/results/medaka/official/`。

新增脚本（都在 `code/`，与其他脚本一样用 `paths.py` 读路径）：

| 文件 | 作用 |
|---|---|
| `code/paper_budget_611.py` | `build` 生成 30 个子集 manifest；`verify` 与我们的子集逐一核对；`run` 调度 60 次训练；`score` 打分 |
| `code/stats_611.py` | 与官方 EmbryoNet 的显著性（分层 bootstrap + 单样本 t 检验），指标：准确率、宏 F1、平衡准确率 |
| `reference_label_budget/biopano_l_611/` | 我们 BioPano-L 的结果与 30 个子集的 SHA256（见第 7 节） |

## 4. 运行

```bash
export EMBRYONET_WORK=/path/to/embryonet_v2_work        # 与主实验相同
export DINOV3_REPO=/path/to/dinov3
export BIODINO7B_CKPT=/path/to/your_7b_checkpoint.pth
export BIODINO7B_CONFIG=/path/to/your_7b_config.yaml
cd code

# 1) 生成 30 个子集（写到 $EMBRYONET_WORK/paper_budget_611/）
python paper_budget_611.py build

# 2) 核对：必须输出 "30/30 subsets identical to the BioPano-L reference"，否则不要继续
python paper_budget_611.py verify

# 3) 训练（GPU 列表与每卡并发按你们显存设置；可断点续跑，在 paper_budget_611/ 下放 STOP 文件停止派发）
python paper_budget_611.py run --gpus 0 1 2 3 4 5 6 7 --per-gpu 1

# 4) 打分（25–75% 的 30 个重训运行 + 主实验 3 个 seed 作为 100%）
python paper_budget_611.py score

# 5) 显著性（与官方 EmbryoNet）
python stats_611.py
```

说明：

- `verify` 比对的是每个子集抽到的胚胎列表和内部验证孔的 SHA256，以及胚胎数；30 个全部一致，7B 与 BioPano-L 才能逐次配对比较。
  如果不一致，通常是 `medaka_manifest.json` 不是主实验那份（例如 sklearn 版本不同导致主实验划分不同），请先联系我们。
- 每次运行的显存与主实验单次运行相同；选 epoch 运行和重训运行会同时占卡。`run` 在机器可用内存低于 `--min-free-gib`（默认 120 GiB）时暂停派发。
- 若只想先跑一档：先跑完整命令也可以随时 `STOP`，已完成的运行（有 `result.json`）下次自动跳过。

## 5. 输出与回传

`$EMBRYONET_WORK/paper_budget_611/` 下：

| 文件 | 内容 |
|---|---|
| `budget_index.json` | 每个子集的胚胎数、内部拟合/验证胚胎数、SHA256 |
| `runs/frac_<百分比>/draw_<d>/biodino7b_frozen_attn_reg/{select,final}/` | `result.json`、`progress.json`、`run.log`；`final/` 下另有 `predictions.npz` |
| `paper_budget_611_long.csv`、`PAPER_BUDGET_611_SUMMARY.md` | 逐次结果与汇总（8view raw / track） |
| `paper_budget_611_stats.csv` | 均值 ± SD、95% CI、与 EmbryoNet 之差、t 检验 p、bootstrap 95% CI 与 p（准确率、宏 F1、平衡准确率） |

**请回传：** `budget_index.json`、`paper_budget_611_long.csv`、`PAPER_BUDGET_611_SUMMARY.md`、`paper_budget_611_stats.csv`，
以及 60 个 `result.json` 和 30 个 `final/predictions.npz`（每个约 1.7 MB；有了它们我们可以独立重算，并与 BioPano-L 做逐次配对比较）。

## 6. 与旧版 `LABEL_BUDGET.md` 的区别

| | 旧版（11-27，已取代） | 新版（本说明） |
|---|---|---|
| 抽样池 | 470 个内部训练胚胎 | 全部 611 个官方训练胚胎 |
| 预算 | 5/10/25/50/75/100% of 470 | 25/50/75% of 611 + 100% = 主实验 |
| 选 epoch | 固定的 141 个内部验证胚胎（预算外的标签） | 子集内部留出的孔（预算内） |
| 重训 | 不重训 | 子集整体重训 |
| 头 | meanfilm 与 attn_reg 两种 | 只跑 `biodino7b_frozen_attn_reg` |

旧版若已开始跑，可以停掉；其结果不再用于 Fig. 4。

## 7. 我们 BioPano-L 的参考结果（`reference_label_budget/biopano_l_611/`）

冻结 BioPano-L（20TB lw5 ck79543）+ `frozen_attn_reg`，8view，不加轨迹后处理，全部帧；25–75% 为 10 次抽样，100% 为 3 个 seed。
p 为与官方 EmbryoNet 比较的单侧分层 bootstrap p（5,000 次：随机取一次抽样 × 对 102 个测试胚胎有放回重采样）。

| 预算（占 611） | 准确率 | p | 宏 F1 | p | 平衡准确率 | p |
|---|---:|---:|---:|---:|---:|---:|
| 25%（152） | 0.706 ± 0.049 | 0.46 | 0.683 ± 0.053 | 0.55 | 0.660 ± 0.058 | 0.60 |
| 50%（305） | 0.757 ± 0.053 | 0.16 | 0.736 ± 0.045 | 0.16 | 0.723 ± 0.040 | 0.14 |
| 75%（459） | 0.789 ± 0.049 | 0.068 | 0.762 ± 0.036 | 0.069 | 0.749 ± 0.032 | 0.031 |
| 100%（611） | 0.827 ± 0.020 | <0.001 | 0.792 ± 0.015 | <0.001 | 0.774 ± 0.014 | <0.001 |
| 官方 EmbryoNet | 0.698 | | 0.696 | | 0.683 | |
| 你们的 7B 主实验（100%） | 0.835 | | 0.800 | | 0.785 | |

文件：`paper_budget_611_long.csv`（逐次）、`paper_budget_611_stats.csv`（统计，含逐次数值）、`PAPER_BUDGET_611_SUMMARY.md`、
`budget_index_reference.json`（30 个子集的 SHA256，`verify` 用）。我们用本目录的 `paper_budget_611.py` 在自己的数据上重新
`build`，30 个子集与我们实际训练用的子集逐行一致；`stats_611.py` 对我们的预测重算，输出与上表的统计文件逐字节相同。
