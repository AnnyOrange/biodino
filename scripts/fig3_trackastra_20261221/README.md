# Fig. 3 细胞追踪对照

[项目 CTC 分折图](../../outputs/00_reports/biopano_ctc_scope_20261221/CTC_folds_seed0.pdf) · [两套权重的 CTC 核对](../../outputs/00_reports/biopano_ctc_scope_20261221/CTC_CHECKPOINTS.md) · [HeLa 对照](../../outputs/00_reports/biopano_ctc_scope_20261221/TRACKASTRA.md) · [六集扩展](../../outputs/00_reports/biopano_ctc_scope_20261221/TRACKASTRA_EXTENSION.md)

## 三个问题

1. 从视频出发能否完成追踪。沿用项目五折划分和 [CTC 官方定义](https://celltrackingchallenge.net/evaluation-methodology/)的 TRA，统一下游 seed 0。原图使用第 0 折，完整五折覆盖 20 个数据集。合作方 ck26383 只有日志和回执，不能与自训模型互换。
2. 只变换冻结特征能否改善同一跟踪器。在两个 HeLa 集上分别用 02 训练、01 评估，比较重训 Trackastra、官方 DINOv3-7B、自训 E4880 蒸馏终点 ck26383。实验记录中的其他检查点仅保留历史，不进入比较。主要指标是 LNK，CT 和 TF 衡量完整或连续的正确轨迹。
3. 观察到的差异能否迁移到其他实拍二维数据集。在 BF-C2DL-HSC、BF-C2DL-MuSC、Fluo-C2DL-MSC、Fluo-N2DH-GOWT1、PhC-C2DH-U373、PhC-C2DL-PSC 上按相同规则重做这三组。该扩展与 HeLa 两集分开报告。原图的其余 10 个外部 FM 尚未纳入 Trackastra 对照。

## 依据与改动

[Dalinghaus 等的 MIDL 短文](https://openreview.net/attachment?id=4OLrHi9ROr&name=pdf) 的方法和附录给出两个 HeLa 数据集、序列方向、8 个种子、逐掩码平均、映射到 7 维再相加的依据。采用[作者的 counterfactual 分支](https://github.com/MIDL26-Short-Tracking/trackastra_y/tree/2428c87519a7eb6e06af8211f6255c64b3af0132)中的 WRFeatures、随机裁剪、增强、TrackingTransformer、训练损失、窗口预测和贪心解码。按论文文字实现加法融合。作者公开的其他分支有不同的融合位置，未直接移植。

- 本项目在原分辨率将单通道逐帧 1% 和 99% 分位数归一化、复制成 RGB，分别套用各模型规定的归一化。右下反射填充至 16 的倍数。取冻结末层 patch 特征，按双线性插值后的标注掩码均值汇聚。训练只优化 4096→7 的线性层和统一的跟踪器。无 FM 组保留 7 维基础特征及坐标。
- 根据逐帧首个前景像素重新编号。原始标签用于按对象对齐特征、构建训练监督和最终打分。推断时 Transformer 仅见坐标、时间、特征和填充掩码。保存的边为按帧拼接的节点索引。评分保留所有孤立对象，分裂用出度判定，保留跨帧间隔的真值母子边。
- 每个数据集和种子独立训练。每步均匀抽 8 个 6 帧窗口，256 像素裁剪，AdamW，峰值学习率 1e-4，10% 预热后余弦退火，固定 1,024 步，只评估末步。训练预算缩短，属于先导实验。配对比较前校验每步增强后坐标的拼接摘要。训练种子描述优化波动，不能当作独立的生物学重复。
- 在 hxw 保存每组末步头和预测图。check_graph.py 将边重建为轨迹，用 py-ctcmetrics 的图编辑计数和生物学指标重新评分。原始启动遇到本地模块名与 Python 标准库 queue 冲突，发生在模型导入前。已改名并保留失败记录于 logs/import_conflict。测试用三步试跑存于 smoke，排除在汇总外。

## 运行位置和状态

hxw 的工作区为 /data/xzj/fig3_trackastra_20261221。data 是直接下载的 8 个官方训练压缩包，expected 是主楼相同数据的 SHA-256 清单。下载完成后做 ZIP 逐项 CRC 和整体 SHA-256 核对。正式模型读取已有权重。官方 7B 在主楼提特征，传输 .npz。模板、模型头和缓存没有混入原项目的 CTC 结果。

- hxw 的 pilot_plan.json 和 pilot_status.json 记录首轮。调度会在失败或发现 HOLD 后停止放新作业。STOP 也会中止训练。未设置进程失败自动重启。
- extended/status.json 记录六集扩展进度，完成首轮重建核对后运行。STOP_EXTENDED 停止扩展放行。final_status.json 记录自训 ck26383 接续状态。STOP_FINAL 停止后续放行。两个队列均会核对原生 CTC 的运行状态并使用空卡。
- 主楼的 outputs/02_eval_runs/fig3_trackastra_20261221/results 只回收小结果与核验标记。tmux 的 ta_sync 与 ta_six_sync 分别刷新两份报告。运行目录放置 STOP_REFRESH 停止刷新。原始 CTC 结果由 ctc_panel.py 只读汇总。

## 2026-12-21 资源与绘图范围更新

用户只允许蒸馏终点进入 BioPano 对比。[Fig. 3f 证据表](../../outputs/00_reports/biopano_ctc_scope_20261221/CTC_CHECKPOINTS.md) 记录适用范围。最初的四组试跑与旧扩展清单仅用于留档。六集扩展已在第一份清单派发任务前更换为三组 144 项。自训 ck26383 要在 HeLa 上完成复核后再派发六集关联任务。当前主图未改。

用户已重新开放 5090-lyx-xr 的 GPU 4–7。2026-12-21 在此四卡上设置并回读了每卡 450 W 的功率上限。任何后续派发前都应检查对应卡的 enforced.power.limit 和空闲状态，若重启导致限值复位则先恢复限值。现有 Trackastra 队列仍在 hxw。
