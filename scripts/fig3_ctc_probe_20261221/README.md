# Fig. 3 的细胞关联分析

[主图工作稿](../../plot/fig3/tracking_20261221/Fig3_Trackastra_draft.pdf) · [完整五折核对稿](../../plot/fig3/tracking_20261221/Fig3_CTC_all_folds.pdf) · [诊断图](../../plot/fig3/tracking_20261221/Tracking_controls.pdf) · [动态进度](../../plot/fig3/tracking_20261221/STATUS.md) · [冻结的实验设计](PROTOCOL.md)

## 主图怎么安排

把 Fig. 3 的共同问题写成“冻结视觉编码器，在每类任务内采用相同的评测方法，比较表征迁移表现”。不同任务允许使用不同的输出头。分类是线性探针，分割是 1×1 卷积线性头，回归用 kNN，BCCD 用 Faster R-CNN，NuCLS 用混合 Mask R-CNN。图 3f 采用统一的 Trackastra 架构与预算有直接先例。标题建议用 **Cell linking on CTC 2D**。使用标注候选时，不能声称模型从原始视频直接完成检测和追踪。

- **主图 f** 展示相同细胞候选下的 LNK。12 个 FM 分别训练投影和相同架构的跟踪器。加无 FM 对照，以检验图像特征相对已有位置和形态信息的增益。主图 a 只计一次此任务。配套结果报告 CT、TF 及各数据集相对于无 FM 和官方 7B 的差值。若仅 LNK 上升，只写连接错误减少。
- **表征诊断** 展示细胞中心裁剪的余弦最近邻、最近质心、原始像素和随机期望。两帧中身份持续且目标帧至少有两个候选的查询才参与。没有出场、消失和母女分裂的判断。附近背景可能提供线索。最近质心达到 99.14%，所以直接匹配分数不支持“模型改进了完整追踪”的结论。
- **扩展数据** 报告原有 20 个数据集的端到端 TRA 和逐折分数。原图合作方 E4880 ck26383 的第 0 折 46.37，统一 seed 0 后为 1/12。五折均值是 35.71，3/12。只展示第 0 折会改变读者对总体表现的判断。[各折对照图](../../outputs/00_reports/biopano_ctc_scope_20261221/CTC_folds_seed0.pdf)保留这个结果。既有 DINOHoVerNet 还接收原图，关联主要基于重叠、质心和指派，TRA 可能随分割而变化，无法单独归因于身份特征。

## 可以借鉴的公开研究

| 公开方法 | 做法与用途 | 本项目的取舍 |
|---|---|---|
| [CTC 官方 Cell Linking Benchmark](https://celltrackingchallenge.net/ctc-vii/) 和 [CLB 说明](https://public.celltrackingchallenge.net/documents/Cell%20Linking%20Benchmark.pdf) | 所有方法获得相同的不完美 ERR_SEG 掩码，建立轨迹并处理漏检。通用赛道包括 8 个二维和 5 个三维真实数据集。 | 适合作为检验掩码误差影响的独立验证。当前 8 集使用 GT TRA 标注对象，只是本地控制实验。不能称为 CLB 官方结果。官方 OP_CLB 同时使用 LNK 和 BIO。 |
| [Trackastra，ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/09819.pdf) 和 [EPFL-CH 参赛记录](https://celltrackingchallenge.net/participants/EPFL-CH/) | 对已分出的细胞预测关联，结合贪心或图优化恢复轨迹，支持分裂。 | 提供有公开参照的统一跟踪器，固定架构、训练预算、候选对象及解码规则。 |
| [Dalinghaus 等，MIDL 2026 短文，表 1](https://openreview.net/attachment?id=4OLrHi9ROr&name=pdf) 和[作者实现](https://github.com/MIDL26-Short-Tracking/trackastra_y) | 在两组 HeLa 上把 SAM、μSAM、MAESTER 的掩码均值或中心特征映射到 Trackastra，比较 LNK。 | 直接支持 FM 特征消融。新实验用细胞中心裁剪、统一全局空间均值、八集和缩短预算，均为本项目改动。旧全帧掩码池化结果独立留档。 |
| [DINOv3 第 6.1.5 节及表 5](https://arxiv.org/html/2508.10104v1) 与 [Zyss 等表 5](https://link.springer.com/article/10.1186/s12859-025-06344-5#Tab5) | 前者在自然视频上按 patch 相似度作非参数标签传播，后者对细胞匹配比较质心、深度特征和组合。 | 支持不训练解码器的直接读出。我们做相邻帧全候选身份检索，每帧提供标注位置，与首帧掩码传播的条件不同。 |
| [TrackMate/Mastodon 基线](https://celltrackingchallenge.net/latest-clb-results/)、[KTH-SE 提交方案](https://public.celltrackingchallenge.net/participants/CLB/KTH-SE-X.pdf) 和 [ByoTrack 的 KOFT 提交代码](https://github.com/raphaelreme/byotrack/blob/main/examples/ctc/README.md) | 提供现成的传统跟踪对照。KTH 使用 Viterbi 搜索，ByoTrack 使用 KOFT。 | 可作运动与形状对照。固定掩码后，如果跟踪算法根本不接收 FM 特征，就不能用它对 FM 排名。此次未另跑这三种方法。 |

## 读图和合图条件

1. 归档原图为合作方的 E4880 ck26383。新增实验只接自训 E4880 ck26383。相同步数不证明两个模型相同，需获得可比的编码器权重摘要、张量比对或可信来源记录。若无法核实，则用同一份自训权重重算其余面板，或把新图作为独立实验，不在同一行合并。
2. 两个版本保留原图 c–e 的 19 个任务和原始分组 bootstrap。g–h 统一为单个下游 seed 0。五折核对稿的 f 也统一为 seed 0。五折核对稿中，BioPano 在 22 个任务中 17 项第一。跟踪工作稿的 a 暂时只包含 21 项，f 为设计说明。雷达图为原有 19 项。kNN 和任务选择存在探索性，排名限于所列模型、数据和读出。单种子的检测差异不代表重复训练显著领先。
3. 新实验每个模型有 8 个数据集 × 8 个下游种子。每个数据集 02 训练，01 评价。候选对象按帧独立重编号，特征提取器只读取像素；身份标签用于构造监督、核对对象顺序和评分。组间核对相同的采样和增强坐标。训练 1,024 步后只评价末步。每次从边重建轨迹，用 py-ctcmetrics 复核 LNK、CT 和 TF。种子衡量优化波动，不能替代独立视频。分数相近时，同时看逐数据集差异和留一集敏感性。
4. 读出所用的原始候选不同，TRA、LNK、身份 Top-1 不能混合求均值。所有对照完整并确认身份后才能将追踪排名纳入主图。若外观没有稳定改善基线，应报告限制，不能改用领先的折替代。

## 复核路径

主楼目录为 outputs/02_eval_runs/fig3_ctc_probe_20261221。hxw 目录为 /data/xzj/fig3_ctc_probe_20261221。使用各主机上已核验的 CTC 压缩包。16 个序列的像素摘要相同。模型保持在原主机，跨机仅传特征、代码、摘要与结果。编码器和检索辅助模块来自 scripts/fig3_expand_20261221，实际运行副本在工作目录的 code 下。首批三个外部模型在权重加载前缺少 benchmark_eval，改用 hxw 已有的完整评测镜像后启动，原始错误记录保存在 logs/import_before_model_load。

主楼 f3id_relay 传送均值特征并逐文件校验 SHA-256，f3id_sync 每三分钟回收小结果和更新图表。hxw 的 f3id_assoc 按空卡、RAM、原有任务和作业锁准入。提取器和训练器不自动重启失败任务。hxw 的 HOLD 停止派发，STOP 中断本项目任务。报告由 summary.py 根据完整性检查生成，单独的 Tracking_complete.pdf 在全部结果复核后绘制。它不自动覆盖原图。两个 Fig. 3 工作版本可由 figure.py 从原始归档重建。
