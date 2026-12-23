# 当前 ID 协议及 Multimodal 修正的关系（2026-10-24 核对）

本文件澄清现存版本与结果来源，不改写已冻结 campaign 的协议文件、哈希或历史分数。

## 总体 ID 目标

根目录的机器可读总体清单仍为 `protocol_v4.json`，ID 为
`bio-eval-union-v4`。五个任务族的目标是 classification 25、regression 4、
retrieval 7、clustering 7、segmentation 7，共 **50 个 task–dataset 指标**，
不是 50 个互不重叠的数据集。Detection proxy 3、CTC 1、OOD 2 另列。
清单总数不代表每项均通过准入或已经完成；LC25000 classification 等有效性限制
仍依原协议及补充文件单列。

## V5 具体指什么

当前核查到的 1PB V5 campaign 名为
`bio-eval-union-v4-source-v5-20261022`，scope 为
`ROLLING_1PB_VERSIONED_SOURCE_20261022_COMPONENTS`。
它是不可用历史源码恢复后的独立源码版本，不是统一替代 V4 的新总协议。
根目录不存在 `protocol_v5.json`。该 campaign 的 Multimodal cell 仍登记
`formal-static-v1`，可用计数为 855/172/100；不能因名字包含 V5 就认定已采用
后续修正版。旧源文件与历史分数保留自己的身份。

## Multimodal 当前正确的共同划分

当前规范 loader 与 FM/BioDINO unified-paper 活跃清单都使用
`neurips22-author-public52-v2`：作者 Training-labeled 1000、Tuning 101、
公开 Testing 52（50 microscopy + 2 WSI）。图像与 mask 在各自发布目录配对。
这是二值语义分割 probe，不是官方隐藏测试集的实例分割榜单成绩。

来源清单及哈希见
`outputs/02_eval_runs/unified_paper/multimodal_official_readiness.json`。
旧全局 basename 配对把 Tuning 图像配到 Training mask；因此旧
`formal-static-v1` 的这一项被撤回。`02_Dataset_Split_Rules.md` 中
876/176/101 的旧段落尚未同步反映这项修正；不能单凭旧文档描述继续采用它。
该问题不证明整个 V4/V5 或其它数据集都错，也不等于已逐项验证其它任务无问题。

## FM 当前实际结果

2026-10-24 重新运行 `scripts/validate_unified_multimodal_delivery.py`，通过验收：
18 个 FM + 19 个 BioDINO 比较锚点，共 37 模型 × 2 预算（E20/E50）×
5 seeds（0–4）= **370 次**修正版 Multimodal 评测。模型与 seed 间均为相同
52 个测试成员及标签哈希；每次 B32、每 epoch 验证、最佳 validation mIoU
选模型、test 一次。已核验结果、预测存在性、样本清单和统计来源。

逐结果索引：
`outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/multimodal_corrected_run_index.csv`。
验收记录：`outputs/02_eval_runs/unified_paper/validation/multimodal_corrected_delivery.json`。
这只确认该项的修正版完整性，不表示 FM 的整个 ID/CTC/OOD 全部完成。

## 当前 8k 补测与 FM 表的区别

本轮用户批准的是历史 **screening45** 曲线补齐。其定义为 25/4/4/4/8，
与 V4 五族 25/4/7/7/7 不同。其余 44 项继续按历史配方；Multimodal 已批准
统一换上述正确成员，并为全部 26 个比较点重测，另标修正版曲线。
本轮仍使用历史 screening E50/B16/seed0、末轮验证的配方；FM 修正版使用
E20/E50、B32、五 seeds、每轮验证。因此即使 Multimodal 样本身份相同，
也不能把本轮分数直接与 FM 的正式表混算，或称本轮为完整 V4-ID。

本轮变更记录：`outputs/02_eval_runs/screening45_8k_20261024/multimodal_correction.json`。
