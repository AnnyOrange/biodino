# 评测协议与复现边界

先读 [当前 ID 协议及 Multimodal 修正说明](../Evaluation%20Rules/13_Current_ID_Protocol_Status_20261024.md)。
它说明当前代码与历史 V4/V5 campaign 的关系。历史文件并不都代表当前有效协议。

- 完整 V4-ID：五任务族共 50 个 task–dataset 指标，不是 50 个独立数据集。
- historical screening45：历史 45 项范围；不能标成完整 V4-ID。
- selected29：独立子集，不能与上述范围互换。
- Multimodal CellSeg：当前采用 `neurips22-author-public52-v2`，1000/101/52。
  历史 `formal-static-v1` 的错误图像/mask 配对分数已撤回。

修正版 Multimodal 是公开测试成员上的二值语义分割 probe，
不是官方隐藏测试集实例分割榜单成绩。不同预算、种子和选模规则的结果不可混算。

## 复现所需材料

每次实验应保留源码版本、配置、数据划分及内容哈希、checkpoint 身份、种子、
训练预算、验证选模规则、逐项结果和环境信息。代码存在不表示该评测已经完成。

本源码发布不包含原始数据、checkpoint、特征缓存、集群上的 vendor 工具和运行结果。
已有协议中的 `outputs/...` 路径指向原实验记录，不会随发布目录一并提供。
原集群调度脚本需另外配置机器、资源准入与存储路径。

CTC 的当前实现使用逐页 TIFF 与稀疏重叠统计。资源控制代码与对应测试保留，
但发布检查不会启动 GPU 训练、评测或远程作业。
