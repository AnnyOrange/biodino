# OOD 作者任务与 FM 公平比较：v2 执行规范

2026-11-05 执行修订。协议 `ood-author-task-frozen-fm-v2`。用户已授权注册 FM 的作者任务 OOD 在 deepcad GPU5 按队列启动；这不解锁旧来源二分类、FILM age、DINOv3 或 deepcad 其他 GPU。旧分数不能迁入新协议冒充重跑结果。

## 任务、样本与评分

| 数据族 / 入口 task | 作者公开内容与本轮落实 | 同协议 FM / DINOv3 比较 |
|---|---|---|
| RSNA Bone Age / `rsna_bone_age_test` | 12,611 train、1,425 validation、200 test。本轮已取得研究作者 Deeplasia 公开的原挑战赛 200 张 test 标签，逐张对应本地图像；固定下载 commit 和 SHA256。主指标为月龄 MAE。 | train 拟合 StandardScaler + Ridge(alpha=1)，test200 评分，不拿 validation 代替 test，不使用性别作为额外输入。全图缩放224，不按 test 调参。 |
| RSNA Pneumonia / `rsna_pneumonia_detection` | 保留官方全部 26,684 train 与 3,000 stage2 test；test 框使用发布方挑战赛后公开的 adjudicated annotations。训练内部按患者固定划为24,078 train /2,606 val。评分按官方文字定义：IoU 严格大于0.40:0.05:0.75、置信度排序、一对一匹配、TP/(TP+FP+FN)。 | 相同完整检测视野统一缩放224后送各冻结 backbone、256维投影及 Faster R-CNN、batch2、E10、LR候选0.001/0.005，seed0验证集选参、seed0–4拟合。空GT空预测忽略，阴性有预测计0。发布定义的本地实现，不声称与未公开服务器源码逐位等价。 |
| Cryo-EM / `cryo_structure`、`cryo_quality` | 作者四个真实项目10535/11043/11387/11388，每个80,000颗粒，共320,000。结构标签是论文使用的结构来源ID；质量目标是作者手工调整的2D类别评分，经官方 `.cs` 类别字段映射到颗粒；<0.3低、>0.7高、其余中。 | 保留作者 k=1 表征评价，排除查询颗粒自身，不编造监督 train/test。同一全颗粒视野224、逐颗粒min/max、冻结特征、余弦距离；距离及跨架构预处理是明确声明的共享实现选择。结构和质量同时输出，不能称 supervised linear probe 或 CryoRanker 全网络微调复现。 |
| Cryo-EM pose / `cryo_pose_clustering` | 作者任务是12个模拟粒子数据集，每组24,000颗粒；论文报告1-NN pose-class accuracy，并用UMAP展示。Zenodo只在 `EMD-4608_J8/labels_for_clustering.json` 中发布一组12类标签；该表可按 UID 与其 CryoSPARC 姿态元数据及 restack 对齐。 | EMD-4608 使用作者发布标签。其余11组按同一论文类别规则，用确定性 ExtraTrees 角度映射恢复标签，并逐组验证每类2,000颗粒；这是基于作者标签和 `alignments3D/pose` 元数据重建的映射，作者未单独发布生成脚本，因此必须披露。评分仍用作者报告的 per-dataset top-1 1-NN，不替换为 CryoWizard K-means。 |
| PXCT / `pxct_synapse` | 作者 captcha 任务为1µm³配准区域的四级突触置信度；C319有240、Y357有29个完整评分区域。已解码官方 MATLAB 专家表并下载匹配坐标的原生 mag1 PXCT 区域。保留四级混淆和派生二分类（平均分≥2.5），precision/recall/F1/F2，F2的β=2。 | 先复现专家 PXCT 对 FIB–SEM 的统计。FM使用每个立方体三个轴的全部切片，体内统一强度归一化，各切片冻结编码后均值；固定 StandardScaler+Ridge(alpha=1)预测 FIB–SEM 平均置信度。按两 specimen 留一评测，无 test 调参。**作者没有发布 FM train/test；留一划分是我们的新增比较协议，不称官方 ML benchmark。** |
| BBBC041 / `bbbc041_detection` | 发布方确有 train/test 和细胞框任务。保留全部七类，包括 difficult；原120张 test 不动；1208张官方train内部固定1087/121。 | 相同冻结检测器和肺炎相同预算；COCO AP@[.50:.95]、maxDets300 是项目统一指标，作者未规定官方评分器。不能把“指标是项目选择”误写成“官方没有 test”。 |
| FILM / `film_spend_reconstruction` | 作者公开 Fig.2 原始126×200×200光谱图像和SPEND代码。新版直接调用发布包中的轴选择、四种翻转和CSBDeep patch生成/归一化：512个16×64×64 patch，作者10%尾部验证得到461/51。无干净参考真值、无独立官方test。 | 冻结各FM或DINOv3的逐波段空间特征，统一224输入和14×14特征网格；同一线性3D卷积残差重建头。MAE、Adam lr4e-5、batch16、100epoch×20更新、同一验证选点/LR调度、seed0–4。输出完整126波段重建、光谱及逐patch验证残差。报告作者自监督目标上的验证MAE，不能称干净图像PSNR/SSIM或独立test泛化。年龄分类仅为额外supplemental，不再代表FILM作者任务。 |

RSNA 官方 train/test 包含同一 NIH 患者的不同图像；9,281张训练图与test患者重合。本版本保留作者划分并明确披露，因此不能称患者独立的泛化实验。此前患者清退版本属于另一协议，不能混合。

Cryo 结构来源标签是作者任务标签；此前把来源ID一概视为无效、把作者 `scores.json` 一概视为无真值的判断撤回。但旧的 ID-vs-Cryo 来源二分类仍不是作者颗粒结构任务。真实数据上的结构与质量1-NN已接入。模拟姿态任务使用 EMD-4608 发布类别作锚点，以作者姿态角元数据恢复其他11组类别；逐粒子映射写入清单并保留来源哈希。该映射不是作者单独发布的脚本，结果中需标记为映射重建。

## 多 Seed

多 seed 适用于训练中含随机性的任务头；确定性 probe 重复五次只会复制同一结果，不能称为多 seed。

| OOD 任务 | 多 seed 处理 |
|---|---|
| RSNA pneumonia detector | 支持 seed0–4，按五次独立头训练报告均值和标准差；同一官方 test。 |
| BBBC041 detector | 支持 seed0–4，按五次独立头训练报告均值和标准差；同一官方 test。 |
| FILM SPEND reconstruction | 单次调用执行seed0–4，报告每 seed 结果及汇总；共享固定patch及特征缓存。 |
| RSNA bone age Ridge | 固定训练集、Scaler和Ridge，无随机步骤；报告一个结果。改变数据划分会改变官方test使用方式，不作为五个训练seed。 |
| Cryo structure / quality / pose 1-NN | 特征提取和1-NN确定性；报告一个结果。姿态标签重建不是随机训练过程，不做重复 seed。 |
| PXCT Ridge | 固定的两个留一标本fold，无随机训练步骤；报告两fold及汇总，不伪造seed重复。 |

同一随机 seed 编号在不同模型中使用相同数据顺序和头训练设置。若后续增加seed，必须保留逐seed结果，不按最好seed挑结果。现有主表只在模型权重和任务配置明确支持这些重复时才汇总seed均值±标准差。

## 公平性与结果身份

所有模型读同一不可变样本清单、同一目标、同一切分、同一任务头和选参预算。分类/回归可采用线性读出；检测保留原生框，Cryo保留作者1-NN评价，PXCT保留四级与派生检测统计。作者网络原成绩与我们冻结表征成绩分列。各编码器只保留其发布权重要求的归一化和架构适配；全局读出使用现有统一 final CLS + patch mean 或已声明的架构对应读出。

对于监督任务，所有学习的标准化和任务头只拟合训练成员；PXCT每折独立拟合。无标签Cryo测试集的自排除近邻属于作者的表征评价，不应与监督测试泄漏混淆。FILM复用作者的单图自监督机制，训练和验证patch可以重叠，因此其验证值仅反映自监督拟合，不能作为独立样本泛化证据；不得把作者单图重建流程改称官方train/test。作者SPEND、BM4D、N2V输出只作光谱方法对照，不作为监督目标或干净真值。

模型预训练是否含该数据需单独披露；新模态不自动意味着对每个FM都属于严格OOD。

新结果（含 FILM 的五 seed 重建）写入 `outputs/02_eval_runs/unified_paper/author_task_v2/results/`。必须保留逐样本预测、样本清单hash、任务身份、预算及评分定义。仅有代码或输入审计不等于模型完成评测。新共享probe成功或异常退出时删除本次特征缓存；FILM五个seed完成后删除缓存。活跃任务缓存不得提前清理。

## 执行入口与数据准备

### 2026-11-05 FM 执行批次

本批次覆盖统一注册表中的18个 FM，排入270个任务调用：每模型骨龄1、肺炎检测5 seeds、Cryo真实颗粒结构/质量1、Cryo姿态1、PXCT1、BBBC041检测5 seeds、FILM重建1次（内部seed0–4）。Cryo结构与质量指标由同一次特征提取共同产生；FILM单次调用保存五个seed结果。FILM age分类和历史X-ray/Cryo来源二分类不在此队列。

队列为 `outputs/02_eval_runs/unified_paper/fm_author_ood_gpu5_queue.json`，管理器状态为 `outputs/02_eval_runs/unified_paper/author_task_v2/fm_gpu5_campaign/status.json`，单任务日志位于 `author_task_v2/logs/`。deepcad GPU5 最多运行两个 worker；两者仍共同受35%显存准入、40%占用上限、每卡最多两个活跃任务及账号共享RAM检查约束。实测较小模型峰值后按观测设置保守预留，较大模型保持单任务运行；预测峰值超过限制时等待，不降batch或更改任务协议。Cryo姿态项依赖 `cryo_pose.json`：作者包完整下载并验MD5、完成12组UID/姿态标签映射和样本配额核验后才可执行。worker存活不等于结果完成；最终覆盖从270个逐任务结果文件核对。

统一入口：

```bash
python scripts/run_unified_ood_author_task.py --task rsna_bone_age_test --model MODEL
python scripts/run_unified_ood_author_task.py --task cryo_structure --model MODEL
python scripts/run_unified_ood_author_task.py --task cryo_pose_clustering --model MODEL
python scripts/run_unified_ood_author_task.py --task film_spend_reconstruction --model MODEL
python scripts/run_unified_ood_author_task.py --task pxct_synapse --model MODEL
python scripts/run_unified_ood_author_task.py --task rsna_pneumonia_detection --model MODEL --seed 0
python scripts/run_unified_ood_author_task.py --task bbbc041_detection --model MODEL --seed 0
```

FM 的 author-task-v2 任务按 `fm_author_ood_gpu5_queue.json` 运行；专用 worker 限于 deepcad GPU5 和注册 FM。BioDINO 仍使用共同任务入口，但本轮未排入。`--show-admission`仅检查来源，不加载模型。模型类型只决定 encoder，不决定标签或指标。FM OOD 暂停文件仅对该协议中显式列出的任务放行；旧来源判别入口不加入新队列。

数据准备：`/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python scripts/prepare_ood_author_v2.py --task all`。清单在 `outputs/02_eval_inputs/ood_author_v2/`。已有清单内容不一致时拒绝覆盖，必须显式建立版本；下载失败不会转用validation或低分辨率输入。`cryo_pose` 校验 Zenodo 作者包 MD5、粒子 UID 对齐、元数据 SHA256、12×24,000 粒子及每类2,000后写出姿态映射清单。

CPU来源审计与专家统计：同一Python执行 `scripts/audit_ood_author_v2.py`。审计结果见报告目录 `OOD_AUTHOR_V2_INPUT_AUDIT.json`；它不是FM模型评分。

## 核查的一手资料

- [Cryo-IEF论文](https://www.nature.com/articles/s41592-025-02916-8)、[作者代码](https://github.com/westlake-repl/Cryo-IEF)、[真实颗粒发布](https://zenodo.org/records/17066297)、[12个模拟数据集](https://zenodo.org/records/17066236)：Fig.2、Fig.4、Fig.5、k-NN methods及补充数据表。
- [PXCT论文](https://www.nature.com/articles/s41592-025-02891-0)、[作者分析与坐标](https://github.com/cboschp/ptychoStainedTissue)：captcha methods、MATLAB专家表及配准重建链接。
- [Deeplasia研究作者固定版本的test标签](https://github.com/aimi-bonn/Deeplasia/blob/b010cff8693f64712e65dfba2c817438f2da09f5/data/rsna_test.csv)：200张原RSNA test；SHA256写入清单。
- [RSNA肺炎评价规则](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/overview/evaluation)、[BBBC041发布页](https://bbbc.broadinstitute.org/BBBC041)。
- [FILM论文与数据/代码说明](https://www.nature.com/articles/s41592-026-03090-1)。

## FILM原生重建与双入口实现

`dinov3/eval/eval_ood/film_native.py`直接读取发布包中的SPEND纯函数与CSBDeep数据生成器，不更改作者源码。固定seed0仅用于使所有模型得到同一组patch；原代码未公布固定随机成员，故不声称复现作者某次随机运行的精确patch清单。原始图像、作者代码、配置及生成后配对均保存SHA256；数据准备和正式运行都核验这些身份。

`run_unified_paper_film_spend.py`实现五次头拟合、每epoch断点、best head、完整图像重建和可验证输出。谱轴保留全部126层，不能先对谱求平均再声称完成去噪。FM二维编码器逐波段读取，统一线性3D卷积头整合相邻谱层，按固定重叠tile恢复完整数据。算法头替换是统一冻结表征比较，不能称作者3D U-Net原网络复现。推理采用作者2/99.8百分位归一化并还原原始强度单位。训练过程中仅用原始图像的作者自排列目标，不读取SPEND/N2V/BM4D输出；后者仅在输出光谱对照时读取。临时空间特征在成功或异常退出时清除。

FM独立入口：`python scripts/run_fm_ood_author_task.py --model MODEL --task TASK`。DINOv3独立入口：`python -m dinov3.eval.eval_ood.author_runner --model MODEL --task TASK`。两者只验证模型种类，随后调用同一个共享任务入口；没有另写一份FM专属标签/划分/评分器。旧FM独立队列仍受暂停约束，不能将历史结果重命名为新版结果。

六个数据族都有明确任务处理；官方未公开独立test的任务必须保留上述身份差异，不能统一宣称所有六族都是官方test benchmark。实际完成情况只按队列中的校验结果、逐样本预测及模型身份核验报告；入队或 worker 存活不代表任务完成。

## 两项要求复核结论

当前不能标记“六个OOD数据族全部通过作者协议与公平比较验收”。共享入口和预算是实现条件，不是已完成模型运行及科学有效性验收的证明。骨龄、肺炎、BBBC041保留了发布方test和原生目标；其中肺炎采用公开公式的本地评分实现，BBBC041采用明确声明的通用COCO AP。Cryo采用作者真实颗粒及结构/质量目标，但具体距离/预处理为共享适配，尚未证明作者评价实现完全等价。PXCT有真实作者标注和原生指标，但没有官方FM划分，新增留一标本比较应独立声明。

FILM当前主输出是同一原始图像产生、可能重叠的patch验证集上的自监督MAE，且该验证集同时用于选择epoch。这不是独立test，也不是真实干净图像去噪误差；不能仅凭该值写成“我们的模型OOD泛化优于其他FM”。可以作为作者去噪目标上的同协议自监督重建分析，必须与独立测试结果分列。将其写成原生任务实现，不意味着解决了独立OOD效果证据问题。

本次已补充CPU手算边界验证：RSNA严格IoU阈值/重复框/阴性处理，Cryo近邻排除自身，PXCT2.5阈值及F2；不把这些验证冒充官方服务器源码一致性或GPU端到端运行。逐项结论记录于报告目录`OOD_TWO_REQUIREMENTS_REAUDIT.json`。
