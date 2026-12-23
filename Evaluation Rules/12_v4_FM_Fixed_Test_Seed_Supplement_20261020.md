# v4 FM 固定测试集与训练 seed 补测协议（2026-10-20）

状态：**书面核对稿**。本文件补充 `09_Union_v4_Protocol.md` 和
`protocol_v4.json`，不追改历史结果。它规定 FM14、新四个 FM 以及同表比较的
HS6 checkpoint 的补测口径。新结果单独存放并标记本补充协议 ID
`bio-eval-union-v4-fixed-test-seeds-20261020`。协议未核定、文件未校验或
任务未实现的 cell 记为 `PENDING`，不能用抽样 survey 或旧结果填充。

## 1. 不变的总原则

1. 每个 `(task, dataset, fold)` 在所有模型、所有训练 seed 上使用**同一份**
   train、validation、test 样本 ID 和标签。先冻结有序名单、来源文件 SHA256、
   名单 SHA256，再提特征或拟合 probe。任何 seed 不得调用拆分函数重选 test。
2. 官方划分优先且原样使用；没有官方划分时，沿用已经核准的 v4 固定
   group/source 划分。新建划分必须按患者、来源图、视野、体积或 biological
   sample 等独立单元固定一次，并明确标为**项目定义**，不能称官方。
3. seed 集合为 `0,1,2,3,4`；seed 只控制**训练侧**初始化、训练样本顺序、
   随机优化器或已有 dense probe 的随机性。validation/test 样本和 test
   预处理均不随 seed 变化。所有 seed 的 train/test 名单哈希必须完全相等。
4. v4 原有确定性 `StandardScaler + LogisticRegression(default solver)` 和
   `StandardScaler + Ridge(alpha=1)` 成绩保留为 **v4 原始单次结果**。
   固定 checkpoint、固定特征上的凸线性探针、1-NN 和特征抽取不能因为
   循环五次就声称有五个独立训练 seed。仅将求解器改为 `saga/sag` 后
   换 `random_state` 通常仍收敛到同一最优解；这不构成与 RETFound
   五次随机微调等价的重复实验，也不用于制造 seed 置信区间。
   若另做随机初始化、随机训练顺序的下游 head/微调五 seed 实验，须先
   冻结相同的训练目标、训练预算和 validation 选模规则，并与 v4
   确定性线性探针分栏；seed 0-4 均重新运行。其均值和训练 seed
   离散度只描述下游训练随机性，不描述预训练 checkpoint 间随机性。
5. Segmentation/detection 的随机 head 沿用既定 v4/v3 配方和固定 split，
   补齐缺少的 seed 0-4；E20/E50、PanNuke 三轮及 detection proxy 均分栏。
   每个 seed 只能用固定 validation 选 checkpoint，test 只评一次。
6. 新结果仅在完整样本名单、任务、特征、模型权重、probe、指标、seed 和
   来源哈希匹配时可与同批比较。保留历史 JSON；不覆盖、改名或把旧分数
   标成新协议。正式汇总只使用通过 gate 的结果，缺项列缺项。

## 2. v4 线性探针 29 项与额外 Allen

| 划分类型 | 数据集 | 本轮处理 |
|---|---|---|
| 发布方/任务方固定 test（22 项） | 12 MedMNIST；PCam；NCT-CRC-HE；CHAMMI Allen 2、CP 3、HPA 2；LIVECell-cell-count | 使用 v4 已有 train/test；确定性探针做测试单位配对检验，另设随机训练 head 时才补训练 seed。MedMNIST `val` 不充 test。 |
| 已核准来源分组（4 项） | BBBC048、CyclOps、MIDOG25、BBBC005 | 使用仓库已提交的 group/slide manifest；随机训练 head 只换训练 seed。 |
| 固定 OOF（1 项） | BBBC013 | 按 compound 的 4 个 replicate-row 留一；各 seed 都是相同 8 个 fold，不重选行。 |
| 固定来源图分组（1 项） | CoNIC-cell-count | 使用 v4 的 source-image grouped fold；test ID 不变。 |
| 历史固定但来源独立性未核准（1 项） | LC25000 classification | 暂只跑 `PROVISIONAL_LEGACY_ONLY`：固定 20,000/5,000 manifest，SHA256 `84edcdf2d30bb2b989d7d4dcc42dad1e058c59f49e167693626bf72bdcc85fd8`；原五 seed 重新切 test 的 18 模型结果不得入正式表。检索/聚类的完整集协议不受此项影响。 |
| v4 清单外额外官方任务 | Allen-cell-volume | 使用 CHAMMI 的官方 train/test，独立列结果。 |

上述 22+4+1+1+1=29 项。旧有线性 cell 先核对固定测试名单并保存
逐样本预测，以便做配对检验；不能把已有确定性结果复制四份充当五 seed。
若另设随机训练 head，五次必须真实重训并与 v4 线性分栏。若来源身份、
标签、特征缓存顺序未能对齐固定名单，先重提特征。LC25000 在来源
独立性核准前不进入正式 v4 classification aggregate。

## 3. OOD 与新增原生任务

**2026-11-04 更新**：本节保留 2026-10-20 的执行记录，不再作为 FM OOD 新测试的启动依据。X-ray/Cryo 的来源判别不是 PXCT/Cryo-IEF 作者下游任务；FILM 是项目定义分类；RSNA/BBBC041 的官方指标与本项目指标须分别声明。当前暂停与新的双重准入条件见 [14_OOD_Official_Task_and_FM_Comparison_20261104.md](14_OOD_Official_Task_and_FM_Comparison_20261104.md)。

| 项目 | 固定测试方案与入表规则 |
|---|---|
| 正式 v4 X-ray/Cryo OOD | ID 三来源各 1000，seed0 固定 70/30 reference/test；X-ray 124 volumes x 8 slices = 992；Cryo 4 projects x 20000 particles = 80000。固定 cosine kNN10，报告 AUROC/AP。完整来源名单在 `outputs/02_eval_runs/hs6_l5_deepcad_method_v4_20260927/provenance/ood_selected_records.json`；显式的 2100 条 ID bank、900 条 ID test 在 `outputs/02_eval_inputs/formal_v4/fm18_ood_selection_20261021.json`，所有模型共用。现有 `external_ood_protocol_20260707` 随机 reference 拆分结果及已撤回 survey **不能**清除正式 v4 gate。项目定义的 OOD 协议，不称来源论文官方测试划分。 |
| `film_age` | FILM 原论文没有四年龄分类的官方 test。若保留该探索任务，按 biological sample 固定一次 train/test，再训练随机 head；原 27 biological groups 的五套不同 test 结果作废。不得称论文官方分类成绩。 |
| `xray_chest` | RSNA Pneumonia 原生任务为框定位。先核对 RSNA 公开的挑战后标注、ID 映射与本地 `stage_2_test`，能匹配才使用该官方 test；不能匹配时单列固定的 patient-disjoint 内部验证，不冒充官方 test。原 64 张训练图五套 holdout 作废。 |
| `xray_bone` | RSNA Bone Age 官方 12,611 train / 1,425 validation / 200 test。2026-10-20 核对：Kaggle 四项镜像完整，train 12,611 与 test 200 张解压 PNG 均和 CSV ID 一一对应；该镜像不含官方 validation，`raw/` 两个旧 ZIP 尾部为零且无法打开。状态为 `PENDING_OFFICIAL_VALIDATION_AND_LABELS`。需另取 RSNA 官方 validation，并核实年龄真值是否可取得；只有真值可用时才能报告**官方 validation** 误差。不能自行随机重切 train 并冒充官方成绩；原 64 张训练图五套 holdout 作废。 |
| 24 域 OOD survey | 2026-10-21 按用户要求撤回并删除派生输出与代码；不进入论文图表、v4 X-ray/Cryo、原生任务或正式多 seed 均值。保留来源论文核对表以实施对应原生任务。 |
| BBBC038 / BBBC041 / BCCD / Spheroid LSFM | 作为 v4 之外的**原生任务补充表**：BBBC038 stage1 65、stage2 106 计分图（官方解答已下载）；BBBC041 完整 test120；BCCD test72；Spheroid 官方手工标注 test18。使用原生 instance segmentation、框检测、框检测、3-D centroid detection 与相应指标；不得用 proxy/survey 替代。 |
| NuCLS | 本地已有 uncorrected `noQC` 和多标注者 `EvaluationSet`，但缺发布方另列的 corrected single-rater `QC`（1744 FOV）及论文五折所需的 slide/institution 映射。先取得并核对 QC、锁定训练队列、类映射和原生检测/分类/分割指标；16 张 sampled RGB 不算官方测试。2026-10-21 本机直连 Google Drive 超时，下载需在可访问网络上完成。 |

FILM、Cryo、PXCT、BioSR、FPM-INR、SIM、Altair、RIED、Choledoch HSI 与 DHM
是否形成新的独立 OOD 任务，依
`/mnt/huawei_deepcad/benchmark/OOD_PAPER_PROTOCOL_CROSSCHECK_20261020.md`
逐项准入；没有适用的发布方 test 时写明项目固定协议。DHM 每类只有一位供体，
不能用按细胞重切声称跨供体疾病泛化。

## 4. 重名任务与复测门槛

- MoNuSeg 当前跨模型 v4 比较只用
  `outputs/02_eval_inputs/monuseg37_v4_20261012/manifest.json`，SHA256
  `6b71c7d02c3031558ceeb2b17eb57c1916520d55807249668696c061550688e7`，
  固定 train30 / extra val7 / official test14。v3 的 24/6/14 保留自己的
  历史列；2026-09-29 的不同成员 30/7/14 结果不可混入当前比较。
  2026-10-21 复核证实 FM14 的 14 个已跑模型都使用当前名单：逐一比较
  train/val/test 缓存的有序语义掩码与当前 manifest 重建结果，14/14 完全一致。
  审计脚本为 `scripts/audit_fm14_monuseg_identity_20261021.py`，结果为
  `outputs/00_reports/fm14_monuseg_identity_20261021.json`；先前称其中 13 个
  使用旧名单属于溯源误判，不应因此重复训练。
- LIVECell segmentation、cell-count regression、detection proxy 是三个
  不同 `(task,dataset)` cell。官方 COCO 名单沿用 v4；只在核实重复记录或
  train/val 同名样本会影响当前任务时记录并修明确不一致，不因名字相同重切。
- BBBC038 既有 detection proxy 仍是观察指标。Broad 后来公开的
  stage1/stage2 解答只用于另列原生实例分割评测，不追改 proxy 的历史身份。
- CTC 在 2026-10-21 的输入审计中通过 20 域、五折、11706 个已抽取文件的
  存在性和大小核查；18 个 FM 的五折原生 TRA/SEG 完成数仍为 0。
  `scripts/audit_ctc_fm18_readiness_20261021.py` 与对应 JSON 记录此次核查。
  2D/3D oracle 格式测试于同日均通过，报告在 `outputs/00_reports/ctc_oracle_{2d,3d}_20261021.json`。
  还须完成 FM14/New4 冻结编码器与固定 HoVerNet 的适配，再按 50 epoch x
  五折/模型运行；只发布全部 20 域有效的结果。
- 每个补测结果至少记录 `protocol_id`、model/checkpoint、数据版本、
  `train_ids_sha256`、`val_ids_sha256`（如有）、`test_ids_sha256`、
  `seed`、特征/头配方、指标及完整状态。验收时检查模型间与 seed 间
  test 哈希相同；训练/测试组不交；样本数和标签一致；非有限值、smoke、
  失败、未收敛项不计完成。

## 5. 论文图和显著性检验补充口径

RETFound 在每项下游任务中用五个训练 seed 改变训练数据顺序，对同一
test 评估；图中报告五次得分均值及 `mean +/- 1.96 * SD/sqrt(5)`，
并对 RETFound 与最强对照进行双侧 t 检验。这是**下游训练随机性**的
统计，不是五套 test，也不能原样套在固定特征的确定性探针上。
来源：Zhou et al., Nature 2023, Methods: Evaluation and statistical analysis,
https://www.nature.com/articles/s41586-023-06555-x 。

1. checkpoint 对比的主检验以相同 test 样本上的**配对预测**为输入。
   每个模型保存有序样本 ID、真值、原始预测/概率、独立分组 ID、
   checkpoint 和协议哈希；先核对 ID 与标签完全一致。对同一批独立
   测试单位做配对 bootstrap，每次同时重抽两个模型的对应单位，
   重算预先指定的指标及 `candidate - reference`；报告观测差值、
   95% CI 和有效抽样数。患者、slide、来源图、plate 或体积有聚类时
   以相应 group 为抽样单位，必要时按类别分层。只拿汇总 CSV 的
   五个值、或者把相关 patch 当独立样本，都不足以做此检验。
2. 在零假设下两模型预测可交换时，确证性双侧 P 值可用同一测试
   单位上两模型预测的配对置换检验：每次随机交换一整个独立单位的
   模型身份并重算完整指标。该可交换性不成立时，只报告有清楚
   抽样解释的差值 CI，不强行计算置换 P 值。
   预先声明主要指标、参考模型、数据集和 checkpoint；多个预设
   比较使用 Holm 校正。大量探索性 checkpoint/任务扫描单列并
   控制 FDR，不把在 test 上选出的最佳点当成未经选择的确证结果。
3. 分类 AUROC/AP、回归、检测、分割、检索等分别按原生指标重算。
   分割按病例/来源图重抽并保留该单位所有像素；检索按 query
   或其更高层来源单位重抽，gallery 固定并说明条件化范围。
   聚类 NMI 等全局非可加指标只有在重抽后仍可定义时才给 CI，
   否则只报描述性分数，不强行给星号。任务族均值在每个数据集内
   分别配对重抽，再按事先固定的数据集权重聚合；相关 checkpoint
   不能当作独立重复。
4. 如果另有真实随机下游训练五 seed，图上可单独画五 seed 的均值与
   离散度，并与测试单位 bootstrap 的 CI 明确区分。固定 checkpoint
   的推断范围仅是这些已给定权重及指定数据/训练协议；不能据此声称
   不同预训练随机初始化之间的显著性。

执行顺序：先只读核验和冻结名单；再用可复用缓存跑 CPU 训练头；GPU
空闲后提缺失特征及原生 dense 任务。当前本机 8 卡有其他训练/评测进程，
本补测不得抢占。骨龄上传不阻塞其余数据集。
