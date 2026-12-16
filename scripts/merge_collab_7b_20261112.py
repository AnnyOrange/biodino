#!/usr/bin/env python3
"""Merge the collaborator's 21503 CLS-distillation report (as received) with the original pure-SSL 7B FM-ID results already in the report directory.
Inputs : collab_7b_21503_cls_distill_20261112/per_dataset_table_as_received.md  (transcribed from the pasted message; no raw files exist)
         dino_vae_7b_20tb_fm_eval_id_results.csv  (2026-11-06 collaborator delivery: pure SSL EMA points 13311/21503/29695/37887/46079)
Outputs: collab_21503_long.csv, merged_7b_ssl_plus_cls_distill.csv, MERGE_SUMMARY.md   (in collab_7b_21503_cls_distill_20261112/)
Effect sizes are ABSOLUTE (percentage points for fraction/percent metrics, relative % for MAE), not percentiles.
Noise reference per dataset = SD over the pure-SSL points (5 original SSL checkpoints + the 2 no-teacher control points), seed0.
"""
import csv, re, statistics
from pathlib import Path
REP = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924')
D = REP / 'collab_7b_21503_cls_distill_20261112'
POINTS = ['21503', 'dinov3_22527', 'dinov3_23551', 'history13311_22527', 'history13311_23551', 'dinov3_hoptimus0_22527', 'dinov3_hoptimus0_23551',
          'dinov3_pathfm_22527', 'dinov3_pathfm_23551', 'ctrl_22527', 'ctrl_23551']
GROUP = {'dinov3': 'A 官方7B(CLS)', 'history13311': 'B 历史13311(CLS)', 'dinov3_hoptimus0': 'C 官方7B+H-optimus-0', 'dinov3_pathfm': 'D 官方7B+PathFM', 'ctrl': '无教师对照'}
FAM_EN = {'分类': 'classification', '回归': 'regression', '检索': 'retrieval', '聚类': 'clustering', '分割': 'segmentation', '跟踪': 'tracking', '检测': 'detection', '三维检测': 'detection3d', '检测/分类/分割': 'nucls'}
rows = []
for line in (D / 'per_dataset_table_as_received.md').read_text().splitlines():
    if not line.startswith('| ') or line.startswith('| family') or line.startswith('|---'):
        continue
    c = [x.strip() for x in line.strip('|').split('|')]
    if len(c) != 14:
        continue
    fam, ds, metric = c[0], c[1].replace(' *', ''), c[2]
    vals = [float(x) for x in c[3:]]
    rows.append(dict(family=fam, dataset=ds, metric=metric, extra='*' in c[1], lower_better='↓' in metric, vals=dict(zip(POINTS, vals))))
assert len(rows) == 59, len(rows)
with (D / 'collab_21503_long.csv').open('w', newline='') as f:
    w = csv.writer(f); w.writerow(['family', 'dataset', 'metric', 'lower_is_better', 'added_in_49_key', 'point', 'value'])
    for r in rows:
        for p, v in r['vals'].items():
            w.writerow([r['family'], r['dataset'], r['metric'], r['lower_better'], r['extra'], p, v])
# original pure-SSL 7B
old = {}
for r in csv.DictReader((REP / 'dino_vae_7b_20tb_fm_eval_id_results.csv').open()):
    old[(r['task_class'], r['dataset'])] = {s: float(r[f'step_{s}']) for s in ('13311', '21503', '29695', '37887', '46079') if r.get(f'step_{s}') not in (None, '')}
OLDFAM = {'classification': '分类', 'regression': '回归', 'retrieval': '检索', 'clustering': '聚类', 'segmentation': '分割', 'detection': '检测', 'tracking': '跟踪'}
inv = {(OLDFAM[k[0]], k[1]): v for k, v in old.items()}
# consistency of the 21503 column
mism, matched = [], 0
for r in rows:
    k = (r['family'], r['dataset'])
    if k in inv and '21503' in inv[k]:
        matched += 1
        a, b = inv[k]['21503'], r['vals']['21503']
        if abs(a - b) > 0.0006 * max(1.0, abs(b)):
            mism.append((k, a, b))
missing_old = [(r['family'], r['dataset']) for r in rows if (r['family'], r['dataset']) not in inv]
# merged wide table
cols = ['ssl_13311', 'ssl_21503(collab_new)', 'ssl_29695', 'ssl_37887', 'ssl_46079'] + POINTS[1:]
with (D / 'merged_7b_ssl_plus_cls_distill.csv').open('w', newline='') as f:
    w = csv.writer(f); w.writerow(['family', 'dataset', 'metric', 'lower_is_better', 'added_in_49_key'] + cols)
    for r in rows:
        o = inv.get((r['family'], r['dataset']), {})
        w.writerow([r['family'], r['dataset'], r['metric'], r['lower_better'], r['extra'], o.get('13311', ''), r['vals']['21503'], o.get('29695', ''), o.get('37887', ''), o.get('46079', '')] + [r['vals'][p] for p in POINTS[1:]])
# effect sizes
def scale(r):          # value -> comparable units
    pct = (r['metric'].startswith('patch F1'))
    return 1.0 if (pct or r['lower_better']) else 100.0
def delta(r, p, ref='21503'):
    a, b = r['vals'][ref], r['vals'][p]
    if r['lower_better']:
        return (a - b) / a * 100.0          # relative % improvement (positive = better)
    return (b - a) * scale(r)               # percentage points (positive = better)
MISMATCH = {k for k, a, b in mism}
def noise(r):          # SD over pure-SSL points in the same units
    k = (r['family'], r['dataset']); vs = []
    if k in inv and k not in MISMATCH: vs += list(inv[k].values())          # same protocol only
    else: vs += [r['vals']['21503']]                                          # seed0-only datasets: new report points only (21503, ctrl x2)
    vs += [r['vals']['ctrl_22527'], r['vals']['ctrl_23551']]
    if len(vs) < 3: return None
    if r['lower_better']: return statistics.pstdev(vs) / statistics.mean(vs) * 100.0
    return statistics.pstdev(vs) * scale(r)
fams = ['分类', '回归', '检索', '聚类', '分割', '跟踪', '检测']
sel = [r for r in rows if not r['extra'] and r['family'] in fams]
L = ['# 合作方 21503 续训报告与原始纯 SSL 7B 的合并，2026-11-12\n',
     '来源：合作方报告由用户转发，**没有原始结果文件**，逐数据集表是从转发的文本转录的（`per_dataset_table_as_received.md`），我们没有复核其中分数。',
     '纯 SSL 7B 的原始评测是 2026-11-06 的另一批合作方交付（`dino_vae_7b_20tb_fm_eval_id_results.csv`，EMA 点 13311 / 21503 / 29695 / 37887 / 46079）。\n',
     '## 1. 两份结果的 21503 列是否一致\n']
L.append(f'逐数据集比较 21503：可比 {matched} 个，不一致（相对差 > 0.06%）{len(mism)} 个。' + ('' if not mism else '不一致项：' + '；'.join(f'{k[0]}/{k[1]} 旧 {a:.4f} 新 {b:.4f}' for k, a, b in mism[:12])))
fam_mis = {}
for k, a, b in mism: fam_mis.setdefault(k[0], []).append(f'{k[1]} 旧{a:.4f}→新{b:.4f}')
L.append('不一致项按任务族（**全部是需要多个 seed 的任务；分类、回归、检索全部一致**）：')
for fam, v in fam_mis.items(): L.append(f'- {fam}（{len(v)}）：' + '；'.join(v))
L.append('解释：旧交付（11-06）是“多 seed/fold 平均”，新报告是下游 seed0 单次，所以同一个 21503 在这些任务上分数不同。**新报告里的续训点与 21503 的比较是 seed0 对 seed0，不能与旧的纯 SSL 多 seed 均值直接比较。**\n')
L.append('新报告里没有对应纯 SSL 记录（46 键以外的 3 个或命名不同）：' + ('、'.join(f'{k[0]}/{k[1]}' for k in missing_old) or '无') + '\n')
L.append('## 2. 各点相对 21503 的绝对变化（按任务族均值；分类/检索/聚类/分割/检测为百分点，回归 MAE 为相对 %；正数 = 更好；46 键）\n')
L.append('| 点 | ' + ' | '.join(fams) + ' | 优于21503的数据集 |'); L.append('|---|' + '---:|' * len(fams) + '---:|')
for p in POINTS[1:]:
    cells = []
    for fam in fams:
        ds = [r for r in sel if r['family'] == fam]; cells.append(f'{statistics.mean(delta(r, p) for r in ds):+.2f}')
    better = sum(1 for r in sel if delta(r, p) > 0)
    L.append(f'| {p} | ' + ' | '.join(cells) + f' | {better}/{len(sel)} |')
L.append('\n纯 SSL 点之间的波动（SD，同单位，各任务族内数据集平均）作为噪声参照：\n')
L.append('| ' + ' | '.join(fams) + ' |'); L.append('|' + '---:|' * len(fams))
L.append('| ' + ' | '.join((lambda xs: f'{statistics.mean(xs):.2f}' if xs else '—')([n for n in (noise(r) for r in sel if r['family'] == fam) if n is not None]) for fam in fams) + ' |')
L.append('\n## 3. C 组（官方 7B + H-optimus-0）相对无教师对照的逐数据集差，除以该数据集的纯 SSL 波动（|z|>2 才算超过噪声）\n')
hits = []
for r in sel:
    n = noise(r)
    if not n: continue
    cd = statistics.mean(delta(r, p) for p in ('dinov3_hoptimus0_22527', 'dinov3_hoptimus0_23551')) - statistics.mean(delta(r, p) for p in ('ctrl_22527', 'ctrl_23551'))
    both = all(delta(r, a) > delta(r, b) for a, b in (('dinov3_hoptimus0_22527', 'ctrl_22527'), ('dinov3_hoptimus0_23551', 'ctrl_23551'))) or all(delta(r, a) < delta(r, b) for a, b in (('dinov3_hoptimus0_22527', 'ctrl_22527'), ('dinov3_hoptimus0_23551', 'ctrl_23551')))
    hits.append((cd / n if n else 0.0, cd, r, both))
pos = sorted([h for h in hits if h[0] > 2], reverse=True); neg = sorted([h for h in hits if h[0] < -2])
L.append(f'46 键（噪声：同协议数据集用纯 SSL 各点的波动，seed0-only 数据集用新报告的 21503 和对照两点）{len(hits)} 个数据集中：C 高于对照且超过噪声（z>2）{len(pos)} 个，低于对照且超过噪声 {len(neg)} 个，其余 {len(hits)-len(pos)-len(neg)} 个在噪声内。\n')
L.append('| 数据集 | 族 | C−对照（两点均值，单位同上） | z | 噪声估计 | 两个点方向一致 | H&E† |'); L.append('|---|---|---:|---:|---|---|---|')
HE = {'pathmnist', 'midog25-atypical', 'pcam', 'nct-crc-he', 'lc25000', 'conic', 'monuseg', 'pannuke', 'nct-crc-he-1k', 'nct-crc-he-100', 'crc-val-he-7k'}
for z, cd, r, both in pos + neg:
    L.append(f"| {r['dataset']} | {r['family']} | {cd:+.2f} | {z:+.1f} | {'仅3个点，不可靠' if (r['family'], r['dataset']) in MISMATCH or (r['family'], r['dataset']) not in inv else '7个点'} | {'是' if both else '否'} | {'†' if r['dataset'] in HE else ''} |")
L.append('\n## 4. 所有续训点相对 21503（seed0）都下降的数据集\n')
for r in sel:
    ds = [delta(r, p) for p in POINTS[1:]]
    if all(x < -0.5 for x in ds):
        k = (r['family'], r['dataset']); om = inv.get(k, {}).get('21503')
        extra = f'；但 11-06 旧交付里 21503 的多 seed 均值是 {om:.4f}，新报告的 seed0 起点 {r["vals"]["21503"]:.4f} 比它高 {r["vals"]["21503"]-om:+.4f}，续训点 {min(r["vals"][p] for p in POINTS[1:]):.4f}~{max(r["vals"][p] for p in POINTS[1:]):.4f} 大体围着多 seed 均值，**这个“下降”很可能是起点 seed0 偏高（回归均值），不一定是真实退化**' if om is not None and r['vals']['21503'] - om > 0 else ''
        L.append(f"- {r['family']}/{r['dataset']}：10 个续训点全部低于 21503，变化 {min(ds):+.2f} ~ {max(ds):+.2f}（21503 seed0 = {r['vals']['21503']:.4f}）{extra}")
L.append('\n## 5. 说明\n- 需要多个 seed 的任务（分割、聚类、检测、跟踪）在新报告里只有 seed0，噪声只能由 3 个点估计，z 会被放大；这些行不能当作显著性证据。可靠的只有分类、回归、检索（噪声来自 7 个同协议纯 SSL 点）。\n- 百分位在 11 个点内部排名会放大小数点后第 3–4 位的差异，本表改用绝对变化。\n- 下游 seed0 单次；聚类（NMI）对 seed 敏感。\n- C/D 的教师是病理 FM，H&E 数据集（†）可能与教师预训练数据重叠。\n- 与我们 H+ 分支的对照见 `hplus_fork_experiments_20261112/`。')
(D / 'MERGE_SUMMARY.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
