#!/usr/bin/env python3
"""The two orderings the user needs (2026-11-12), on ONE common dataset set for every model.
  (1) L, data scale:  1PB ~ 100TB << 1TB < 5TB < 20TB
  (2) 20TB, model size:  S+ < B < L < H+
Two views: PLAIN (same method everywhere: pure SSL, no distillation / no cls branch / no external teachers) and BEST (the best
available point per scale or size, mixed methods, chosen after seeing tests -> exploratory). Single downstream seed0, six families
equal weight, dataset-equal mean inside a family. A dataset is kept only if EVERY model in either view has it (no partial means).
"""
import importlib.util, statistics, math, csv, time
from pathlib import Path
spec = importlib.util.spec_from_file_location('so', '/mnt/huawei_deepcad/dinov3/scripts/scale_order_analysis_20261110.py')
so = importlib.util.module_from_spec(spec); spec.loader.exec_module(so)
M, Q, S = so.MAIN, so.QI, so.SUX
OUT = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/target_orderings_20261112'); OUT.mkdir(exist_ok=True)
V = {  # label -> (path, group)
 'PLAIN': {
  '1PB ck19519':(Q/'biodino_1pb_late_ck19519','scale'), '100TB ck19499':(Q/'biodino_100tb_late_ck19499','scale'),
  '1TB ck15374':(Q/'biodino_1tb_l_rerun_ck15374','scale'), '5TB ck26351':(M/'biodino_5tb_l','scale'), '20TB ck74663':(M/'biodino_20tb_l','scale'),
  'S+ ck22935':(Q/'biodino_20tb_splus_main_ck22935','size'), 'B ck22935':(Q/'biodino_20tb_b_main_ck22935','size'),
  'L ck74663':(M/'biodino_20tb_l','size'), 'H+ ck19519':(S/'biodino_20tb_hplus_ck19519','size')},
 'BEST': {
  '1PB ck487':(M/'biodino_1pb_ck487','scale'), '100TB ck19499':(Q/'biodino_100tb_late_ck19499','scale'),
  '1TB ck15374':(Q/'biodino_1tb_l_rerun_ck15374','scale'), '5TB +cls ck35623':(S/'biodino_5tb_clsw3_ck35623','scale'), '20TB lw5 ck79543':(M/'biodino_20tb_lw5_best','scale'),
  'S+ ck22935':(Q/'biodino_20tb_splus_main_ck22935','size'), 'B ck22935':(Q/'biodino_20tb_b_main_ck22935','size'),
  'L lw5 ck79543':(M/'biodino_20tb_lw5_best','size'), 'H+ E(3教师) ck18639':(Q/'biodino_hplus_zxr_E_mt3_lw5weights_ck18639','size'),
  'H+ C(CLS) ck20687':(S/'biodino_hplus_hxw_C_cls_official_hplus_hoptimus0_ck20687','size')}}
ORD = {'scale': ['1PB', '100TB', '1TB', '5TB', '20TB'], 'size': ['S+', 'B', 'L', 'H+']}
allm = {}
for view, d in V.items():
    for lab, (p, g) in d.items(): allm[(view, lab)] = p
def run(budget):
    cells = {k: so.cells(p, budget) for k, p in allm.items()}
    common = {f: sorted(set.intersection(*[{d for (ff, d) in c if ff == f} for c in cells.values()])) for f in so.FAMS}
    fam = {k: {f: statistics.mean(c[f, d] for d in common[f]) for f in so.FAMS} for k, c in cells.items()}
    return cells, common, fam
lines = ['# 两条目标顺序（同一套数据集）\n', f'生成 {time.strftime("%F %T", time.gmtime())} UTC。**探索性、事后选点；下游 seed0 单次；六类等权；不含 CTC / NuCLS / OOD。**\n',
         'PLAIN = 各处同一方法（纯 SSL，无蒸馏、无 cls 分支、无外部教师）；BEST = 每个尺度/尺寸里可用的最好点（方法不统一）。\n']
rows_csv = []
for budget in (20, 50):
    cells, common, fam = run(budget)
    lines.append(f'\n## 分割 E{budget}\n共同数据集（所有模型都有）：' + '；'.join(f'{f} {len(common[f])}个' for f in so.FAMS) + '\n')
    for f in so.FAMS: lines.append(f'- {f}: ' + ', '.join(common[f]))
    for grp, title in (('scale', 'L 的数据规模'), ('size', '20TB 的模型尺寸')):
        for view in ('PLAIN', 'BEST'):
            labs = [l for l, (p, g) in V[view].items() if g == grp]
            lines.append(f'\n### {title} — {view}（E{budget}）\n'); lines.append('| 模型 | 六类均分 | ' + ' | '.join(f[:4] for f in so.FAMS) + ' |'); lines.append('|---|---:|' + '---:|' * 6)
            for l in labs:
                fm = fam[view, l]; sc = statistics.mean(fm.values()); lines.append(f'| {l} | {sc:.2f} | ' + ' | '.join(f'{fm[f]:.1f}' for f in so.FAMS) + ' |')
                rows_csv.append([budget, grp, view, l, f'{sc:.4f}'] + [f'{fm[f]:.3f}' for f in so.FAMS])
            lines.append('\n相邻两项（后 减 前；赢的数据集数 / 共同数据集总数）：')
            for a, b in zip(labs, labs[1:]):
                ca, cb = cells[view, a], cells[view, b]
                ks = [(f, d) for f in so.FAMS for d in common[f]]
                diff = [cb[k] - ca[k] for k in ks]
                famdiff = {f: statistics.mean(cb[f, d] - ca[f, d] for d in common[f]) for f in so.FAMS}
                lines.append(f'- {a} → {b}: 六类均分 {statistics.mean(famdiff.values()):+.2f}；后者更高的数据集 {sum(1 for x in diff if x > 0)}/{len(diff)}；' + '，'.join(f'{f[:4]}{famdiff[f]:+.1f}' for f in so.FAMS))
(OUT / 'TARGET_ORDERINGS.md').write_text('\n'.join(lines) + '\n')
with (OUT / 'scores.csv').open('w', newline='') as f:
    w = csv.writer(f); w.writerow(['budget', 'group', 'view', 'model', 'score'] + so.FAMS); w.writerows(rows_csv)
print('\n'.join(lines))
