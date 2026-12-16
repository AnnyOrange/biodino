#!/usr/bin/env python3
"""Per-dataset listing of the two target orderings (2026-11-12).  EXPLORATORY, seed0.
 Scale (L):  1PB ~ 100TB << 1TB < 5TB < 20TB   [1PB ck19519, 100TB ck19499, 1TB ck25999 (DDP line), 5TB ck26351, 20TB ck74663; pure SSL]
 Size (20TB): S+ < B < L < H+ < 7B               [S+ ck22935, B ck22935, L ck74663, H+ ck19519, 7B ck21503 = collaborator 11-12 seed0; pure SSL]
All values percent (segmentation = mean(E20,E50) as the collaborator does); regression = MAE (lower is better, no R^2 for 7B).  7B is the collaborator's
protocol (different pipeline) -> its columns are a bridge.  tie: |diff| < 0.05 points (percent metrics) or < 0.5 % (MAE).
"""
import csv, importlib.util, statistics
from pathlib import Path
REP = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924'); OUT = REP / 'target_orderings_20261112'
spec = importlib.util.spec_from_file_location('so', '/mnt/huawei_deepcad/dinov3/scripts/scale_order_analysis_20261110.py'); so = importlib.util.module_from_spec(spec); spec.loader.exec_module(so)
M, Q, S = so.MAIN, so.QI, so.SUX
SCALE = [('1PB ck19519', Q/'biodino_1pb_late_ck19519'), ('100TB ck19499', Q/'biodino_100tb_late_ck19499'), ('1TB ck25999', S/'biodino_1tb_cont_full_ck25999'),
         ('5TB ck26351', M/'biodino_5tb_l'), ('20TB ck74663', M/'biodino_20tb_l')]
SIZE = [('S+ ck22935', Q/'biodino_20tb_splus_main_ck22935'), ('B ck22935', Q/'biodino_20tb_b_main_ck22935'), ('L ck74663', M/'biodino_20tb_l'), ('H+ ck19519', S/'biodino_20tb_hplus_ck19519')]
FAMEN = {'分类': 'classification', '检索': 'retrieval', '聚类': 'clustering', '分割': 'segmentation', '检测': 'detection'}
POINTS = ['21503', 'dinov3_22527', 'dinov3_23551', 'history13311_22527', 'history13311_23551', 'dinov3_hoptimus0_22527', 'dinov3_hoptimus0_23551', 'dinov3_pathfm_22527', 'dinov3_pathfm_23551', 'ctrl_22527', 'ctrl_23551']
RD = ['bbbc005', 'bbbc013', 'conic-cell-count', 'livecell-cell-count', 'allen-cell-volume']
c7 = {}; mae7 = {}
for line in (REP / 'collab_7b_21503_cls_distill_20261112/per_dataset_table_as_received.md').read_text().splitlines():
    if line.startswith('| ') and not line.startswith('| family') and not line.startswith('|---'):
        c = [x.strip() for x in line.strip('|').split('|')]
        if len(c) != 14: continue
        v = float(c[3 + POINTS.index('21503')])
        if c[0] in FAMEN and '*' not in c[1]: c7[(FAMEN[c[0]], c[1])] = v if FAMEN[c[0]] == 'detection' else v * 100
        if c[0] == '回归' and c[1] in RD: mae7[c[1]] = v
allm = {}
for lab, p in SCALE + SIZE:
    a, b = so.cells(p, 20), so.cells(p, 50); d = {}
    for (fam, ds), v in a.items():
        if fam == 'segmentation' and (fam, ds) in b: d[fam, ds] = (v + b[fam, ds]) / 2
        elif fam in FAMEN.values(): d[fam, ds] = v
    allm[lab] = d
    allm[lab + '|mae'] = {ds: (so.read(p / 'global' / ds / 'component_result.json') or {}).get('mae') for ds in RD}
keys = [(f, d) for f in FAMEN.values() for d in sorted(set.intersection(*[{x for (ff, x) in allm[l] if ff == f} for l, _ in SCALE + SIZE]) & {x for (ff, x) in c7 if ff == f})]
def rel(a, b, mae):                      # b relative to a: +1 better, 0 tie, -1 worse
    if a is None or b is None: return None
    if mae: d = (a - b) / a * 100; return 1 if d > 0.5 else (-1 if d < -0.5 else 0)
    d = b - a; return 1 if d > 0.05 else (-1 if d < -0.05 else 0)
def mark(x): return {1: '▲', 0: '=', -1: '▼', None: '?'}[x]
SC = [l for l, _ in SCALE]; SZ = [l for l, _ in SIZE] + ['7B ck21503*']
L = ['# 两条目标顺序，按数据集逐个列出（探索性，seed0）\n',
     '**规模（L，纯 SSL）**：1PB ck19519 ≈ 100TB ck19499 ≪ 1TB ck25999（DDP 线，有 bf16 混淆）< 5TB ck26351 < 20TB ck74663。',
     '**尺寸（20TB，纯 SSL）**：S+ ck22935 < B ck22935 < L ck74663 < H+ ck19519 < 7B ck21503（\\*= 合作方 11-12，seed0，另一套评测流程，桥接）。',
     '数值为百分制，分割 = E20/E50 平均；回归行为 **MAE（越低越好）**，7B 没有 R²。每行末尾的符号是相邻两项的比较（▲ 后者更好，= 持平，▼ 后者更差；持平 = 差 < 0.05 点或 MAE 差 < 0.5%）。\n',
     '同步数的 L ck22935 还在测（63 项中只出了 10 项），出来后补上，所以尺寸一栏暂用 L ck74663。\n']
def block(title, labs, getter, mae_getter, last_is_7b=False):
    L.append(f'\n## {title}\n'); L.append('| 族 | 数据集 | ' + ' | '.join(labs) + ' | 相邻比较 |'); L.append('|---|---|' + '---:|' * len(labs) + '---|')
    tally = {}
    for f, d in keys:
        vals = [getter(l, f, d) for l in labs]
        rs = [rel(a, b, False) for a, b in zip(vals, vals[1:])]
        for i, r in enumerate(rs): tally.setdefault((f, i), []).append(r)
        L.append(f'| {f[:4]} | {d} | ' + ' | '.join('—' if v is None else f'{v:.1f}' for v in vals) + ' | ' + ' '.join(mark(r) for r in rs) + ' |')
    for d in RD:
        vals = [mae_getter(l, d) for l in labs]
        rs = [rel(a, b, True) for a, b in zip(vals, vals[1:])]
        for i, r in enumerate(rs): tally.setdefault(('regression(MAE)', i), []).append(r)
        L.append(f'| 回归MAE | {d} | ' + ' | '.join('—' if v is None else f'{v:.4g}' for v in vals) + ' | ' + ' '.join(mark(r) for r in rs) + ' |')
    L.append('\n**相邻两项在多少个数据集上成立（▲ / = / ▼）**\n'); L.append('| 比较 | ' + ' | '.join(['分类', '检索', '聚类', '分割', '检测', '回归MAE', '合计']) + ' |'); L.append('|---|' + '---|' * 7)
    for i in range(len(labs) - 1):
        cells = []; tot = [0, 0, 0]
        for f in list(FAMEN.values()) + ['regression(MAE)']:
            rr = [r for r in tally.get((f, i), []) if r is not None]
            n = (sum(1 for r in rr if r == 1), sum(1 for r in rr if r == 0), sum(1 for r in rr if r == -1))
            cells.append(f'{n[0]}/{n[1]}/{n[2]}'); tot = [t + x for t, x in zip(tot, n)]
        L.append(f'| {labs[i]} → {labs[i+1]} | ' + ' | '.join(cells) + f" | **{tot[0]}/{tot[1]}/{tot[2]}** |")
get_s = lambda l, f, d: allm[l].get((f, d))
get_z = lambda l, f, d: (c7.get((f, d)) if l.startswith('7B') else allm[l].get((f, d)))
block('一、L 的数据规模', SC, get_s, lambda l, d: allm[l + '|mae'].get(d))
block('二、20TB 的模型尺寸', SZ, get_z, lambda l, d: (mae7.get(d) if l.startswith('7B') else allm[l + '|mae'].get(d)))
(OUT / 'PER_DATASET_ORDERINGS.md').write_text('\n'.join(L) + '\n')
print('\n'.join(l for l in L if l.startswith('| ') and ('→' in l or l.startswith('| 比较')) or l.startswith('## ')))
