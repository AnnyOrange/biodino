#!/usr/bin/env python3
"""Reliability screen: checkpoint-to-checkpoint jitter of the SAME H+ plain-SSL run (steps 15615..27327, 7 points, seed0) relative to the between-FM spread.
Rule fixed before looking at the orderings: drop a dataset if jitter_SD / FM_SD > 0.30 (the dataset's score moves more between neighbouring checkpoints
of one run than 30% of the spread between 18 different foundation models, i.e. one seed0 score there is not a reliable measurement).
Datasets without a jitter estimate (not in the H+ line) are kept.  EXPLORATORY.
"""
import csv, importlib.util, statistics, random
from pathlib import Path
spec = importlib.util.spec_from_file_location('so', '/mnt/huawei_deepcad/dinov3/scripts/scale_order_analysis_20261110.py')
so = importlib.util.module_from_spec(spec); spec.loader.exec_module(so)
M, Q, S = so.MAIN, so.QI, so.SUX
REP = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924')
FMS = ['bioclip','conch','cytoimagenet','cytoself','dinov3' if False else 'cytoself','dinov2','distillpath','genbio_pathfm','gigapath','hoptimus0','jump_cp','mae','morphem','openpath','pe','phikon2','siglip2','uni','virchow2']
FMS = sorted(set(FMS))
FAMMAP = {'classification': 'classification', 'regression': 'regression', 'retrieval': 'retrieval', 'clustering': 'clustering', 'segmentation': 'segmentation', 'detection_proxy': 'detection'}
steps = {15615, 16591, 17567, 19519, 21471, 23423, 27327}
vals = {}
for r in csv.DictReader((REP / 'hplus_step_table_20261109/hplus_cells_long.csv').open()):
    if int(r['step']) in steps and r['task'] in FAMMAP and (r['task'] != 'segmentation' or r['budget'] == '20') and r['value_x100'] != '':
        vals.setdefault((FAMMAP[r['task']], r['dataset']), {})[int(r['step'])] = float(r['value_x100'])
jit = {k: statistics.pstdev(v.values()) for k, v in vals.items() if len(v) >= 6}
fm = {f: so.cells(M/f, 20) for f in FMS}
OURS = {'1PB ck19519': Q/'biodino_1pb_late_ck19519', '100TB ck19499': Q/'biodino_100tb_late_ck19499', '1TB ck25999 (DDP线)': S/'biodino_1tb_cont_full_ck25999',
        '5TB ck26351': M/'biodino_5tb_l', '5TB +cls ck35623': S/'biodino_5tb_clsw3_ck35623', '20TB ck74663 纯SSL': M/'biodino_20tb_l', '20TB lw5 ck79543': M/'biodino_20tb_lw5_best',
        'S+ ck22935': Q/'biodino_20tb_splus_main_ck22935', 'B ck22935': Q/'biodino_20tb_b_main_ck22935', 'H+ ck19519 纯SSL': S/'biodino_20tb_hplus_ck19519', 'H+ E ck18639': Q/'biodino_hplus_zxr_E_mt3_lw5weights_ck18639'}
ours = {k: so.cells(p, 20) for k, p in OURS.items()}
keys = sorted(set.intersection(*[set(c) for c in list(fm.values()) + list(ours.values())]))
fmsd = {k: statistics.pstdev([fm[f][k] for f in fm]) for k in keys}
ratio = {k: jit[k] / fmsd[k] for k in keys if k in jit and fmsd[k] > 0}
drop = sorted((k for k, r in ratio.items() if r > 0.30), key=lambda k: -ratio[k]); keep = [k for k in keys if k not in drop]
print(f'common {len(keys)}; with jitter estimate {len(ratio)}; dropped {len(drop)} (jitter/FM-spread > 0.30):')
print('  ' + '; '.join(f'{k[0][:4]}/{k[1]} {ratio[k]:.2f}' for k in drop))
def score(c, ks):
    fam = {f: statistics.mean(c[k] for k in ks if k[0] == f) for f in so.FAMS if any(k[0] == f for k in ks)}
    return statistics.mean(fam.values())
random.seed(0)
def P(a, b, ks, B=2000):
    byf = {f: [k for k in ks if k[0] == f] for f in so.FAMS}; w = 0
    for _ in range(B):
        sel = [k for v in byf.values() for k in [random.choice(v) for _ in v]]
        w += score(ours[b], sel) > score(ours[a], sel)
    return w / B
chains = {'规模·纯SSL': ['1PB ck19519', '100TB ck19499', '1TB ck25999 (DDP线)', '5TB ck26351', '20TB ck74663 纯SSL'],
          '规模·最好点': ['1PB ck19519', '100TB ck19499', '1TB ck25999 (DDP线)', '5TB +cls ck35623', '20TB lw5 ck79543'],
          '尺寸·纯SSL(L=74663占位)': ['S+ ck22935', 'B ck22935', '20TB ck74663 纯SSL', 'H+ ck19519 纯SSL'],
          '尺寸·H+E(L=74663占位)': ['S+ ck22935', 'B ck22935', '20TB ck74663 纯SSL', 'H+ E ck18639']}
res = []
for tag, ks in (('全部', keys), ('去掉不可靠数据集', keep)):
    res.append(f'\n[{tag}] {len(ks)} 个数据集')
    for cn, ch in chains.items():
        res.append(f'  {cn}: ' + ' → '.join(f'{ch[i]} {score(ours[ch[i]], ks):.2f}' + ('' if i == 0 else f'({score(ours[ch[i]], ks)-score(ours[ch[i-1]], ks):+.2f},P={P(ch[i-1], ch[i], ks):.2f})') for i in range(len(ch))))
print('\n'.join(res))
Path(REP / 'target_orderings_20261112/RELIABILITY_SCREEN.md').write_text('# 可靠性筛选（同一 H+ 纯 SSL 线相邻检查点抖动 / 18 个外部 FM 的标准差 > 0.30 则去掉），2026-11-12，探索性\n\n' + f'去掉 {len(drop)} 个：' + '；'.join(f'{k[0]}/{k[1]} {ratio[k]:.2f}' for k in drop) + '\n' + '\n'.join(res) + '\n')
