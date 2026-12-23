#!/usr/bin/env python3
"""Dataset screening from the 18 EXTERNAL FMs only (target-blind) + per-dataset contributions to the contested orderings.  EXPLORATORY.
Screen: a dataset is kept when the 18 external FMs separate on it: between-FM std (seed0, percent points) >= THRESH.  Saturated or flat datasets
(everything within ~1-2 points) carry no information about model differences.  The threshold is fixed BEFORE looking at our models (2.0).
Per-dataset contributions are reported for the full common set so you can see which datasets pull each comparison.
"""
import importlib.util, statistics, random
from pathlib import Path
spec = importlib.util.spec_from_file_location('so', '/mnt/huawei_deepcad/dinov3/scripts/scale_order_analysis_20261110.py')
so = importlib.util.module_from_spec(spec); spec.loader.exec_module(so)
M, Q, S = so.MAIN, so.QI, so.SUX
FMS = ['bioclip','conch','cytoimagenet','cytoself','dinov2','distillpath','genbio_pathfm','gigapath','hoptimus0','jump_cp','mae','morphem','openpath','pe','phikon2','siglip2','uni','virchow2']
THRESH = 2.0
OURS = {'1TB ck25999 (DDP线)': S/'biodino_1tb_cont_full_ck25999', '1TB ck15374': Q/'biodino_1tb_l_rerun_ck15374', '5TB ck26351': M/'biodino_5tb_l', '5TB +cls ck35623': S/'biodino_5tb_clsw3_ck35623',
        '20TB ck74663 纯SSL': M/'biodino_20tb_l', '20TB lw5 ck79543': M/'biodino_20tb_lw5_best', '1PB ck19519': Q/'biodino_1pb_late_ck19519', '100TB ck19499': Q/'biodino_100tb_late_ck19499',
        'S+ ck22935': Q/'biodino_20tb_splus_main_ck22935', 'B ck22935': Q/'biodino_20tb_b_main_ck22935', 'H+ ck19519 纯SSL': S/'biodino_20tb_hplus_ck19519', 'H+ E ck18639': Q/'biodino_hplus_zxr_E_mt3_lw5weights_ck18639'}
out = ['# 数据集筛选（只用 18 个外部 FM 的分数）与各数据集的贡献，2026-11-12，探索性\n',
       f'筛选阈值在看我们的模型之前就固定：18 个外部 FM 在该数据集上的标准差（百分点）≥ {THRESH}。\n']
for budget in (20,):
    fm = {f: so.cells(M/f, budget) for f in FMS}
    ours = {k: so.cells(p, budget) for k, p in OURS.items()}
    keys = sorted(set.intersection(*[set(c) for c in list(fm.values()) + list(ours.values())]))
    spread = {k: statistics.pstdev([fm[f][k] for f in FMS]) for k in keys}
    keep = [k for k in keys if spread[k] >= THRESH]; drop = [k for k in keys if spread[k] < THRESH]
    out.append(f'共同数据集 {len(keys)} 个；保留 {len(keep)}，去掉 {len(drop)}（FM 间标准差 < {THRESH}）。\n')
    out.append('去掉的：' + '，'.join(f'{k[0][:4]}/{k[1]}({spread[k]:.1f})' for k in sorted(drop, key=lambda x: spread[x])) + '\n')
    def score(c, ks):
        fam = {f: statistics.mean(c[k] for k in ks if k[0] == f) for f in so.FAMS if any(k[0] == f for k in ks)}
        return statistics.mean(fam.values()), fam
    random.seed(0)
    def boot(a, b, ks, B=2000):
        byf = {f: [k for k in ks if k[0] == f] for f in so.FAMS if any(k[0] == f for k in ks)}; w = 0
        for _ in range(B):
            sel = [random.choice(v) for v in byf.values() for _ in v]
            sel = [k for f, v in byf.items() for k in [random.choice(v) for _ in v]]
            w += score(ours[b], sel)[0] > score(ours[a], sel)[0]
        return w / B
    chains = {'规模·纯SSL': ['1PB ck19519', '100TB ck19499', '1TB ck25999 (DDP线)', '5TB ck26351', '20TB ck74663 纯SSL'],
              '规模·最好点': ['1PB ck19519', '100TB ck19499', '1TB ck25999 (DDP线)', '5TB +cls ck35623', '20TB lw5 ck79543'],
              '尺寸·纯SSL(L=74663，占位，等L 22935)': ['S+ ck22935', 'B ck22935', '20TB ck74663 纯SSL', 'H+ ck19519 纯SSL'],
              '尺寸·H+ E(L=74663，占位)': ['S+ ck22935', 'B ck22935', '20TB ck74663 纯SSL', 'H+ E ck18639']}
    for tag, ks in (('全部共同数据集', keys), (f'外部FM有区分度的数据集(≥{THRESH})', keep)):
        out.append(f'\n## 分割 E{budget} · {tag}（{len(ks)}个）\n')
        for cname, ch in chains.items():
            out.append(f'**{cname}**：' + ' → '.join(f'{ch[i]} {score(ours[ch[i]], ks)[0]:.2f}' + ('' if i == 0 else f'（{score(ours[ch[i]], ks)[0]-score(ours[ch[i-1]], ks)[0]:+.2f}, P={boot(ch[i-1], ch[i], ks):.2f}）') for i in range(len(ch))) + '\n')
    # per-dataset contributions of the contested pairs
    pairs = [('1TB ck25999 (DDP线)', '5TB ck26351'), ('5TB ck26351', '20TB ck74663 纯SSL'), ('B ck22935', '20TB ck74663 纯SSL'), ('20TB ck74663 纯SSL', 'H+ ck19519 纯SSL'), ('20TB lw5 ck79543', 'H+ E ck18639')]
    out.append('\n## 各数据集的差（后 减 前，百分点），按每对比较排序，仅列最拖后腿的 8 个和最拉动的 5 个\n')
    for a, b in pairs:
        d = sorted(((ours[b][k] - ours[a][k], k) for k in keys))
        out.append(f'\n**{a} → {b}**（FM 间标准差在括号）：拖后腿：' + '；'.join(f'{k[0][:4]}/{k[1]} {v:+.1f}({spread[k]:.1f})' for v, k in d[:8]) + '。拉动：' + '；'.join(f'{k[0][:4]}/{k[1]} {v:+.1f}({spread[k]:.1f})' for v, k in d[-5:]))
Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/target_orderings_20261112/DATASET_SCREEN.md').write_text('\n'.join(out) + '\n')
print('\n'.join(out))
