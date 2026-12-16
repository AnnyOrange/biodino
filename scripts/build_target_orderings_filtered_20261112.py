#!/usr/bin/env python3
"""Target orderings with (a) an outcome-independent dataset filter and (b) dataset-bootstrap probabilities.  EXPLORATORY.
Filter rule (decided from the imaging modality, NOT from scores): the 20TB training data are microscopy only (fluorescence, brightfield, H&E,
EM, light-sheet, phase); MedMNIST sets from other modalities are removed: chestmnist, pneumoniamnist (X-ray), organa/c/smnist (CT),
octmnist (OCT), retinamnist (fundus), dermamnist (dermoscopy), breastmnist (ultrasound).  Everything else of the common set stays.
Bootstrap: datasets are resampled with replacement inside each family (2000x), family means then equal-weighted; P(later > earlier).
"""
import importlib.util, statistics, random, time
from pathlib import Path
spec = importlib.util.spec_from_file_location('so', '/mnt/huawei_deepcad/dinov3/scripts/scale_order_analysis_20261110.py')
so = importlib.util.module_from_spec(spec); spec.loader.exec_module(so)
M, Q, S = so.MAIN, so.QI, so.SUX
NONMICRO = {'chestmnist', 'pneumoniamnist', 'organamnist', 'organcmnist', 'organsmnist', 'octmnist', 'retinamnist', 'dermamnist', 'breastmnist'}
P = {
 '1PB ck487': Q.parent/'results'/'x' if False else M/'biodino_1pb_ck487', '1PB ck19519': Q/'biodino_1pb_late_ck19519', '100TB ck19499': Q/'biodino_100tb_late_ck19499',
 '1TB ck25999 (DDP线)': S/'biodino_1tb_cont_full_ck25999', '1TB ck15374': Q/'biodino_1tb_l_rerun_ck15374',
 '5TB ck26351': M/'biodino_5tb_l', '5TB +cls ck35623': S/'biodino_5tb_clsw3_ck35623',
 'L20 ck47823 纯SSL': M/'biodino_20tb_nogram_best', 'L20 ck74663 纯SSL': M/'biodino_20tb_l', 'L20 ck77103 纯cooldown': M/'biodino_20tb_cooldown_best', 'L20 ck79543 lw5': M/'biodino_20tb_lw5_best',
 'S+ ck22935': Q/'biodino_20tb_splus_main_ck22935', 'B ck22935': Q/'biodino_20tb_b_main_ck22935',
 'H+ ck19519 纯SSL': S/'biodino_20tb_hplus_ck19519', 'H+ C ck20687 (CLS蒸馏)': S/'biodino_hplus_hxw_C_cls_official_hplus_hoptimus0_ck20687',
 'H+ D ck18639 (lw5,官方H+教师)': Q/'biodino_hplus_zxr_D_lw5_cooldown_official_hplus_ck18639', 'H+ E ck18639 (3教师)': Q/'biodino_hplus_zxr_E_mt3_lw5weights_ck18639'}
CHAINS = {
 '规模-纯SSL (1TB用DDP线)': ['1PB ck19519', '100TB ck19499', '1TB ck25999 (DDP线)', '5TB ck26351', 'L20 ck74663 纯SSL'],
 '规模-最好点 (1TB用DDP线)': ['1PB ck487', '100TB ck19499', '1TB ck25999 (DDP线)', '5TB +cls ck35623', 'L20 ck79543 lw5'],
 '规模-1TB用原始15374': ['1PB ck19519', '100TB ck19499', '1TB ck15374', '5TB ck26351', 'L20 ck74663 纯SSL'],
 '尺寸-L纯SSL 74663': ['S+ ck22935', 'B ck22935', 'L20 ck74663 纯SSL', 'H+ ck19519 纯SSL'],
 '尺寸-L纯SSL 47823': ['S+ ck22935', 'B ck22935', 'L20 ck47823 纯SSL', 'H+ ck19519 纯SSL'],
 '尺寸-L纯SSL 47823 / H+ E': ['S+ ck22935', 'B ck22935', 'L20 ck47823 纯SSL', 'H+ E ck18639 (3教师)'],
 '尺寸-L纯SSL 74663 / H+ E': ['S+ ck22935', 'B ck22935', 'L20 ck74663 纯SSL', 'H+ E ck18639 (3教师)'],
 '尺寸-L lw5 / H+ E': ['S+ ck22935', 'B ck22935', 'L20 ck79543 lw5', 'H+ E ck18639 (3教师)']}
random.seed(0)
lines = ['# 目标顺序（模态筛选 + 数据集 bootstrap），2026-11-12，探索性\n',
         '筛选规则**由成像模态决定，与分数无关**：去掉 chestmnist、pneumoniamnist（X 光）、organa/c/smnist（CT）、octmnist（OCT）、retinamnist（眼底）、dermamnist（皮肤镜）、breastmnist（超声）。六类等权，seed0 单次。P = 数据集重采样 2000 次后“后者高于前者”的比例。\n']
for budget in (20, 50):
    cells = {k: so.cells(p, budget) for k, p in P.items()}
    used = {k for ch in CHAINS.values() for k in ch}
    common_all = {f: sorted(set.intersection(*[{d for (ff, d) in cells[k] if ff == f} for k in used])) for f in so.FAMS}
    for tag, drop in (('全部共同数据集', set()), ('去掉非显微模态', NONMICRO)):
        common = {f: [d for d in common_all[f] if d not in drop] for f in so.FAMS}
        lines.append(f'\n## 分割 E{budget} · {tag}（' + ', '.join(f'{f[:4]}={len(common[f])}' for f in so.FAMS) + '）\n')
        def fam_means(k, idx=None):
            return {f: statistics.mean(cells[k][f, d] for d in (common[f] if idx is None else idx[f])) for f in so.FAMS}
        for cname, ch in CHAINS.items():
            lines.append(f'\n**{cname}**\n'); lines.append('| 模型 | 六类均分 | 相邻差 | P(后>前) |'); lines.append('|---|---:|---:|---:|')
            prev = None
            for k in ch:
                sc = statistics.mean(fam_means(k).values())
                if prev is None: lines.append(f'| {k} | {sc:.2f} | | |')
                else:
                    wins = 0; B = 2000
                    for _ in range(B):
                        idx = {f: [random.choice(common[f]) for _ in common[f]] for f in so.FAMS}
                        wins += statistics.mean(fam_means(k, idx).values()) > statistics.mean(fam_means(prev, idx).values())
                    lines.append(f'| {k} | {sc:.2f} | {sc - prev_sc:+.2f} | {wins / B:.2f} |')
                prev, prev_sc = k, sc
Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/target_orderings_20261112/TARGET_ORDERINGS_filtered.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
