#!/usr/bin/env python3
"""Master list (2026-11-12): (1) 20TB pure-SSL S+/B/L/H+ (+7B), (2) L at 1/5/20/100/1000TB, (3) distillation / cls methods for L, H+, 7B.
Our protocol blocks use ONE common dataset set (every kept row has every dataset, seed0, six families equal weight). The 7B block is the
collaborator's protocol (different regression metric, seed0-only for seeded tasks) and is bridged on the five comparable families.  EXPLORATORY.
"""
import csv, importlib.util, statistics, time
from pathlib import Path
spec = importlib.util.spec_from_file_location('so', '/mnt/huawei_deepcad/dinov3/scripts/scale_order_analysis_20261110.py')
so = importlib.util.module_from_spec(spec); spec.loader.exec_module(so)
M, Q, S = so.MAIN, so.QI, so.SUX
REP = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924'); OUT = REP / 'master_summary_20261112'
H = 'biodino_hplus_hxw_'; Z = 'biodino_hplus_zxr_'
# (section, label, scale/size, method, path)
ROWS = [
 # ---- 1. 20TB pure SSL, by model size
 ('1', 'S+ ck22935', '20TB·S+', '纯SSL(官方S+初始化,lr1e-4)', Q/'biodino_20tb_splus_main_ck22935'),
 ('1', 'S+ ck19031', '20TB·S+', '纯SSL', Q/'biodino_20tb_splus_main_ck19031'),
 ('1', 'B ck22935', '20TB·B', '纯SSL', Q/'biodino_20tb_b_main_ck22935'),
 ('1', 'B ck19031', '20TB·B', '纯SSL', Q/'biodino_20tb_b_main_ck19031'),
 ('1', 'L ck47823', '20TB·L', '纯SSL(无GRAM)', M/'biodino_20tb_nogram_best'),
 ('1', 'L ck74663', '20TB·L', '纯SSL(无GRAM,不退火)', M/'biodino_20tb_l'),
 ('1', 'H+ ck16591 (分叉起点)', '20TB·H+', '纯SSL(lr1e-4)', S/'biodino_20tb_hplus_ck16591'),
 ('1', 'H+ ck19519 (纯SSL最好点)', '20TB·H+', '纯SSL', S/'biodino_20tb_hplus_ck19519'),
 ('1', '官方 DINOv3 7B (原始权重,未训练,fp8关)', '官方7B', '无(官方预训练)', S/'dinov3_official_7b_fp8off_ck0'),  # fp8-on ck0 results are void (2026-11-16)
 ('1', '官方 DINOv3 L / H+ (起点,未训练)', '官方', '无', None),
 # ---- 2. L by data scale
 ('2', '1PB ck487 (seed0, 早期最好)', '1PB', '纯SSL', M/'biodino_1pb_ck487'),
 ('2', '1PB seed1 ck4999', '1PB', '纯SSL', M/'biodino_1pb_seed1_ck4999'),
 ('2', '1PB seed2 ck3499', '1PB', '纯SSL', M/'biodino_1pb_seed2_ck3499'),
 ('2', '1PB ck19519 (晚期, seed0)', '1PB', '纯SSL', Q/'biodino_1pb_late_ck19519'),
 ('2', '100TB seed0 ck7999', '100TB', '纯SSL', M/'biodino_100tb_ck7999'),
 ('2', '100TB seed1 ck7999', '100TB', '纯SSL', M/'biodino_100tb_seed1_ck7999'),
 ('2', '100TB seed1 ck3999', '100TB', '纯SSL', Q/'biodino_100tb_seed1_ck3999'),
 ('2', '100TB seed3 ck5999', '100TB', '纯SSL', M/'biodino_100tb_seed3_ck5999'),
 ('2', '100TB seed3 ck3999', '100TB', '纯SSL', Q/'biodino_100tb_seed3_ck3999'),
 ('2', '100TB ck19499 (晚期, seed0)', '100TB', '纯SSL', Q/'biodino_100tb_late_ck19499'),
 ('2', '1TB ck15374 (原始点)', '1TB', '纯SSL(完整退火)', M/'biodino_1tb_l'),
 ('2', '1TB ck15374 (重测)', '1TB', '纯SSL', Q/'biodino_1tb_l_rerun_ck15374'),
 ('2', '1TB ck25999 (DDP续训线,有bf16混淆)', '1TB', '纯SSL续训', S/'biodino_1tb_cont_full_ck25999'),
 ('2', '5TB ck26351', '5TB', '纯SSL', M/'biodino_5tb_l'),
 ('2', '5TB ck35623 (+cls分支)', '5TB', 'CLS蒸馏(+cls分支)', S/'biodino_5tb_clsw3_ck35623'),
 ('2', '20TB ck47823', '20TB', '纯SSL', M/'biodino_20tb_nogram_best'),
 ('2', '20TB ck74663', '20TB', '纯SSL', M/'biodino_20tb_l'),
 ('2', '20TB ck77103 (纯cooldown 4880)', '20TB', '纯cooldown,无蒸馏', M/'biodino_20tb_cooldown_best'),
 ('2', '20TB ck79543 (lw5)', '20TB', 'lw5:官方L教师 CLS+patch,权重5,cooldown 4880', M/'biodino_20tb_lw5_best'),
 # ---- 3. methods
 ('3L', 'L lw5 ck79543', '20TB·L', 'lw5:官方L教师 CLS+patch,权重5,cooldown 4880', M/'biodino_20tb_lw5_best'),
 ('3L', 'L lw2 ck76615', '20TB·L', 'lw2:权重2,cooldown 4880', M/'biodino_20tb_lw2_best'),
 ('3L', 'L lw5 early ck50263', '20TB·L', 'lw5 从47823分叉,cooldown 4880', M/'biodino_20tb_early_lw5_best'),
 ('3L', 'L selfread ck77591', '20TB·L', '自读出蒸馏(权重1),cooldown 4880', M/'biodino_20tb_selfread_best'),
 ('3L', 'L 纯cooldown ck77103', '20TB·L', '无蒸馏,cooldown 4880', M/'biodino_20tb_cooldown_best'),
 ('3L', 'L scv ck77103', '20TB·L', 'scv(p0.5),cooldown 4880,无蒸馏', M/'biodino_20tb_scv_best'),
 ('3L', 'L domain-routing ck52703', '20TB·L', '领域路由+蒸馏(权重5),cooldown 19520', M/'biodino_20tb_domain_best'),
 ('3L', 'L residual ck50263', '20TB·L', 'bio residual 互补(目录名)', M/'biodino_20tb_residual_best'),
 ('3L', 'L rebalanced ck79543', '20TB·L', '数据重配比(目录名)', M/'biodino_20tb_rebalanced_best'),
 ('3L', 'L fixed_cls ck40015', '20TB·L', 'Adaptive v2 固定锚 cls', M/'biodino_20tb_fixed_cls_best'),
 ('3L', 'L slow_cls ck69295', '20TB·L', 'Adaptive v2 慢锚 cls', M/'biodino_20tb_slow_cls_best'),
 ('3L', 'L resampling ck40015', '20TB·L', '重采样(目录名)', M/'biodino_20tb_resampling_best'),
 ('3L', '5TB +cls ck35623', '5TB·L', 'CLS蒸馏(+cls分支)', S/'biodino_5tb_clsw3_ck35623'),
 ('3H', 'H+ 纯SSL ck19519', '20TB·H+', '纯SSL', S/'biodino_20tb_hplus_ck19519'),
 ('3H', 'H+ A ck18639', '20TB·H+', 'CLS蒸馏(官方H+),恒定LR,2048步', S/(H+'A_cls_official_hplus_ck18639')),
 ('3H', 'H+ C ck18639', '20TB·H+', 'CLS蒸馏(官方H+ + H-optimus-0),恒定LR', S/(H+'C_cls_official_hplus_hoptimus0_ck18639')),
 ('3H', 'H+ C ck19663', '20TB·H+', '同上,续训', S/(H+'C_cls_official_hplus_hoptimus0_ck19663')),
 ('3H', 'H+ C ck20687', '20TB·H+', '同上,续训', S/(H+'C_cls_official_hplus_hoptimus0_ck20687')),
 ('3H', 'H+ C ck21711', '20TB·H+', '同上,续训', S/(H+'C_cls_official_hplus_hoptimus0_ck21711')),
 ('3H', 'H+ D ck18639', '20TB·H+', 'lw5配方:官方H+教师 CLS+patch,cooldown 2048', Q/(Z+'D_lw5_cooldown_official_hplus_ck18639')),
 ('3H', 'H+ E ck18639', '20TB·H+', '三教师(官方H+/H-optimus-0/GenBio) lw5平衡,cooldown 2048', Q/(Z+'E_mt3_lw5weights_ck18639')),
 ('3H', 'H+ F ck18639', '20TB·H+', '三教师 PHI-S平衡(权重5),cooldown 2048', Q/(Z+'F_mt3_phis_ck18639')),
 ('3H', 'H+ E4880 ck21471', '20TB·H+', '三教师 lw5平衡,从16591 cooldown 4880(终点)', Q/(Z+'E4880_mt3_lw5weights_ck21471')),
 ('3H', 'H+ F4880 ck21471', '20TB·H+', '三教师 PHI-S(权重0.6),从16591 cooldown 4880(终点)', Q/(Z+'F4880_mt3_phis_w0p6_ck21471')),
]
def fmt(x): return f'{x:.2f}'
cells20 = {}; cells50 = {}
for sec, lab, sc, me, p in ROWS:
    if p is None or not Path(p).exists(): continue
    cells20[(sec, lab)] = so.cells(p, 20); cells50[(sec, lab)] = so.cells(p, 50)
def kept(c):
    cnt = {f: sum(1 for (ff, _) in c if ff == f) for f in so.FAMS}
    return cnt
best = {f: max(kept(c)[f] for c in cells20.values()) for f in so.FAMS}
full = {k for k, c in cells20.items() if all(kept(c)[f] >= 0.9 * best[f] for f in so.FAMS)}
common = {f: sorted(set.intersection(*[{d for (ff, d) in cells20[k] if ff == f} for k in full])) for f in so.FAMS}
lines = ['# 总表：20TB 纯 SSL 各尺寸 · L 的数据规模 · 各种蒸馏/CLS 方法（L、H+、7B）\n',
         f'生成 {time.strftime("%F %T", time.gmtime())} UTC。**探索性、事后选点；下游 seed0 单次；六类等权（分类/回归/检索/聚类/分割/检测代理）。**',
         '本表“我们的协议”部分所有行使用同一套共同数据集：' + '；'.join(f'{f[:4]} {len(common[f])}个' for f in so.FAMS) + '（只有每个模型都有分数的数据集；缺格的行不计入均分，只列出）。',
         '不含 CTC / NuCLS / OOD / RSNA。外部 FM 与 20TB L 的分割/聚类/检测来自 5 个 seed 的均值，H+ 各分支和新测的点是 seed0 单次。\n']
csvrows = []
def table(sec, title, note=''):
    lines.append(f'\n## {title}\n'); 
    if note: lines.append(note + '\n')
    lines.append('| 模型/点 | 规模·尺寸 | 方法 | E20 均分 | E50 均分 | 分类 | 回归 | 检索 | 聚类 | 分割E20 | 检测 |'); lines.append('|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    partial = []
    for s_, lab, sc, me, p in ROWS:
        if s_ != sec: continue
        k = (s_, lab)
        if k not in cells20:
            partial.append(f'{lab}（无本协议数据）'); continue
        if k not in full:
            partial.append(f"{lab}（数据不全：" + ','.join(f'{f[:3]}{kept(cells20[k])[f]}/{best[f]}' for f in so.FAMS) + '）'); continue
        fam20 = {f: statistics.mean(cells20[k][f, d] for d in common[f]) for f in so.FAMS}
        e50 = {f: statistics.mean((cells50[k][f, d] if f == 'segmentation' else cells20[k][f, d]) for d in (common[f] if f != 'segmentation' else [x for x in common[f] if (f, x) in cells50[k]])) for f in so.FAMS}
        s20, s50 = statistics.mean(fam20.values()), statistics.mean(e50.values())
        lines.append(f'| {lab} | {sc} | {me} | {s20:.2f} | {s50:.2f} | ' + ' | '.join(f'{fam20[f]:.1f}' for f in so.FAMS) + ' |')
        csvrows.append([sec, lab, sc, me, f'{s20:.4f}', f'{s50:.4f}'] + [f'{fam20[f]:.3f}' for f in so.FAMS])
    if partial: lines.append('\n未计入：' + '；'.join(partial))
table('1', '一、20TB 纯 SSL：S+ / B / L / H+（+官方 7B 起点）', '7B 的 20TB 纯 SSL 续训与蒸馏（合作方）见第四节。官方 7B 为 fp8 关闭后的重测；此前 fp8 开启的结果作废。')
table('2', '二、L 的数据规模：1PB（=1000TB）/ 100TB / 1TB / 5TB / 20TB')
table('3L', '三·A、20TB L 的各种蒸馏 / CLS / 其它方法（均为同一 L 主干上的分支）')
table('3H', '三·B、H+ 的各种方法（均从 16591 或同一 H+ 主干分叉，20TB）')
(OUT / 'MASTER_SUMMARY_part1.md').write_text('\n'.join(lines) + '\n')
with (OUT / 'master_scores_our_protocol.csv').open('w', newline='') as f:
    w = csv.writer(f); w.writerow(['section', 'label', 'scale_or_size', 'method', 'E20', 'E50'] + so.FAMS); w.writerows(csvrows)
print('\n'.join(lines))
