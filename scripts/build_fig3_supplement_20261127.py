#!/usr/bin/env python3
"""Fig3 supplementary tasks (BBBC041 box AP, RSNA bone age MAE, NuCLS fold2-5) for FM26 + BioDINO-7B ld094/ld098.
Sources: paper_results.csv (FM18; UNI excluded until its post-loader-fix rerun lands), fig3_supplement_suxin_results.csv
(fetched from suxin: DINOv3-7B, UNI rerun and the 7 new FMs as they finish), collab_fig3_new_long.csv (BioDINO-7B, seed0)."""
import csv, json, statistics, collections
from pathlib import Path
M = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924'); D = M / 'fm18_idtongji/fm18_nature6_dinov3_20261126'
FM26 = json.load(open(D / 'fm26_models.json'))['models']; BIO = {'e4880ld094_26383': 'BioDINO-7B ld094 E4880', 'E4880_26383': 'BioDINO-7B ld098 E4880'}
CELLS = [('bbbc041', 'bbox_ap_50_95', 'BBBC041 疟原虫框检测 AP50:95', True), ('xray_bone', 'mae', 'RSNA 骨龄 MAE（月，越低越好）', False),
         ('nucls_qc', 'bbox_ap_50_95', 'NuCLS 细胞核检测 AP50:95（fold2–5 均值）', True), ('nucls_qc', 'detection_f1_iou50', 'NuCLS F1@IoU50（fold2–5 均值）', True),
         ('nucls_qc', 'matched_mask_dice_pooled', 'NuCLS 匹配掩膜 Dice（fold2–5 均值）', True)]
val = collections.defaultdict(dict); seeds = {}
suxin = list(csv.DictReader(open(D / 'fig3_supplement_suxin_results.csv')))
sux_models = {r['model'] for r in suxin}
for r in csv.DictReader(open(M / 'paper_results.csv')):
    if r['model'] in FM26 and r['model'] != 'uni' and r['model'] not in sux_models and r['value'] and r['domain'] == 'ID' or (r['model'] in FM26 and r['model'] not in sux_models and r['model'] != 'uni' and r['dataset'] in ('bbbc041', 'xray_bone') and r['value']):
        for ds, met, *_ in CELLS:
            if r['dataset'] == ds and r['metric'] == met: val[(ds, met)].setdefault(r['model'], {})[r['fold']] = float(r['value']); seeds[(ds, r['model'])] = '确定性（单次）' if ds == 'xray_bone' else '5 (seed0-4)'
agg = collections.defaultdict(lambda: collections.defaultdict(list))
for r in suxin:
    agg[(r['dataset'], r['metric'], r['model'])][r['fold']].append(float(r['value']))
for (ds, met, m), folds in agg.items():
    val[(ds, met)][m] = {f: statistics.mean(v) for f, v in folds.items()}
    seeds[(ds, m)] = f"{min(len(v) for v in folds.values())} 个 seed" if ds != 'xray_bone' else '确定性（单次）'
for r in csv.DictReader(open(M / 'collab_7b_fig3_fig4_e4880_20261126/collab_fig3_new_long.csv')):
    for ds, met, *_ in CELLS:
        if r['dataset'] == ds and r['metric'] == met: val[(ds, met)].setdefault(r['point'], {})[r['fold']] = float(r['value']); seeds[(ds, r['point'])] = '确定性（单次）' if ds == 'xray_bone' else '1 (seed0)'
def score(ds, met, m):
    d = val[(ds, met)].get(m)
    if not d: return None
    if ds == 'nucls_qc':
        return statistics.mean(d[f] for f in ('2', '3', '4', '5')) * 100 if all(f in d for f in ('2', '3', '4', '5')) else None
    v = next(iter(d.values())); return v if met == 'mae' else 100 * v
models = list(BIO) + FM26
out = D / 'fig3_supplement_bbbc041_boneage_nucls.csv'
with open(out, 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.writer(fh); w.writerow(['dataset', 'metric', 'label', 'higher_is_better', 'model', 'display', 'downstream_seeds', 'score', 'rank', 'n_models'])
    md = ['# Fig3 补充任务：BBBC041 / RSNA 骨龄 / NuCLS', '', '- FM18（UNI 除外，旧加载错误的结果作废，重跑中）为 5 seed 均值；DINOv3-7B、UNI 重跑与 7 个新模型取自 suxin；BioDINO-7B 为合作方 2026-11-26 交付的 seed0。NuCLS 为 fold2–5 的均值。空格表示尚未跑完。', '']
    for ds, met, label, hib in CELLS:
        sc = {m: score(ds, met, m) for m in models}; sc = {m: v for m, v in sc.items() if v is not None}
        order = sorted(sc, key=lambda m: -sc[m] if hib else sc[m])
        md += [f'## {label}', '', '| 名次 | 模型 | 分数 | 下游 seed |', '|---|---|---|---|']
        for m in order:
            rk = 1 + sum((v > sc[m]) if hib else (v < sc[m]) for v in sc.values())
            disp = BIO.get(m, {'dinov3_official_7b_fp8off_ck0': 'DINOv3-7B（官方）'}.get(m, m))
            w.writerow([ds, met, label, hib, m, disp, seeds.get((ds, m), ''), f'{sc[m]:.4f}', rk, len(sc)])
            md.append(f"| {rk} | {'**' + disp + '**' if m in BIO else disp} | {sc[m]:.2f} | {seeds.get((ds, m), '')} |")
        missing = [m for m in FM26 if m not in sc]
        md += ['', f"未出结果：{', '.join(missing) if missing else '无'}", '']
(D / 'FIG3_SUPPLEMENT.md').write_text('\n'.join(md) + '\n'); print('\n'.join(md))
