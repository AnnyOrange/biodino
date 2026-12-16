#!/usr/bin/env python3
"""Per-dataset CTC tables (official-style offline protocol: train seq01 -> test seq02 of each dataset).
Input: fm18_idtongji/ctc_perdataset_20261130/ctc_perdataset_long.csv. Means are over downstream seeds; the macro
average is over the datasets every model has (reported with the count)."""
import csv, json, statistics, collections
from pathlib import Path
D = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/fm18_idtongji/ctc_perdataset_20261130')
NAME = {'biodino_20tb_lw5_best': 'BioDINO-20TB-L', 'biodino_hplus_zxr_E4880_mt3_lw5weights_ck21471': 'BioDINO-H+ E4880',
        'dinov3_official_7b_fp8off_ck0': 'DINOv3-7B（官方）', 'gigapath': 'Prov-GigaPath', 'chief': 'CHIEF', 'musk': 'MUSK', 'uni': 'UNI',
        'virchow': 'Virchow', 'cytoself': 'Cytoself', 'gpfm': 'GPFM', 'deepcellmorpho': 'DeepCellMorpho', 'hoptimus0': 'H-optimus-0', 'genbio_pathfm': 'GenBio-PathFM'}
BIO = ['biodino_20tb_lw5_best', 'biodino_hplus_zxr_E4880_mt3_lw5weights_ck21471']
rows = list(csv.DictReader(open(D / 'ctc_perdataset_long.csv')))
agg = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    for k in ('DET', 'SEG', 'TRA', 'OP_CTB', 'OP_CSB'): agg[(r['model'], r['dataset'])][k].append(100 * float(r[k]))
models = [m for m in NAME if any(k[0] == m for k in agg)]
datasets = sorted({k[1] for k in agg})
common = [d for d in datasets if all((m, d) in agg for m in models)]
summ = {}
for m in models:
    summ[m] = {k: statistics.mean(statistics.mean(agg[(m, d)][k]) for d in common) for k in ('DET', 'SEG', 'TRA', 'OP_CTB', 'OP_CSB')}
    summ[m]['seeds'] = sorted({len(agg[(m, d)]['TRA']) for d in common})
rank = lambda k, m: 1 + sum(summ[o][k] > summ[m][k] for o in models)
md = ['# CTC 按数据集评测（官方离线做法：每个数据集序列 01 训练 → 序列 02 测试）', '',
      f'- 主干冻结；DINOHoVerNet 头（50 epoch、AdamW 1e-3、batch 8）、后处理与确定性 linker 与原 CTC 协议相同；指标用官方 py-ctcmetrics（commit 59481c4）。OP_CTB = (SEG+TRA)/2，OP_CSB = (SEG+DET)/2。',
      f'- 平均范围：{len(common)}/20 个所有模型都已完成的数据集' + ('' if len(common) == 20 else f'（未齐：{", ".join(d for d in datasets if d not in common) or "—"}；尚未出结果的数据集不计入）') + '。下游 seed 数见表。',
      '- 这是在公开序列上的离线复现，不是官方挑战赛（挑战序列标注不公开）的成绩。', '',
      '## 汇总（数据集等权平均，×100；括号为名次）', '', '| 模型 | seed 数 | OP_CTB | OP_CSB | TRA | SEG | DET |', '|---|---|---|---|---|---|---|']
for m in sorted(models, key=lambda m: -summ[m]['OP_CTB']):
    s = summ[m]; nm = f'**{NAME[m]}**' if m in BIO else NAME[m]
    md.append(f"| {nm} | {'/'.join(map(str, s['seeds']))} | " + ' | '.join(f"{s[k]:.1f} ({rank(k, m)})" for k in ('OP_CTB', 'OP_CSB', 'TRA', 'SEG', 'DET')) + ' |')
md += ['', '## 逐数据集 OP_CTB（×100）', '', '| 数据集 | ' + ' | '.join(NAME[m] for m in models) + ' | 最好 |', '|---|' + '---|' * (len(models) + 1)]
for d in datasets:
    v = {m: statistics.mean(agg[(m, d)]['OP_CTB']) for m in models if (m, d) in agg}
    best = max(v, key=v.get) if v else None
    md.append(f'| {d} | ' + ' | '.join((f'**{v[m]:.1f}**' if m == best else f'{v[m]:.1f}') if m in v else '—' for m in models) + f" | {NAME.get(best, '—')} |")
(D / 'CTC_PERDATASET.md').write_text('\n'.join(md) + '\n')
with open(D / 'ctc_perdataset_summary.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.writer(fh); w.writerow(['model', 'display', 'n_datasets', 'seeds', 'OP_CTB', 'OP_CSB', 'TRA', 'SEG', 'DET'])
    for m in models: w.writerow([m, NAME[m], len(common), '/'.join(map(str, summ[m]['seeds']))] + [f"{summ[m][k]:.4f}" for k in ('OP_CTB', 'OP_CSB', 'TRA', 'SEG', 'DET')])
fm_best = max(summ[m]['OP_CTB'] for m in models if m not in BIO)
good = any(rank('OP_CTB', b) <= 3 or summ[b]['OP_CTB'] > fm_best for b in BIO if b in summ)
json.dump({'common_datasets': len(common), 'bio_good': good, 'fm_best_OP_CTB': fm_best, 'bio': {b: dict(OP_CTB=summ[b]['OP_CTB'], rank=rank('OP_CTB', b)) for b in BIO if b in summ}},
          open(D / 'decision.json', 'w'), indent=1)
print('\n'.join(md[:12 + len(models)])); print('BIO_GOOD', good)
