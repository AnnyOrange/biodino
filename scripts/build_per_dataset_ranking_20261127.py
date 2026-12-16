#!/usr/bin/env python3
"""Per-dataset ranking lists from fm26_7b_per_dataset_wide.csv: every dataset cell, every model, sorted by score.
Outputs fm26_7b_per_dataset_ranked.csv (long: one row per dataset x model, with rank) and
fm26_7b_per_dataset_ranked_wide.csv (one row per dataset: rank1..rankN as 'model score')."""
import csv, json
from pathlib import Path
D = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/fm18_idtongji/fm18_nature6_dinov3_20261126')
rows = list(csv.DictReader(open(D / 'fm26_7b_per_dataset_wide.csv', encoding='utf-8-sig')))
meta = ['family', 'dataset', 'fold_or_stage', 'metric', 'higher_is_better', 'modality']
tail = {'FM26_n', 'FM26_best_model', 'FM26_best', 'FM26_median', 'ld094_rank_vs_FM26', 'ld098_rank_vs_FM26', 'ld094_beats_FM26_best', 'ld098_beats_FM26_best'}
models = [c for c in rows[0] if c not in meta and c not in tail]
main = {x['display'] for x in json.load(open(D / 'main_figure_models.json'))['main_figure']} | {x['model'] for x in json.load(open(D / 'main_figure_models.json'))['main_figure']}
alias = {'Prov-GigaPath': 'gigapath', 'CHIEF (CTransPath)': 'chief', 'MUSK': 'musk', 'UNI': 'uni', 'Virchow': 'virchow', 'Cytoself': 'cytoself', 'GPFM': 'gpfm',
         'DeepCellMorpho (DINOv2 ViT-B/16)': 'deepcellmorpho', 'H-optimus-0': 'hoptimus0', 'GenBio-PathFM': 'genbio_pathfm'}
in_main = lambda name: name.startswith('BioDINO') or name in main or name == 'DINOv3-7B (官方)'
long_rows, wide_rows, maxn = [], [], 0
for r in rows:
    hib = r['higher_is_better'] == 'True'
    vals = sorted(((m, float(r[m])) for m in models if r[m] != ''), key=lambda t: -t[1] if hib else t[1])
    maxn = max(maxn, len(vals))
    for i, (m, v) in enumerate(vals, 1):
        rank = 1 + sum((x > v) if hib else (x < v) for _, x in vals)  # ties share a rank
        grp = 'BioDINO-7B' if m.startswith('BioDINO') else ('官方 DINOv3' if m.startswith('DINOv3') else 'FM26')
        long_rows.append({**{k: r[k] for k in meta}, 'rank': rank, 'n_models': len(vals), 'model': m, 'group': grp,
                          'in_main_figure': in_main(m), 'score': f'{v:.4f}'})
    wide_rows.append([r[k] for k in meta] + [len(vals)] + [f'{m} {v:.2f}' for m, v in vals])
with open(D / 'fm26_7b_per_dataset_ranked.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(long_rows[0])); w.writeheader(); w.writerows(long_rows)
with open(D / 'fm26_7b_per_dataset_ranked_wide.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(meta + ['n_models'] + [f'rank{i}' for i in range(1, maxn + 1)]); w.writerows(wide_rows)
print(len(rows), 'dataset cells;', len(long_rows), 'ranked rows; max models per cell', maxn)
