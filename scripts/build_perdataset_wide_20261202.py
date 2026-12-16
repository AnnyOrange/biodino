#!/usr/bin/env python3
"""Wide per-dataset tables in the layout of main11_biodino7b_ld094_ld098_per_dataset.csv (user 2026-12-02):
one row per (family, dataset, fold/budget, metric), one column per model, then n_models_with_score, best_model,
best_score and one rank column per model. Means in the main file; SD files have the same layout.

Inputs (already exported, read-only):
  knn_fewshot_20261202/knn_fewshot_per_dataset.csv, knn_fewshot_summary.csv
  ctc_perdataset_20261130/ctc_perdataset_seed0_per_dataset_20261202.csv
  instseg_official_20261201/instseg_official_long.csv
Outputs (fm18_idtongji/perdataset_wide_20261202/):
  knn_fewshot_per_dataset_wide.csv (+ _sd.csv), ctc_perdataset_seed0_wide.csv, instseg_official_wide.csv (+ _sd.csv)
"""
import csv, statistics as st
from collections import defaultdict
from pathlib import Path

D = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/fm18_idtongji')
OUT = D / 'perdataset_wide_20261202'
MAIN = ['Prov-GigaPath', 'CHIEF', 'MUSK', 'UNI', 'Virchow', 'Cytoself', 'GPFM', 'DeepCellMorpho', 'DINOv3-7B（官方）', 'H-optimus-0', 'GenBio-PathFM']
KEY = {'gigapath': 'Prov-GigaPath', 'chief': 'CHIEF', 'musk': 'MUSK', 'uni': 'UNI', 'virchow': 'Virchow', 'cytoself': 'Cytoself', 'gpfm': 'GPFM',
       'deepcellmorpho': 'DeepCellMorpho', 'dinov3_official_7b_fp8off_ck0': 'DINOv3-7B（官方）', 'hoptimus0': 'H-optimus-0',
       'genbio_pathfm': 'GenBio-PathFM', 'biodino_20tb_lw5_best': 'BioDINO-20TB-L', 'biodino_hplus_zxr_E4880_mt3_lw5weights_ck21471': 'BioDINO-H+ E4880'}
# modality labels copied from the main11 table where the dataset appears there
MOD = {}
for r in csv.DictReader(open(D / 'main11_biodino7b_ld094_ld098_per_dataset.csv', encoding='utf-8-sig')):
    MOD.setdefault(r['dataset'], r['modality'])
H_E = '病理 H&E'
MOD.update({'cellpose': MOD.get('cellpose', '细胞显微'), 'nucls_qc': MOD.get('nucls_qc', H_E), 'bccd': MOD.get('bccd', '细胞显微（血涂片）'),
            'ctc': '细胞显微（时序跟踪）', 'conic': MOD.get('conic', H_E), 'pannuke': MOD.get('pannuke', H_E), 'multimodal_cellseg': '细胞显微（多模态）'})
LOWER = {'mae'}


def write(name, rows, models):
    head = ['family', 'dataset', 'fold_or_stage', 'metric', 'higher_is_better', 'modality'] + models + \
           ['n_models_with_score', 'best_model', 'best_score'] + [f'rank: {m}' for m in models]
    out = []
    for r in rows:
        vals = {m: r['values'].get(m) for m in models}
        have = {m: v for m, v in vals.items() if v is not None}
        hib = r['metric'] not in LOWER
        order = sorted(have, key=lambda m: -have[m] if hib else have[m])
        row = dict(family=r['family'], dataset=r['dataset'], fold_or_stage=r['fold'], metric=r['metric'], higher_is_better=str(hib),
                   modality=MOD.get(r['dataset'], ''), n_models_with_score=len(have),
                   best_model=order[0] if order else '', best_score=f'{have[order[0]]:.4f}' if order else '')
        for m in models:
            row[m] = '' if vals[m] is None else f'{vals[m]:.4f}'
            row[f'rank: {m}'] = order.index(m) + 1 if m in have else ''
        out.append(row)
    with open(OUT / name, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=head); w.writeheader(); w.writerows(out)
    return len(out)


OUT.mkdir(parents=True, exist_ok=True)
# ---- kNN / few-shot (12 models) ------------------------------------------------------------------------------
KF = ['BioDINO-20TB-L'] + MAIN
pd = list(csv.DictReader(open(D / 'knn_fewshot_20261202/knn_fewshot_per_dataset.csv', encoding='utf-8-sig')))
FAM_ORDER = ['分类', '回归', '语义分割', '框检测', '细胞核检测', 'CTC']
PRIMARY = {'分类': ['balanced_accuracy'], '回归': ['r2', 'mae'], '语义分割': ['mDice'], '框检测': ['bbox_ap_50_95'],
           '细胞核检测': ['detection_f1_iou50'], 'CTC': ['TRA', 'SEG', 'DET']}
cells, sds = defaultdict(dict), defaultdict(dict)
for r in pd:
    if r['metric'] not in PRIMARY[r['family']]:
        continue
    meth = 'kNN' if 'kNN' in r['method'] else 'few-shot'
    fold = 'kNN k=20' if meth == 'kNN' else f"few-shot {r['budget']} ({r['budget_unit']}; {r['n_draws']} draw{'s' if r['n_draws'] != '1' else ''})"
    k = (r['family'], meth, int(r['budget'] or 0), r['dataset'], r['metric'], fold)
    cells[k][KEY[r['model']]] = float(r['mean'])
    if r['sd']:
        sds[k][KEY[r['model']]] = float(r['sd'])
keys = sorted(cells, key=lambda k: (FAM_ORDER.index(k[0]), k[1] != 'kNN', k[2], k[4], k[3]))
rows = [dict(family=f'{k[0]} {k[1]}', dataset=k[3], fold=k[5], metric=k[4], values=cells[k]) for k in keys]
sd_rows = [dict(family=f'{k[0]} {k[1]}', dataset=k[3], fold=k[5], metric=k[4] + ' (SD across draws)', values=sds[k]) for k in keys if sds[k]]
# family-average rows from the summary (classification = user's 12 datasets)
for r in csv.DictReader(open(D / 'knn_fewshot_20261202/knn_fewshot_summary.csv', encoding='utf-8-sig')):
    pass
summ = defaultdict(dict); summ_sd = defaultdict(dict)
for r in csv.DictReader(open(D / 'knn_fewshot_20261202/knn_fewshot_summary.csv', encoding='utf-8-sig')):
    meth = 'kNN' if 'kNN' in r['method'] else 'few-shot'
    k = (r['family'], meth, int(r['budget'] or 0), r['metric'], r['n_datasets'])
    summ[k][KEY[r['model']]] = float(r['mean'])
    if r['sd_across_draws']:
        summ_sd[k][KEY[r['model']]] = float(r['sd_across_draws'])
for k in sorted(summ, key=lambda k: (FAM_ORDER.index(k[0]), k[1] != 'kNN', k[2])):
    if int(k[4]) < 2:
        continue
    fold = 'kNN k=20' if k[1] == 'kNN' else f'few-shot {k[2]}'
    rows.append(dict(family=f'{k[0]} {k[1]}', dataset=f'{k[4]} 项等权均值', fold=fold, metric=k[3], values=summ[k]))
    if summ_sd[k]:
        sd_rows.append(dict(family=f'{k[0]} {k[1]}', dataset=f'{k[4]} 项等权均值', fold=fold, metric=k[3] + ' (SD across draws)', values=summ_sd[k]))
n1 = write('knn_fewshot_per_dataset_wide.csv', rows, KF)
n2 = write('knn_fewshot_per_dataset_wide_sd.csv', sd_rows, KF)

# ---- per-dataset CTC, seed0 (13 models) ---------------------------------------------------------------------
CT = ['BioDINO-H+ E4880', 'BioDINO-20TB-L'] + MAIN
ctc = list(csv.DictReader(open(D / 'ctc_perdataset_20261130/ctc_perdataset_seed0_per_dataset_20261202.csv', encoding='utf-8-sig')))
cc = defaultdict(dict)
for r in ctc:
    for m in ('OP_CTB', 'OP_CSB', 'TRA', 'SEG', 'DET'):
        cc[(m, r['dataset'])][KEY[r['model']]] = float(r[m])
rows = []
for m in ('OP_CTB', 'OP_CSB', 'TRA', 'SEG', 'DET'):
    dsets = sorted({d for (mm, d) in cc if mm == m})
    for d in dsets:
        rows.append(dict(family=f'CTC 逐数据集 {m}', dataset=d, fold='seq01 train -> seq02 test, seed0', metric=m, values=cc[(m, d)]))
    full = [d for d in dsets if len(cc[(m, d)]) == len(CT)]
    rows.append(dict(family=f'CTC 逐数据集 {m}', dataset=f'{len(full)} 项等权均值', fold='seed0; datasets with all 13 models', metric=m,
                     values={x: st.mean(cc[(m, d)][x] for d in full) for x in CT}))
n3 = write('ctc_perdataset_seed0_wide.csv', rows, CT)

# ---- instance segmentation (12 models, 5 seeds) -------------------------------------------------------------
IS = ['BioDINO-H+ E4880', 'BioDINO-20TB-L'] + [m for m in MAIN if m != 'DINOv3-7B（官方）']
HEAD = [('cellpose', ['cellpose'], ['CellposeStyleAP50', 'CellposeStyleAP', 'AJI']), ('tissuenet', ['tissuenet'], ['F1@0.5', 'AJI']),
        ('livecell', ['livecell'], ['COCO_mask_AP', 'COCO_mask_AP50', 'AJI']), ('monuseg', ['monuseg'], ['AJI', 'bPQ']),
        ('pannuke', ['pannuke_f1', 'pannuke_f2', 'pannuke_f3'], ['mPQ_pannuke_official', 'bPQ']),
        ('conic', ['conic'], ['mPQ+', 'R2_counts_multiclass']), ('multimodal_cellseg', ['multimodal_cellseg'], ['F1@0.5', 'F1@0.5_median'])]
v = defaultdict(dict)
for r in csv.DictReader(open(D / 'instseg_official_20261201/instseg_official_long.csv')):
    v[(r['model'], r['cell'], r['metric'])][int(r['seed'])] = float(r['value'])
rows, sd_rows = [], []
for ds, cells_, mets in HEAD:
    for met in mets:
        mean_, sd_ = {}, {}
        for mk, name in KEY.items():
            if name not in IS:
                continue
            per = [v.get((mk, c, met), {}) for c in cells_]
            seeds = set.intersection(*[set(p) for p in per]) if all(per) else set()
            if len(seeds) == 5:
                vals = [st.mean(p[s] for p in per) * 100 for s in sorted(seeds)]
                mean_[name], sd_[name] = st.mean(vals), st.stdev(vals)
        fold = 'official split; 5 seeds' + ('; mean of 3 official folds' if ds == 'pannuke' else '')
        rows.append(dict(family='实例分割（官方）', dataset=ds, fold=fold, metric=met, values=mean_))
        sd_rows.append(dict(family='实例分割（官方）', dataset=ds, fold=fold, metric=met + ' (SD across seeds)', values=sd_))
n4 = write('instseg_official_wide.csv', rows, IS)
n5 = write('instseg_official_wide_sd.csv', sd_rows, IS)
print(f'knn/fewshot {n1} rows (+{n2} SD), CTC {n3} rows, instseg {n4} rows (+{n5} SD) -> {OUT}')
