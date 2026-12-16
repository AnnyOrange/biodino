#!/usr/bin/env python3
"""Export the suxin kNN / few-shot campaign (fewshot_knn_suxin_20261130, 12 models) to CSV (user 2026-12-02).

Outputs in fm18_idtongji/knn_fewshot_20261202/:
  knn_fewshot_per_dataset.csv  one row per model x dataset x method x budget x metric: mean, SD over repeated draws,
                               n_draws and every draw value (trial_seed0..4).
  knn_fewshot_summary.csv      dataset-averaged score per task family x method x budget x model, SD across draws
                               (paired draws: identical support sets for all models), rank. Classification summary uses
                               the user's 12 datasets (no CHAMMI-CP task2/3); per-dataset file keeps all 14.
"""
import csv, glob, json, statistics as st
from collections import defaultdict
from pathlib import Path

R = Path('/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/fewshot_knn_suxin_20261130/results')
OUT = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/fm18_idtongji/knn_fewshot_20261202')
NAME = {'biodino_20tb_lw5_best': 'BioDINO-20TB-L', 'dinov3_official_7b_fp8off_ck0': 'DINOv3-7B（官方）', 'genbio_pathfm': 'GenBio-PathFM',
        'hoptimus0': 'H-optimus-0', 'gpfm': 'GPFM', 'gigapath': 'Prov-GigaPath', 'uni': 'UNI', 'deepcellmorpho': 'DeepCellMorpho',
        'musk': 'MUSK', 'virchow': 'Virchow', 'cytoself': 'Cytoself', 'chief': 'CHIEF'}
CLS12 = ['bbbc048-cellcycle', 'bloodmnist', 'breastmnist', 'chammi-hpa-task1', 'chammi-hpa-task2', 'cyclops-protein-loc', 'midog25-atypical',
         'organamnist', 'organcmnist', 'pneumoniamnist', 'retinamnist', 'chammi-cp-task1']
REG = ['bbbc005', 'bbbc013', 'conic-cell-count', 'livecell-cell-count']
rows = []   # per-dataset rows
draws = defaultdict(dict)  # (family, method, budget, metric, model, dataset) -> {seed: value}


def add(model, family, dataset, method, budget, unit, metric, values, note=''):
    vals = [v for _, v in sorted(values.items())]
    for s, v in values.items():
        draws[(family, method, budget, metric, model, dataset)][s] = v
    rows.append(dict(model=model, display=NAME[model], family=family, dataset=dataset, method=method, budget=budget, budget_unit=unit,
                     metric=metric, mean=st.mean(vals), sd=st.stdev(vals) if len(vals) > 1 else '', n_draws=len(vals),
                     **{f'draw_seed{s}': values.get(s, '') for s in range(5)}, note=note))


for model in NAME:
    for f in sorted(glob.glob(f'{R}/global/{model}/global/*/component_result.json')):
        d = json.loads(Path(f).read_text()); ds = d['dataset']
        fam = '回归' if ds in REG else '分类'
        mets = ['r2', 'mae'] if fam == '回归' else ['balanced_accuracy', 'macro_f1']
        for m in mets:
            add(model, fam, ds, 'kNN (cosine k=20)', '', '', m, {0: d['knn'][m]}, 'deterministic')
        by = defaultdict(dict)
        for t in d['fewshot_trials']:
            for m in mets:
                by[(t['budget'], m)][t['seed']] = t['metrics'][m]
        for (b, m), vals in sorted(by.items()):
            add(model, fam, ds, 'few-shot', b, d['budget_unit'], m, vals)
    for ds in ['cellpose', 'livecell', 'monuseg', 'tissuenet']:
        base = R / 'spatial' / model / ds / 'formal-static-v1'
        k = base / 'knn_seed0.json'
        if k.exists():
            add(model, '语义分割', ds, 'patch kNN (k=20)', '', '', 'mDice', {0: json.loads(k.read_text())['knn']['mDice']}, 'deterministic')
        by = defaultdict(dict)
        for f in base.glob('fewshot_seed*.json'):
            d = json.loads(f.read_text())
            for e in d['fewshot']:
                by[e['budget']][e['seed']] = e['mDice']
        for b, vals in sorted(by.items()):
            add(model, '语义分割', ds, 'few-shot (E20 head)', b, 'annotated training images', 'mDice', vals)
    for b in (5, 10, 20):
        f = R / 'native' / model / f'bccd__foldNone__shots{b}' / 'component_result.json'
        if f.exists():
            m = json.loads(f.read_text())['metrics']
            for k in ('bbox_ap_50_95', 'bbox_ap_50'):
                add(model, '框检测', 'bccd', 'few-shot', b, 'annotated training images', k, {0: m[k]}, 'seed0 only')
        folds = [R / 'native' / model / f'nucls_qc__fold{k}__shots{b}' / 'component_result.json' for k in (2, 3, 4, 5)]
        if all(f.exists() for f in folds):
            ms = [json.loads(f.read_text())['metrics'] for f in folds]
            for k in ('detection_f1_iou50', 'bbox_ap_50_95', 'matched_mask_dice_pooled'):
                vals = [x[k] for x in ms]
                if any(v is None for v in vals):  # e.g. no matched nuclei -> Dice undefined
                    continue
                add(model, '细胞核检测', 'nucls_qc', 'few-shot', b, 'annotated training images', k, {0: st.mean(vals)}, 'seed0 only; mean of folds 2-5')
        f = R / 'native' / model / f'ctc__fold0__shots{b}' / 'component_result.json'
        if f.exists():
            m = json.loads(f.read_text())['macro']
            for k in ('TRA', 'SEG', 'DET'):
                add(model, 'CTC', 'ctc', 'few-shot', b, 'annotated training frames', k, {0: m[k]}, 'seed0 only; cross-domain fold0')

OUT.mkdir(parents=True, exist_ok=True)
for r in rows:
    for k in ('mean', 'sd'):
        if r[k] != '' and r['metric'] != 'mae':
            r[k] = r[k] * 100
    for s in range(5):
        k = f'draw_seed{s}'
        if r[k] != '' and r['metric'] != 'mae':
            r[k] = r[k] * 100
head = list(rows[0].keys())
with open(OUT / 'knn_fewshot_per_dataset.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.DictWriter(fh, fieldnames=head); w.writeheader(); w.writerows(rows)

# summary: dataset-averaged per draw, SD across draws
PRIMARY = {'分类': ('balanced_accuracy', CLS12), '回归': ('r2', REG), '语义分割': ('mDice', ['cellpose', 'livecell', 'monuseg', 'tissuenet']),
           '框检测': ('bbox_ap_50_95', ['bccd']), '细胞核检测': ('detection_f1_iou50', ['nucls_qc']), 'CTC': ('TRA', ['ctc'])}
keys = sorted({(k[0], k[1], k[2]) for k in draws}, key=lambda k: (list(PRIMARY).index(k[0]), k[1], k[2] if k[2] != '' else -1))
summary = []
for fam, meth, b in keys:
    metric, dsets = PRIMARY[fam]
    if fam == '回归' and meth == 'few-shot':
        dsets = [d for d in dsets if d != 'bbbc013']  # BBBC013 uses 1-3 replicate rows, a different budget unit
    scores = {}
    for model in NAME:
        per = [draws.get((fam, meth, b, metric, model, d)) for d in dsets]
        if not all(per):
            continue
        seeds = sorted(set.intersection(*[set(p) for p in per]))
        vals = [st.mean(p[s] for p in per) * 100 for s in seeds]
        scores[model] = (st.mean(vals), st.stdev(vals) if len(vals) > 1 else '', len(vals))
    order = sorted(scores, key=lambda m: -scores[m][0])
    for model in order:
        m, sd, n = scores[model]
        summary.append(dict(family=fam, method=meth, budget=b, metric=metric, n_datasets=len(dsets), datasets=';'.join(dsets),
                            model=model, display=NAME[model], mean=m, sd_across_draws=sd, n_draws=n, rank=order.index(model) + 1, n_models=len(order)))
with open(OUT / 'knn_fewshot_summary.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
print(len(rows), 'per-dataset rows;', len(summary), 'summary rows ->', OUT)
