#!/usr/bin/env python3
"""Per-dataset table: FM26 (26 models) + BioDINO-7B ld094 E4880 + ld098 E4880, all datasets, all task families.
Outputs (fm18_idtongji/fm18_nature6_dinov3_20261126/):
  fm26_7b_per_dataset_wide.csv  one row per dataset cell, one column per model (+ FM26 best/median, 7B ranks)
  fm26_7b_per_dataset_long.csv  one row per (model, dataset cell) with seeds and higher_is_better
Values are x100 (detection-proxy F1 already %), except MAE rows which are raw MAE (lower is better)."""
import contextlib, io, csv, json, runpy, statistics
from pathlib import Path
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('/mnt/huawei_deepcad/dinov3/scripts/build_modality_subsets_20261126.py', run_name='lib')
cells, NAME, TABLE, mae, mod_of, LABEL, fam_cells = g['cells'], g['NAME'], g['TABLE'], g['mae'], g['mod_of'], g['LABEL'], g['fam_cells']
seeds = runpy.run_path('/mnt/huawei_deepcad/dinov3/scripts/build_fm18_nature6_dinov3_20261126.py', run_name='lib2')['seeds'] if False else None
OUT = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/fm18_idtongji/fm18_nature6_dinov3_20261126')
FM26 = json.load(open(OUT / 'fm26_models.json'))['models']
BIO = ['e4880ld094_26383', 'E4880_26383']; MODELS = BIO + FM26
SEEDS = {m: '1 (seed0)' for m in BIO}
if not (OUT / 'dinov3_7b_5seed_long.csv').exists(): SEEDS['dinov3_official_7b_fp8off_ck0'] = '1 (seed0)'
METRIC = {'分类': 'balanced_accuracy (ChestMNIST: macro_auc)', '回归': 'r2', '检索': 'recall_at_1', '聚类': 'nmi', '语义分割 E20': 'mDice E20',
          '语义分割 E50': 'mDice E50', '语义分割 均值': 'mDice mean(E20,E50)', '检测代理': 'test_patch_f1', '实例分割': 'dsb_mean_precision',
          '框检测': 'bbox_ap_50_95', '跟踪(CTC)': 'TRA'}
rows = []  # (family, dataset, fold, metric, higher_better, {model: value})
for f in ['分类', '回归', '检索', '聚类', '语义分割 E20', '语义分割 E50', '语义分割 均值', '检测代理', '实例分割', '框检测', '跟踪(CTC)']:
    C = fam_cells(f)
    for k in sorted({k for m in MODELS for k in C.get(m, {})}):
        if k[0] in ('stage_mean', 'fold_mean'): continue
        rows.append((f, k[0], k[1], METRIC[f], True, {m: C[m][k] for m in MODELS if k in C.get(m, {})}))
# aggregate rows that the collaborator only reports as means
for f, ds, label, src in [('实例分割', 'bbbc038-official', 'stage1+stage2 mean', '实例分割'), ('跟踪(CTC)', 'ctc', 'fold0-4 mean', '跟踪(CTC)')]:
    v = {m: TABLE[src][1][m] for m in MODELS if m in TABLE[src][1]}
    rows.append((f, ds, label, METRIC[f], True, v))
# LC25000 classification (left out of the 24-dataset family mean because official DINOv3-L/H+ lack it; kept here)
M_ = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924')
lc = {}
for r in csv.DictReader(open(M_ / 'fm18_idtongji/fm18_id_mean_std_long.csv')):
    if r['dataset'] == 'lc25000' and r['task'] == 'classification' and r['metric'] == 'balanced_accuracy' and r['value']: lc[r['model']] = 100 * float(r['value'])
for r in csv.DictReader(open(M_ / 'fm18_idtongji/nature6_20261126/nature6_id_long.csv')):
    if r['dataset'] == 'lc25000' and r['task'] == 'classification': lc[r['model']] = 100 * float(r['value'])
for r in csv.DictReader(open(M_ / '7b_collab_unified_20261125/collaborator_results_long.csv')):
    if r['point'] in BIO and r['dataset'] == 'lc25000' and r['task'] == 'classification' and r['metric'] == 'balanced_accuracy' and r['aggregation'] == 'reported_result': lc[r['point']] = 100 * float(r['value'])
lc['dinov3_official_7b_fp8off_ck0'] = 100 * 0.9804623146297734  # suxin results/dinov3_official_7b_fp8off_ck0/global/lc25000/component_result.json (official_7b_missing_20261125)
rows.append(('分类', 'lc25000', '', METRIC['分类'] + '（不计入 24 数据集族均值）', True, {m: v for m, v in lc.items() if m in MODELS}))
for ds in ['bbbc005', 'bbbc013', 'conic-cell-count', 'livecell-cell-count', 'allen-cell-volume']:
    rows.append(('回归', ds, '', 'mae (raw, lower is better)', False, {m: mae[m][ds] for m in MODELS if ds in mae.get(m, {})}))
def rank(vals, m, hib):
    return 1 + sum((v > vals[m]) if hib else (v < vals[m]) for v in vals.values())
wide_cols = ['family', 'dataset', 'fold_or_stage', 'metric', 'higher_is_better', 'modality'] + [NAME.get(m, m) for m in MODELS] + \
            ['FM26_n', 'FM26_best_model', 'FM26_best', 'FM26_median', 'ld094_rank_vs_FM26', 'ld098_rank_vs_FM26', 'ld094_beats_FM26_best', 'ld098_beats_FM26_best']
with open(OUT / 'fm26_7b_per_dataset_wide.csv', 'w', newline='', encoding='utf-8-sig') as fw, open(OUT / 'fm26_7b_per_dataset_long.csv', 'w', newline='', encoding='utf-8-sig') as fl:
    W = csv.writer(fw); W.writerow(wide_cols)
    L = csv.writer(fl); L.writerow(['model', 'display_name', 'group', 'downstream_seeds', 'family', 'dataset', 'fold_or_stage', 'metric', 'higher_is_better', 'modality', 'value'])
    for f, ds, fold, met, hib, v in rows:
        fm = {m: x for m, x in v.items() if m in FM26}
        best = (max if hib else min)(fm, key=fm.get) if fm else ''
        r = []
        for b in BIO:
            if b in v and fm: pool = {**fm, b: v[b]}; r.append(rank(pool, b, hib))
            else: r.append('')
        beats = [('' if b not in v or not fm else str(((v[b] > fm[best]) if hib else (v[b] < fm[best])))) for b in BIO]
        W.writerow([f, ds, fold, met, hib, LABEL.get(mod_of.get(ds), '')] + [f'{v[m]:.4f}' if m in v else '' for m in MODELS] +
                   [len(fm), NAME.get(best, best), f'{fm[best]:.4f}' if fm else '', f'{statistics.median(fm.values()):.4f}' if fm else ''] + r + beats)
        for m in MODELS:
            if m in v:
                grp = 'BioDINO-7B（合作方）' if m in BIO else ('官方 DINOv3' if m.startswith('dinov3') else 'FM26')
                L.writerow([m, NAME.get(m, m), grp, SEEDS.get(m, '5 (seed0-4)'), f, ds, fold, met, hib, LABEL.get(mod_of.get(ds), ''), f'{v[m]:.4f}'])
print(len(rows), 'dataset rows ×', len(MODELS), 'models')
