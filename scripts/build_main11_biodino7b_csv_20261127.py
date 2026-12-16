#!/usr/bin/env python3
"""Write the main model inventory and scores, including the comparable Fig. 3 supplement."""
import csv, json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

R = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924')
D = R / 'fm18_idtongji/fm18_nature6_dinov3_20261126'
SUXIN = Path(__file__).resolve().parents[1] / 'outputs/02_eval_runs/new_fm_nature_20261125/main11_suxin_verified.csv'
EXTERNAL_GAPS = SUXIN.parents[1] / 'main11_external_gaps_20261130/verified_scores.csv'
CORRECTED_BBBC005 = R / 'fm18_idtongji/bbbc005_corrected_scores.csv'
CORRECTED_BBBC005_SPLIT = '393b3cad45489020224e5c8567c7d6f0cc0c54e82d449f8ac7ae34e8b3a3cfb1'
BIO_COLUMNS = {
    'e4880ld094_26383': 'BioDINO-7B ld094 E4880 26383',
    'E4880_26383': 'BioDINO-7B ld098 E4880 26383',
}


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def seed_zero(row):
    seeds = json.loads(row['seed_ids'] or '[]')
    values = json.loads(row['seed_values'] or '[]')
    return dict(zip(map(str, seeds), values)).get('0')


def fill_bbbc005(rows, model_columns):
    inputs = read_rows(CORRECTED_BBBC005) if CORRECTED_BBBC005.is_file() else []
    scores = {r['model']: r for r in inputs if r['split_sha256'] == CORRECTED_BBBC005_SPLIT}
    complete = model_columns.keys() <= scores.keys()
    for row in rows:
        if row['dataset'] != 'bbbc005':
            continue
        if not complete:
            row['metric'] += ' [legacy labels; recompute]'
            continue
        metric = 'r2' if row['metric'] == 'r2' else 'mae'
        scale = 100 if metric == 'r2' else 1
        row['fold_or_stage'] = 'fixed groups (corrected labels)'
        for column in BIO_COLUMNS.values():
            row[column] = ''
        for model, column in model_columns.items():
            row[column] = str(float(scores[model][metric]) * scale)


def supplement_rows(suxin_rows, model_columns):
    metrics = {
        ('bbbc041', 'bbox_ap_50_95'): ('框检测', 'fixed (seed0)', True, '细胞显微（血涂片）'),
        ('xray_bone', 'mae'): ('回归', 'official validation (1425)', False, '非显微医学影像（X 光）'),
        ('nucls_qc', 'detection_f1_iou50'): ('细胞核检测', 'fold2-5 mean (seed0)', True, '病理 H&E'),
        ('nucls_qc', 'matched_mask_dice_pooled'): ('实例分割', 'fold2-5 mean (seed0)', True, '病理 H&E'),
    }
    scores = defaultdict(dict)
    for row in read_rows(R / 'paper_results.csv'):
        key = (row['dataset'], row['metric'])
        model = row['model']
        if key not in metrics or model not in model_columns or model == 'uni' or row['metric_status'] != 'complete':
            continue
        if key[0] == 'xray_bone':
            if row['protocol'] != 'rsna-bone-age-official-validation-ridge-v1':
                continue
            value = float(row['value'])
        else:
            value = seed_zero(row)
        if value is not None:
            scores[key, model_columns[model]][row['fold']] = value

    for row in suxin_rows:
        key = (row['dataset'], row['metric'])
        if key == ('bbbc041', 'bbox_ap_50_95') and row['protocol'] != 'unified-native-box-primary-last-v1':
            continue
        if key == ('xray_bone', 'mae') and row['protocol'] != 'rsna-bone-age-official-validation-ridge-v1':
            continue
        if key in metrics and row['model'] in model_columns and row['seed'] == '0':
            scores[key, model_columns[row['model']]][row['fold']] = float(row['value'])

    collab = R / 'collab_7b_fig3_fig4_e4880_20261126/collab_fig3_new_long.csv'
    for row in read_rows(collab):
        key = (row['dataset'], row['metric'])
        if key in metrics and row['point'] in BIO_COLUMNS:
            scores[key, BIO_COLUMNS[row['point']]][row['fold']] = float(row['value'])

    for key, (family, split, higher, modality) in metrics.items():
        dataset, metric = key
        record = dict(family=family, dataset=dataset, fold_or_stage=split, metric=metric,
                      higher_is_better=str(higher), modality=modality)
        for (k, column), folds in scores.items():
            if k != key:
                continue
            if dataset == 'nucls_qc' and set(folds) != {'2', '3', '4', '5'}:
                continue
            record[column] = str(mean(folds.values()) * (100 if higher else 1))
        yield record


def fill_native_details(rows, suxin_rows):
    cells = {(row['dataset'], row['fold_or_stage']): row for row in rows
             if row['family'] in ('实例分割', '跟踪(CTC)')}
    archive = R / '7b_collab_unified_20261125/collaborator_results_long.csv'
    column = BIO_COLUMNS['e4880ld094_26383']
    for row in read_rows(archive):
        if row['point'] != 'e4880ld094_26383' or row['campaign'] != 'ld094_e4880_logs' or row['seed'] != '0':
            continue
        if (row['dataset'], row['metric']) in (('ctc', 'TRA'), ('bbbc038-official', 'dsb_mean_precision')):
            cells[row['dataset'], row['fold']][column] = str(100 * float(row['value']))

    ctc = defaultdict(dict)
    for row in suxin_rows:
        if row['dataset'] == 'ctc':
            ctc[row['model'], row['fold']][row['seed']] = float(row['value'])
    for (model, fold), seeds in ctc.items():
        if set(seeds) == {'0', '1', '2', '3', '4'}:
            cells['ctc', fold][model] = str(100 * mean(seeds.values()))

    for model in {column, *(m for m, _ in ctc)}:
        folds = [cells['ctc', str(fold)].get(model) for fold in range(5)]
        if all(value for value in folds):
            cells['ctc', 'fold0-4 mean'][model] = str(mean(map(float, folds)))
    cells['bbbc038-official', 'stage1+stage2 mean'][column] = str(mean(
        float(cells['bbbc038-official', stage][column]) for stage in ('stage1', 'stage2')
    ))


rows = read_rows(D / 'fm26_7b_per_dataset_wide.csv')
transformed_mae = {'bbbc013': 'mae (log1p(dose), lower is better)',
                   'allen-cell-volume': 'mae (log1p(cell_volume), lower is better)'}
for row in rows:
    if row['dataset'] in transformed_mae and row['metric'].startswith('mae'):
        row['metric'] = transformed_mae[row['dataset']]
mf = json.load(open(D / 'main_figure_models.json'))['main_figure']
col = {'gigapath': 'gigapath', 'chief': 'chief', 'musk': 'musk', 'uni': 'uni', 'virchow': 'virchow', 'cytoself': 'cytoself', 'gpfm': 'gpfm',
       'deepcellmorpho': 'deepcellmorpho', 'dinov3_official_7b_fp8off_ck0': 'DINOv3-7B (官方)', 'hoptimus0': 'hoptimus0', 'genbio_pathfm': 'genbio_pathfm'}
fill_bbbc005(rows, col)
MODELS = [('BioDINO-7B ld094 E4880', 'BioDINO-7B ld094 E4880 26383', 'BioDINO（合作方交付）', 'seed0'),
          ('BioDINO-7B ld098 E4880', 'BioDINO-7B ld098 E4880 26383', 'BioDINO（合作方交付）', 'seed0')] + \
         [(x['display'], col[x['model']], x['venue'], ('seed0-4 mean' if (D / 'dinov3_7b_5seed_long.csv').exists() else 'seed0') if x['model'].startswith('dinov3') else 'seed0-4 mean') for x in mf]
assert len(MODELS) == 13 and all(c in rows[0] for _, c, _, _ in MODELS), [c for _, c, _, _ in MODELS if c not in rows[0]]
suxin_rows = read_rows(SUXIN)
if EXTERNAL_GAPS.is_file():
    suxin_rows.extend(read_rows(EXTERNAL_GAPS))
fill_native_details(rows, suxin_rows)
rows.extend(supplement_rows(suxin_rows, col))
meta = ['family', 'dataset', 'fold_or_stage', 'metric', 'higher_is_better', 'modality']
out = R / 'fm18_idtongji' / 'main11_biodino7b_ld094_ld098_per_dataset.csv'
with NamedTemporaryFile('w', dir=out.parent, prefix=f'.{out.stem}.', suffix='.tmp',
                        delete=False, newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(meta + [n for n, *_ in MODELS] + ['n_models_with_score', 'best_model', 'best_score'] + [f'rank: {n}' for n, *_ in MODELS])
    for r in rows:
        hib = r['higher_is_better'] == 'True'
        vals = {n: float(r[c]) for n, c, *_ in MODELS if r.get(c)}
        best = (max if hib else min)(vals, key=vals.get) if vals and '[legacy labels;' not in r['metric'] else ''
        rank = {n: 1 + sum((x > v) if hib else (x < v) for x in vals.values()) for n, v in vals.items()} if best else {}
        w.writerow([r[k] for k in meta] + [f'{vals[n]:.4f}' if n in vals else '' for n, *_ in MODELS] +
                   [len(vals), best, f'{vals[best]:.4f}' if best else ''] + [rank.get(n, '') for n, *_ in MODELS])
temp = Path(f.name)
temp.chmod(out.stat().st_mode & 0o777 if out.exists() else 0o664)
temp.replace(out)
info = R / 'fm18_idtongji' / 'main11_biodino7b_ld094_ld098_models.csv'
with open(info, 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['column_name', 'role', 'venue_or_source', 'downstream_seeds'])
    for n, c, v, s in MODELS:
        role = 'BioDINO（本工作）' if n.startswith('BioDINO') else ('E 方法教师' if c in ('DINOv3-7B (官方)', 'hoptimus0', 'genbio_pathfm') else '主图对照（Nature 系）')
        w.writerow([n, role, v, s])
print(out, len(rows), 'rows x', len(MODELS), 'models'); print(info)
