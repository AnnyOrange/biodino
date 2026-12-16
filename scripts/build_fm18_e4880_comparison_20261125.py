#!/usr/bin/env python3
"""Compare the two E4880 endpoints with FM18 and official DINOv3-7B."""
import csv
import json
from collections import defaultdict
from statistics import mean

from build_7b_collab_unified_20261125 import FM, ID94, ID98, LABELS, OUT, REPORT, ROOT, read_csv, reference_scores
from build_fork_report_20261112 import STAGE, cells as fork_cells


KEY_FIELDS = ('task', 'dataset', 'metric', 'budget')
OFFICIAL_MODEL = 'dinov3_official_7b_fp8off_ck0'
DATASET_LABELS = {
    'spheroid_lsfm': 'Spheroid LSFM', 'nucls_qc': 'NuCLS-QC', 'bbbc041': 'BBBC041 malaria',
    'film_age': 'FILM age', 'xray_bone': 'RSNA Bone Age', 'xray_chest': 'RSNA Pneumonia',
    'xray': 'X-ray / PXCT', 'cryo': 'Cryo-EM',
}
TASK_LABELS = {
    **LABELS, 'regression': '回归', 'instance_segmentation': '实例分割 E50',
    'box_detection': '框检测', 'cell_tracking': '细胞跟踪（五折均值）',
    'nuclei_detection_segmentation': '细胞核检测/分割（四折均值）',
    'centroid_detection_3d': '三维质心检测（五 seed 均值）',
    'bone_age_regression': '骨龄回归', 'ood': 'OOD 来源判别（历史诊断）',
}
METRIC_LABELS = {
    'balanced_accuracy': 'Balanced accuracy', 'macro_auc': 'Macro AUROC',
    'r2': 'R²', 'mae': 'MAE', 'recall_at_1': 'Recall@1', 'nmi': 'NMI',
    'test_patch_f1': 'Patch F1', 'dsb_mean_precision': 'DSB mean precision',
    'bbox_ap_50_95': 'AP50:95', 'bbox_ap_50': 'AP50', 'bbox_ap_75': 'AP75',
    'detection_f1_iou50': 'F1@IoU50', 'matched_mask_dice_pooled': 'Matched mask Dice (pooled)',
    'matched_mask_dice_mean': 'Matched mask Dice (mean)', 'matched_classification_accuracy': 'Matched classification accuracy',
    'centroid_f1': 'Centroid F1', 'rsna_mean_precision': 'RSNA mean precision',
    'average_precision': 'Average precision', 'auroc': 'AUROC',
}
FIELDS = ('task', 'dataset_name', 'model_name', 'score', 'ld094e4880_score', 'ld098e4880_score',
          'ld094e4880_delta', 'ld098e4880_delta')


def key(row):
    task, dataset, metric, budget = (row[field] for field in KEY_FIELDS)
    if task == 'instance_segmentation':
        budget = '50'
    elif task != 'segmentation':
        budget = ''
    return task, dataset, metric, budget


def e4880_scores():
    reported = {}
    from_logs = defaultdict(list)
    for row in read_csv(OUT / 'collaborator_results_long.csv'):
        point, campaign = row['point'], row['campaign']
        if point not in (ID94, ID98):
            continue
        score_key = (point, key(row))
        task, _, _, budget = key(row)
        if task == 'segmentation' and budget != '20':
            continue
        if campaign == 'seed0_1112_1120':
            assert score_key not in reported, score_key
            reported[score_key] = float(row['value'])
        elif campaign == 'ld094_e4880_logs' and (task == 'centroid_detection_3d' or row['seed'] in ('', '0')):
            from_logs[score_key].append(float(row['value']))
    return {**reported, **{k: mean(values) for k, values in from_logs.items()}}


def official_7b_scores():
    base = STAGE / OFFICIAL_MODEL
    cells = fork_cells(base)
    assert cells, base
    parts = defaultdict(dict)
    for (task, dataset, budget, fold, metric), score in cells.items():
        if task == 'detection':
            task = 'detection_proxy'
        k = key(dict(task=task, dataset=dataset, metric=metric, budget=budget))
        parts[k][fold] = score if metric == 'test_patch_f1' else score / 100

    scores = {}
    for k, by_fold in parts.items():
        task = k[0]
        if task == 'cell_tracking' and set(by_fold) != set(map(str, range(5))):
            continue
        if task == 'instance_segmentation' and set(by_fold) != {'stage1', 'stage2'}:
            continue
        scores[k] = mean(by_fold.values())

    for task, dataset, _, _, metric in cells:
        if task == 'regression' and metric == 'r2':
            result = json.loads((base / 'global' / dataset / 'component_result.json').read_text())
            assert (result['model'], result['dataset'], result['task']) == (OFFICIAL_MODEL, dataset, 'regression')
            scores[task, dataset, 'mae', ''] = float(result['mae'])
    nucls = [base / f'nucls_qc/fold{fold}/seed0/component_result.json' for fold in range(2, 6)]
    if all(path.is_file() for path in nucls):
        results = [json.loads(path.read_text()) for path in nucls]
        for fold, result in enumerate(results, 2):
            assert (result['model'], result['dataset'], result['fold'], result['seed']) == (OFFICIAL_MODEL, 'nucls_qc', fold, 0)
            assert result['protocol'] == 'unified-nucls-qc-hybrid-last-v1'
        assert len({result['manifest_sha256'] for result in results}) == 1
        for metric in results[0]['metrics']:
            if all(metric in result['metrics'] and isinstance(result['metrics'][metric], (int, float))
                   for result in results):
                scores['nuclei_detection_segmentation', 'nucls_qc', metric, ''] = mean(
                    result['metrics'][metric] for result in results
                )
    film = (ROOT / 'outputs/02_eval_runs/official_7b_missing_20261125/ood_supplemental'
            / OFFICIAL_MODEL / 'film_age/component_result.json')
    if film.is_file():
        result = json.loads(film.read_text())
        assert (result['model'], result['dataset']) == (OFFICIAL_MODEL, 'film_age')
        assert result['task_protocol'] == 'film-fixed-biological-groups-linear5-v1'
        assert result['completed_seeds'] == 5
        scores['classification', 'film_age', 'balanced_accuracy', ''] = float(result['metrics']['balanced_accuracy'])
    return scores


def comparison_rows(models):
    refs = reference_scores(list(models))
    official = official_7b_scores()
    comparison_models = {**models, OFFICIAL_MODEL: 'DINOv3-7B (official, FP8 off)'}
    core = {
        key(row) for row in read_csv(FM / 'fm18_id_mean_std_long.csv')
        if row['model'] in models and (row['task'] != 'segmentation' or row['budget'] == '20')
    }
    core.add(('regression', 'allen-cell-volume', 'mae', ''))
    supplement = {}
    for row in read_csv(REPORT / 'fm_canonical_paper_results.csv'):
        model, dataset, value = row['model'], row['dataset'], row['value']
        if model not in models or dataset not in DATASET_LABELS:
            continue
        k = key(row)
        by_model = supplement.setdefault(k, {})
        if row['domain'] == 'OOD':
            assert model not in by_model, (k, model)
            # The fixed UNI campaign covered core ID plus CTC. These OOD rows predate the fix.
            by_model[model] = float(value) if model != 'uni' and row['metric_status'] == 'complete' and value else None

    points = e4880_scores()
    groups = [('正式 ID', core), ('扩展 ID', {k for k in supplement if k[1] in ('nucls_qc', 'spheroid_lsfm')}),
              ('OOD 补测', set(supplement) - {k for k in supplement if k[1] in ('nucls_qc', 'spheroid_lsfm')})]
    task_order = list(TASK_LABELS)
    for scope, keys in groups:
        for k in sorted(keys, key=lambda k: (task_order.index(k[0]), k[1], k[2])):
            task, dataset, metric, _ = k
            # Spheroid was delivered as a five-seed mean. MAE comes from deterministic probes.
            ref_mode = 'mean' if task == 'centroid_detection_3d' or metric == 'mae' else 'seed0'
            scale = 1 if metric in ('mae', 'test_patch_f1') else 100
            direction = -1 if metric == 'mae' else 1
            task_label = f'{TASK_LABELS[task]} · {METRIC_LABELS.get(metric, metric)}'
            if task == 'bone_age_regression':
                task_label += '（月）'
            if task == 'instance_segmentation':
                task_label += '（两阶段均值）'
            score94, score98 = (points.get((point, k)) for point in (ID94, ID98))
            for m, name in comparison_models.items():
                if m == OFFICIAL_MODEL:
                    fm = official.get(k)
                else:
                    fm = supplement[k][m] if scope == 'OOD 补测' else refs[ref_mode].get((*k, m))
                    if scope == '正式 ID':
                        assert fm is not None, (k, m)
                scores = [f'{v * scale:.4f}' if v is not None else '' for v in (fm, score94, score98)]
                deltas = [
                    f'{(v - fm) * scale * direction:+.4f}' if v is not None and fm is not None else ''
                    for v in (score94, score98)
                ]
                yield dict(zip(FIELDS, (task_label, DATASET_LABELS.get(dataset, dataset), name, *scores, *deltas)))


def main():
    with (FM / 'fm18_model_publications.csv').open(encoding='utf-8-sig', newline='') as handle:
        models = {row['model_id']: row['model_name'] for row in csv.DictReader(handle)}
    assert list(models) == json.loads((FM / 'summary.json').read_text())['models']
    rows = list(comparison_rows(models))
    output = FM / 'fm18_all_datasets_scores_and_publications.csv'
    temp = output.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(output)
    print(f'{len(rows)} rows, {len({row["dataset_name"] for row in rows})} datasets')


if __name__ == '__main__':
    main()
