#!/usr/bin/env python3
"""Collect H+ FM-ID seed0 metrics per registered point from the result files (runs on suxin inside the bw.sh view).

Writes <campaign>/hplus_metrics_summary.json:
  {step: {"cells": {"task|dataset|budget|fold|metric": value}, "expected": {family: n}, "found": {family: n}}}
Only files that exist are read; missing cells are simply absent (never filled).
Clustering is seed0 only here (the single-seed FM-ID protocol); segmentation / detection are seed0.
"""
import json, os, sys, time
from pathlib import Path

ROOT = Path('/mnt/huawei_deepcad/dinov3')
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
CAMP = ROOT / 'outputs/02_eval_runs/hplus_fmid_20261109'
CTC_ROOT = Path(os.environ.get('HPLUS_CTC_ROOT', '/data_2/suxin/runs/hplus_fmid_20261109/ctcroot')) / 'outputs/02_eval_runs/unified_paper'
SEG_DATASETS = ['cellpose', 'conic', 'livecell', 'monuseg', 'pannuke', 'tissuenet', 'multimodal_cellseg']
EXPECTED = {'分类': 24, '回归': 5, '检索': 7, '聚类': 7, '语义分割 E20': 7, '语义分割 E50': 7,
            '检测代理': 3, '实例分割': 2, '框检测': 1, '跟踪(CTC)': 5}


def read(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def collect(name):
    cells, found = {}, {k: 0 for k in EXPECTED}
    base = OUT / 'results' / name

    def put(task, dataset, budget, fold, metric, value, family):
        if isinstance(value, (int, float)) and value == value:
            cells[f'{task}|{dataset}|{budget}|{fold}|{metric}'] = float(value); found[family] += 1

    for d in sorted((base / 'global').glob('*')):
        r = read(d / 'component_result.json')
        if not r:
            continue
        if r.get('task') == 'classification':
            put('classification', d.name, '', 'fixed', 'macro_auc' if d.name == 'chestmnist' else 'balanced_accuracy',
                r.get('macro_auc') if d.name == 'chestmnist' else r.get('balanced_accuracy'), '分类')
        elif r.get('task') == 'regression':
            put('regression', d.name, '', 'fixed', 'r2', r.get('r2'), '回归')
    for d in sorted((base / 'retrieval_clustering').glob('*')):
        r = read(d / 'component_result.json')
        if not r:
            continue
        recall = (r.get('retrieval_metrics') or {}).get('recall_at_1')
        if recall is None and r.get('retrieval_result'):  # RxRx1 / RxRx3 keep the retrieval metrics in their own retrieval_result.json
            recall = ((read(r['retrieval_result']) or {}).get('metrics') or {}).get('recall_at_1')
        put('retrieval', d.name, '', 'fixed', 'recall_at_1', recall, '检索')
        paths = r.get('clustering_results') or []
        vals = [(read(p) or {}).get('metrics', {}).get('nmi') for p in paths]
        vals = [v for v in vals if isinstance(v, (int, float))]
        if vals:
            put('clustering', d.name, '', 'fixed', 'nmi', sum(vals) / len(vals), '聚类')
            cells[f'clustering|{d.name}||fixed|n_seeds'] = float(len(vals))
    for ds in SEG_DATASETS:
        for budget in (20, 50):
            parts = []
            for fam_dir in ('segmentation', 'segmentation_refit'):
                for p in (base / fam_dir / ds).glob(f'*/E{budget}/seed0/component_result.json'):
                    r = read(p)
                    v = (r or {}).get('test', {}).get('mDice')
                    if isinstance(v, (int, float)):
                        parts.append(float(v))
            need = 3 if ds == 'pannuke' else 1
            if len(parts) == need:  # PanNuke only counts when all three rotations exist
                put('segmentation', ds, budget, 'fixed', 'mDice', sum(parts) / len(parts), f'语义分割 E{budget}')
    for ds in ('bbbc038', 'conic', 'livecell'):
        r = read(base / 'detection_proxy' / ds / 'seed0/component_result.json')
        if r:
            put('detection_proxy', ds, '', 'fixed', 'test_patch_f1', r.get('test_patch_f1'), '检测代理')
    r = read(base / 'native_box/bccd/seed0/component_result.json')
    if r:
        put('box_detection', 'bccd', '', 'fixed', 'bbox_ap_50_95', (r.get('metrics') or {}).get('bbox_ap_50_95'), '框检测')
    r = read(base / 'bbbc038_official/seed0/component_result.json')
    if r:
        for stage in ('stage1', 'stage2'):
            put('instance_segmentation', 'bbbc038-official', '', stage, 'dsb_mean_precision',
                ((r.get('stages') or {}).get(stage) or {}).get('metrics', {}).get('dsb_mean_precision'), '实例分割')
    for fold in range(5):
        r = read(CTC_ROOT / 'results' / name / 'ctc' / f'fold{fold}' / 'seed0' / 'component_result.json')
        if r:
            put('cell_tracking', 'ctc', '', str(fold), 'TRA', (r.get('macro') or {}).get('TRA'), '跟踪(CTC)')
    return dict(cells=cells, expected=EXPECTED, found=found)


def main():
    cfg = read(OUT / 'config.json')
    names = sorted((m['model'] for m in cfg['models'] if m['model'].startswith('biodino_20tb_hplus_ck')
                    and m['model'] != 'biodino_20tb_hplus_ck5855'), key=lambda n: int(n.rsplit('ck', 1)[1]))
    summary = {n.rsplit('ck', 1)[1]: collect(n) for n in names}
    (CAMP / 'hplus_metrics_summary.json').write_text(json.dumps(dict(created=time.time(), host='suxin-8H100-1', points=summary), indent=2) + '\n')
    for step, v in summary.items():
        print(step, {k: f"{v['found'][k]}/{n}" for k, n in EXPECTED.items()})


if __name__ == '__main__':
    main()
