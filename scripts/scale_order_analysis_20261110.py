#!/usr/bin/env python3
"""Scale-order analysis on a common FM-ID seed0 dataset set (no CTC), EXPLORATORY / post-hoc selection.

Reads raw component_result.json from several result roots (main-building canonical, the qi/zxr S+/B campaign repo,
and the files pulled from suxin) with ONE cell definition, so every model is scored the same way:
  classification balanced_accuracy (chestmnist macro_auc), regression r2, retrieval recall@1, clustering nmi (seed0),
  segmentation test mDice (E20 / E50, PanNuke = mean of 3 rotations), detection_proxy test_patch_f1 (already in %).
Six families, equal weight, each = mean over the datasets in the COMMON SET (datasets present in every compared model).
Dropped datasets (not available for all models): bccd, bbbc038-official, allen-cell-volume, multimodal_cellseg.
"""
import json, sys, statistics
from pathlib import Path

MAIN = Path('/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/unified_paper/results')
QI = Path('/mnt/liyixin22/20tb_splus_b_fmid_20261102/repo/outputs/02_eval_runs/unified_paper/results')
SUX = Path('/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/scale_order_suxin_20261110/results')
DROP = {'bccd', 'bbbc038-official', 'allen-cell-volume', 'multimodal_cellseg'}
SEG = ['cellpose', 'conic', 'livecell', 'monuseg', 'pannuke', 'tissuenet', 'multimodal_cellseg']
FAMS = ['classification', 'regression', 'retrieval', 'clustering', 'segmentation', 'detection']


def read(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def local(base, p):
    """Result files written on another host carry that host's absolute paths: re-root them under `base`."""
    p = Path(p)
    if p.exists():
        return p
    s = str(p)
    i = s.find('/retrieval_clustering/')
    return base / s[i + 1:] if i >= 0 else p


def num(v):
    return float(v) if isinstance(v, (int, float)) and v == v else None


def cells(base, budget):
    """-> {(family, dataset): value in percent}"""
    out = {}
    for d in sorted((base / 'global').glob('*')):
        r = read(d / 'component_result.json')
        if not r:
            continue
        if r.get('task') == 'classification':
            v = num(r.get('macro_auc') if d.name == 'chestmnist' else r.get('balanced_accuracy'))
            if v is not None: out['classification', d.name] = v * 100
        elif r.get('task') == 'regression':
            v = num(r.get('r2'))
            if v is not None: out['regression', d.name] = v * 100
    for d in sorted((base / 'retrieval_clustering').glob('*')):
        r = read(d / 'component_result.json')
        if not r:
            continue
        rec = (r.get('retrieval_metrics') or {}).get('recall_at_1')
        if rec is None and r.get('retrieval_result'):
            rec = ((read(local(base, r['retrieval_result'])) or {}).get('metrics') or {}).get('recall_at_1')
        if num(rec) is not None: out['retrieval', d.name] = num(rec) * 100
        vals = [num((read(local(base, p)) or {}).get('metrics', {}).get('nmi')) for p in (r.get('clustering_results') or [])]
        vals = [v for v in vals if v is not None]
        if vals: out['clustering', d.name] = statistics.mean(vals) * 100
    for ds in SEG:
        parts = []
        for fam_dir in ('segmentation', 'segmentation_refit'):
            for p in (base / fam_dir / ds).glob(f'*/E{budget}/seed0/component_result.json'):
                v = num(((read(p) or {}).get('test') or {}).get('mDice'))
                if v is not None: parts.append(v)
        if len(parts) == (3 if ds == 'pannuke' else 1):
            out['segmentation', ds] = statistics.mean(parts) * 100
    for ds in ('bbbc038', 'conic', 'livecell'):
        v = num((read(base / 'detection_proxy' / ds / 'seed0/component_result.json') or {}).get('test_patch_f1'))
        if v is not None: out['detection', ds] = v   # already in percent
    return {k: v for k, v in out.items() if k[1] not in DROP}


def score(models, budget):
    """models: {label: results_dir}. -> (rows, common set sizes)"""
    per = {lab: cells(p, budget) for lab, p in models.items()}
    common = {}
    for f in FAMS:
        sets = [{d for (ff, d) in c if ff == f} for c in per.values()]
        common[f] = sorted(set.intersection(*sets)) if sets else []
    rows = {}
    for lab, c in per.items():
        fam = {f: (statistics.mean(c[f, d] for d in common[f]) if common[f] else None) for f in FAMS}
        rows[lab] = dict(fam=fam, score=(statistics.mean(fam.values()) if all(v is not None for v in fam.values()) else None),
                         n={f: sum(1 for (ff, _) in c if ff == f) for f in FAMS})
    return rows, {f: len(v) for f, v in common.items()}, common
