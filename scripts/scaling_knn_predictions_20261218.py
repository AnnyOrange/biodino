#!/usr/bin/env python3
"""2026-12-18 fig2 bootstrap: per-sample kNN predictions (FM11/fig3 kNN: cosine, k=20, T=0.07) for selected
(model, dataset) pairs.  Runs the unchanged fewshot_knn_20261130/run_global.py --cache-only (same splits) in a scratch paper
dir whose feature files are symlinks, with fewshot_scores.evaluate replaced by a function that only runs knn_predict and
keeps the predictions; the resulting score is checked against the stored kNN result.
Usage: scaling_knn_predictions_20261218.py <source_paper_results_dir> <model> <dataset> [<dataset> ...]
Output: $KNNPRED/<model>/<dataset>.npz  (sample_id, true_label, prediction, group_id, task)"""
import json, os, shutil, sys, tempfile
PY = os.environ.get('UNIFIED_PAPER_PYTHON', '/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python')
if sys.executable != PY: os.execv(PY, [PY, '-u', __file__, *sys.argv[1:]])
from pathlib import Path
import numpy as np
SRC, MODEL, DATASETS = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
OUT = Path(os.environ.get('KNNPRED', '/mnt/liyixin22/20tb_splus_b_fmid_20261102/scaling_readouts_20261218/knn_predictions'))
RUNNER = Path(os.environ.get('KNN_RUNNER_DIR', '/mnt/huawei_deepcad/dinov3/scripts/fewshot_knn_20261130'))
scratch = Path(tempfile.mkdtemp(prefix='knnpred_', dir=os.environ.get('KNN_SCRATCH', str(OUT.parent))))
os.environ['FEWSHOT_KNN_PAPER'] = str(scratch)
src_cfg = json.loads((SRC.parent / 'config.json').read_text())
(scratch / 'config.json').write_text(json.dumps({'models': [m for m in src_cfg['models'] if m['model'] == MODEL]}))
sys.path.insert(0, str(RUNNER))
sys.argv = [str(RUNNER / 'run_global.py')]
import fewshot_scores
captured = {}


def evaluate(x, y, xt, yt, task, dataset, records):
    cls = task == 'classification'
    if dataset == 'bbbc013':   # same OOF scheme as fewshot_scores.evaluate (log1p targets, held-out replicate row)
        import re
        from dinov3.eval.bio_frozen_eval.probes import BBBC013_COMPOUND_ROWS
        y = np.asarray(y).reshape(-1)
        rows = np.array([re.search(r"Channel\d+-\d+-([A-H])-\d+\.BMP$", Path(r[0]).name, re.IGNORECASE).group(1).upper() for r in records])
        t = np.log1p(y); pred = np.empty(len(y))
        for compound in BBBC013_COMPOUND_ROWS.values():
            for held in compound:
                test = rows == held; train = np.isin(rows, sorted(set(compound) - {held}))
                pred[test] = fewshot_scores.knn_predict(x[train], t[train], x[test], False)
        captured.update(y=t, p=pred)
        return {'knn': fewshot_scores.scores(t, pred, False), 'fewshot': []}
    y, yt = np.asarray(y).reshape(-1), np.asarray(yt).reshape(-1)
    pred = fewshot_scores.knn_predict(x, y, xt, cls)
    captured.update(y=yt, p=pred)
    return {'knn': fewshot_scores.scores(yt, pred, cls), 'fewshot': []}


fewshot_scores.evaluate = evaluate
import run_global
for ds in DATASETS:
    target = OUT / MODEL / f'{ds}.npz'
    if target.exists(): continue
    src = SRC / MODEL / 'global' / ds
    work = scratch / 'results' / MODEL / 'global' / ds; work.mkdir(parents=True)
    for f in ('train_features.npz', 'test_features.npz'):
        if (src / f).exists(): (work / f).symlink_to((src / f).resolve())
    captured.clear()
    sys.argv = [str(RUNNER / 'run_global.py'), '--model', MODEL, '--dataset', ds, '--cache-only']
    run_global.main()
    res = json.loads((work / 'component_result.json').read_text()); man = json.loads((work / 'sample_manifest.json').read_text())
    ref = json.loads((src / 'component_result.json').read_text())
    key = 'balanced_accuracy' if res['task'] == 'classification' else 'r2'
    assert abs(res['knn'][key] - ref['knn'][key]) < 1e-9, (ds, res['knn'][key], ref['knn'][key])
    ids = [r[0] for r in man['test']]
    groups = man['test_groups']
    assert len(ids) == len(groups) == len(captured['p'])
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, sample_id=np.array(ids), true_label=captured['y'], prediction=captured['p'],
                        group_id=np.array(groups).astype(str), task=res['task'], knn_score=res['knn'][key])
    print('kNN predictions', MODEL, ds, res['knn'][key], flush=True)
shutil.rmtree(scratch)
