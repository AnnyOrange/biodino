#!/usr/bin/env python3
"""2026-12-18 fig2 (user: choose whichever readout shows the scaling): swap the classification/regression readout of every
scaling candidate and optionally replace single-seed clustering NMI by the mean over MiniBatchKMeans seeds 0-4.

READOUT: linear (stored linear probe) | knn (cosine k=20, T=0.07, FM11/fig3) | fs10 / fs20 / fs5 (few-shot, mean of 5 draws;
regression budgets 5/10/20/50 -> fs10 uses 10 examples).  Readouts other than linear drop the linear values entirely, so a
candidate without a kNN/few-shot result simply has no classification/regression cells (never mixed).
CLUST5=1: clustering cells = mean NMI over seeds 0-4 where available, else the cell is dropped (never mixed with seed0).
candidates() is cached in a pickle (CACHE) because it takes ~10 min; delete the pickle to refresh."""
import glob, json, os, pickle, sys, time
from pathlib import Path
sys.path.insert(0, '/mnt/huawei_deepcad/dinov3/scripts')
import build_scaling_monotonicity_20261203 as m

BASE = Path('/mnt/liyixin22/20tb_splus_b_fmid_20261102/scaling_readouts_20261218')
KNN_DIRS = [BASE / 'paper' / 'results', BASE / 'hxw_knn_results']   # zxr runs; hxw runs pulled back (json only)
CL5 = BASE / 'clustering5'
CACHE = BASE / 'candidates_cache.pkl'
# results_hxw model dirs whose per-sample outputs exist on hxw (checked 2026-12-19); lyx-run points are not reachable
HXW_PERSAMPLE = {f'biodino_20tb_hplus_ssl_ck{s}' for s in (6831, 8295, 9271, 9759, 10735, 12199, 13663, 25375, 28303, 29279)} | \
    {f'biodino_7b_ld094_ssl_ld094_ck{s}' for s in (20479, 21503)} | \
    {f'biodino_7b_ld094_ssl_ld094_ck{s}_evalfp32' for s in (6143, 21503)} | \
    {f'biodino_7b_ld094_e4880_ck{s}' for s in (22527, 24575, 26383)}   # 2026-12-21: E4880 (distillation cooldown), fp32 eval


def cached_candidates(max_age_h=6):
    if CACHE.exists() and time.time() - CACHE.stat().st_mtime < max_age_h * 3600:
        return pickle.loads(CACHE.read_bytes())
    found, locations = m.candidates()
    found = {g: {n: dict(c) for n, c in v.items()} for g, v in found.items()}
    locs = {k: (tuple(map(str, v)) if isinstance(v, (tuple, list)) else str(v)) for k, v in locations.items()}
    CACHE.write_bytes(pickle.dumps((found, locs)))
    return found, locs


def dirnames(loc):
    paths = loc if isinstance(loc, tuple) else (loc,)
    return [Path(p).name for p in paths if p and not str(p).endswith('.csv')]


def knn_names(name):
    if name.startswith('biodino_7b_ld094_ssl_ld094_ck') and not name.endswith('_evalfp32'):
        return [name + '_evalfp32', name]   # 7B: fp32 eval preferred (user 2026-12-18)
    return [name]


def readout_cells(names, readout):
    for n in names:
        for kn in knn_names(n):
            for root in KNN_DIRS:
                d = root / kn / 'global'
                if not d.is_dir():
                    continue
                out = {}
                for f in d.glob('*/component_result.json'):
                    try: r = json.loads(f.read_text())
                    except Exception: continue
                    key = 'balanced_accuracy' if r['task'] == 'classification' else 'r2'
                    if readout == 'knn': v = r['knn'][key]
                    else:
                        b = int(readout[2:]); v = next((x['mean'][key] for x in r['fewshot'] if x['budget'] == b), None)
                    if v is not None:
                        out[r['task'], r['dataset']] = 100 * v
                if out:
                    return out
    return {}


def clust5_cells(names, locs=()):
    # 1) stored seeds 0-4 from the 5-seed retrieval/clustering runner (hxw campaigns run all 5 seeds)
    out = {}
    for p in locs:
        for d in Path(p).glob('retrieval_clustering/*'):
            vals = []
            for s in range(5):
                f = d / f'seed{s}' / 'clustering_result.json'
                try: vals.append(json.loads(f.read_text())['metrics']['nmi'])
                except Exception: break
            if len(vals) == 5:
                out.setdefault(('clustering', d.name), 100 * sum(vals) / 5)
    if out:
        return out
    # 2) recomputed here from the retained features (scaling_clustering5_20261218.py)
    for n in names:
        d = CL5 / n
        if d.is_dir():
            return {('clustering', f.stem): 100 * json.loads(f.read_text())['nmi_mean'] for f in d.glob('*.json')}
    return {}


# lyx-run points being re-evaluated on hxw with per-sample outputs (2026-12-19); their lyx scores stand in until then
RERUN = {('H+', f'ck{s}') for s in (6343, 7319, 8783, 10247, 11223, 12687)} | {('7B', 'ld094 ck6143 lyx')}
PERSAMPLE = {'classification': 'global/{ds}/test_predictions.npz', 'regression': 'global/{ds}/test_predictions.npz',
             'retrieval': 'retrieval_clustering/{ds}/retrieval_predictions.npz',
             'clustering': 'retrieval_clustering/{ds}/seed0/cluster_predictions.npz',
             'E20': 'segmentation/{ds}/*/E20/seed0/test_semantic_predictions.npz',
             'detection': 'detection_proxy/{ds}/seed0/test_patch_predictions.npz',
             # 2026-12-21: native box AP bootstrap (scaling_bootstrap_native_det_20261221); NuCLS needs all 4 folds
             'native_det': 'native_box/{ds}/seed0/test_predictions.pth'}
NATIVE_PAT = {'nucls_qc': ['nucls_qc/fold%d/seed0/test_predictions.pth' % f for f in (2, 3, 4, 5)]}


def bootcell_filter(found, locs):
    """BOOTCELL=1: keep a (candidate, dataset) cell only if the per-sample test output the bootstrap needs is reachable
    (local NFS file, an hxw dir in HXW_PERSAMPLE, or a RERUN point).  E50 / segmentation-mean have no builder (native_det added 2026-12-21)."""
    hx = '/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/7b_ld094_lyx_20261204/results_hxw/'
    for g, cands in found.items():
        for n, cells in cands.items():
            loc = locs.get((g, n), '')
            ps = [str(x) for x in (loc if isinstance(loc, tuple) else (loc,)) if x and not str(x).endswith('.csv')]
            for k in list(cells):
                pat = PERSAMPLE.get(k[0])
                if pat is None:
                    del cells[k]; continue
                if (g, n) in RERUN:
                    continue
                # hxw-run cells: the pulled result dir for this dataset exists (some points were split lyx/hxw, e.g. 7B 20479)
                sub = pat.format(ds=k[1]).split('/')[:2]
                if any(p.startswith(hx) and Path(p).name in HXW_PERSAMPLE and (Path(p) / sub[0] / sub[1]).is_dir() for p in ps):
                    continue
                pats = NATIVE_PAT.get(k[1], [pat.format(ds=k[1])]) if k[0] == 'native_det' else [pat.format(ds=k[1])]
                if k[0] == 'native_det' and any(p.startswith(hx) and Path(p).name in HXW_PERSAMPLE for p in ps):
                    if any((Path(p) / q.split('/seed0')[0]).is_dir() for p in ps for q in pats[:1]):
                        continue
                if not any(all(glob.glob(str(Path(p) / q)) for q in pats) for p in ps if not p.startswith(hx)):
                    del cells[k]


def load(readout=None, clust5=None):
    readout = readout or os.environ.get('READOUT', 'linear')
    clust5 = clust5 if clust5 is not None else os.environ.get('CLUST5', '0') == '1'
    found, locs = cached_candidates()
    # 2026-12-19: fp32-evaluated in-house 7B points (hxw, *_evalfp32) as their own 7B candidates ('ld094 ckN fp32')
    hx = Path('/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/7b_ld094_lyx_20261204/results_hxw')
    for p in sorted(hx.glob('biodino_7b_ld094_ssl_ld094_ck*_evalfp32')):
        name = f"ld094 {p.name.split('_')[-2]} fp32"
        found.setdefault('7B', {})[name] = m.raw_scores(p); locs['7B', name] = str(p)
    if os.environ.get('E4880_7B') == '1':   # 2026-12-21 experiment: E4880 points (SSL + multi-teacher distillation cooldown)
        for p in sorted(hx.glob('biodino_7b_ld094_e4880_ck*')):
            name = f"e4880 {p.name.split('_')[-1]} fp32"
            found.setdefault('7B', {})[name] = m.raw_scores(p); locs['7B', name] = str(p)
    if os.environ.get('BOOTONLY') == '1':
        # keep only candidates whose per-sample test outputs are reachable for the bootstrap (lyx retired; suxin/csv = scores only)
        local = ('/mnt/liyixin22/20tb_splus_b_fmid_20261102/repo/outputs/02_eval_runs/unified_paper/results/',
                 '/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/unified_paper/results/',
                 '/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/seven_family_100tb_1pb_20261029/results/')
        def ok(loc):
            ps = [str(x) for x in (loc if isinstance(loc, tuple) else (loc,))]
            return bool(ps) and all(x.startswith(local) or (x.startswith(str(hx) + '/') and Path(x).name in HXW_PERSAMPLE) for x in ps)
        for g in found:
            for n in [n for n in found[g] if not ok(locs.get((g, n), ''))]:
                del found[g][n]
    if os.environ.get('BOOTCELL') == '1':
        bootcell_filter(found, locs)
    stats = {}
    for g, cands in found.items():
        for n, cells in cands.items():
            names = dirnames(locs.get((g, n), ''))
            if readout != 'linear':
                # REG_READOUT=linear keeps the linear-probe regression (kNN/few-shot only for classification)
                swap = ('classification',) if os.environ.get('REG_READOUT') == 'linear' else ('classification', 'regression')
                for k in [k for k in cells if k[0] in swap]:
                    del cells[k]
                new = {k: v for k, v in readout_cells(names, readout).items() if k[0] in swap}
                cells.update(new)
                stats.setdefault(g, [0, 0])[0 if new else 1] += 1
            if clust5:
                loc = locs.get((g, n), '')
                c5 = clust5_cells(names, [x for x in (loc if isinstance(loc, tuple) else (loc,)) if x and not str(x).endswith('.csv')])
                for k in [k for k in cells if k[0] == 'clustering']:
                    if k in c5: cells[k] = c5[k]
                    else: del cells[k]
    print('readout', readout, 'clust5', clust5, 'candidates with/without readout:', stats, flush=True)
    return found, locs
