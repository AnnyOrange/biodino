#!/usr/bin/env python3
"""2026-12-18 fig2 scaling: clustering NMI averaged over MiniBatchKMeans seeds 0-4 (seed0 alone is very noisy:
L ck39039 vs neighbours jump up to 8 NMI).  Same solver/feature cache as the v4 runner
(retrieval_clustering.clustering_metrics on the retained features.npz); seed0 reproduces the stored result.
Usage: scaling_clustering5_20261218.py <out_dir> <results_dir> [<results_dir> ...]   (model dirs)
Writes <out_dir>/<model>/<dataset>.json; never touches the source results."""
import json, os, sys
PY = '/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python'
if sys.executable != PY: os.execv(PY, [PY, '-u', __file__, *sys.argv[1:]])
from pathlib import Path
sys.path.insert(0, '/mnt/huawei_deepcad/dinov3')
import numpy as np
from dinov3.eval.bio_frozen_eval.retrieval_clustering import clustering_metrics
DS = ('crc-val-he-7k', 'hpa-subcellular', 'lc25000', 'nct-crc-he-100', 'nct-crc-he-1k', 'rxrx1-cross', 'rxrx3-core')
out = Path(sys.argv[1])
for src in map(Path, sys.argv[2:]):
    for ds in DS:
        f = src / 'retrieval_clustering' / ds / 'features.npz'
        t = out / src.name / f'{ds}.json'
        a = out / src.name / f'{ds}.assign.npz'   # cluster assignments (for the bootstrap); SAVE_ASSIGN=1 recomputes when missing
        if not f.exists() or (t.exists() and (a.exists() or os.environ.get('SAVE_ASSIGN') != '1')): continue
        z = np.load(f, allow_pickle=True); x, y = z['features'], z['labels']
        res = [clustering_metrics(x.copy(), y, seed=s, silhouette_seed=0, return_assignments=True) for s in range(5)]
        rows = [r[0] for r in res]
        a.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a, labels=y, clusters=np.stack([r[1] for r in res]).astype(np.int16),
                            paths=z['paths'] if 'paths' in z.files else np.array([]))
        stored = json.loads((src / 'retrieval_clustering' / ds / 'seed0' / 'clustering_result.json').read_text())['metrics']['nmi'] \
            if (src / 'retrieval_clustering' / ds / 'seed0' / 'clustering_result.json').exists() else None
        t.parent.mkdir(parents=True, exist_ok=True)
        t.write_text(json.dumps(dict(model=src.name, dataset=ds, nmi=[r['nmi'] for r in rows], ari=[r['ari'] for r in rows],
                                     nmi_mean=float(np.mean([r['nmi'] for r in rows])), stored_seed0_nmi=stored,
                                     features=str(f)), indent=1))
        print(src.name, ds, round(float(np.mean([r['nmi'] for r in rows])), 4), 'seed0', round(rows[0]['nmi'], 4), 'stored', stored, flush=True)
