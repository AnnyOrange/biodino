"""Nuisance-feature control for the early Nodal separation on the medaka test archive (see PLAN.md)."""
import csv, json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, cv2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
cv2.setNumThreads(1)
CAMP = Path('/data_2/suxin/biodino_fig4_datasets/campaign/v2_paper')
OUT = Path(__file__).resolve().parent
BG = ['corner_mean', 'corner_sd', 'ring_mean', 'ring_sd', 'box_w', 'box_h', 'box_cx', 'box_cy']
PHOTO = ['img_mean', 'img_sd', 'p05', 'p25', 'p50', 'p75', 'p95']
WINDOWS = [(a, a + 49) for a in range(1, 451, 50)] + [(1, 250), (251, 450)]

def feats(r):
    v = cv2.imread(r['crop_path'], cv2.IMREAD_GRAYSCALE)
    assert v is not None and v.shape == (256, 256), r['crop_path']
    v = v.astype(np.float32)
    c = v[np.ix_(np.r_[0:24, 232:256], np.r_[0:24, 232:256])]
    ring = np.concatenate([v[:16].ravel(), v[-16:].ravel(), v[16:-16, :16].ravel(), v[16:-16, -16:].ravel()])
    x0, y0, x1, y1 = r['box']
    return [c.mean(), c.std(), ring.mean(), ring.std(), x1 - x0, y1 - y0, (x0 + x1) / 2, (y0 + y1) / 2,
            v.mean(), v.std(), *np.percentile(v, [5, 25, 50, 75, 95])]

def main():
    rows = [r for r in json.load(open(CAMP / 'medaka_manifest.json'))['rows'] if 1 <= r['frame'] <= 450]
    cache = OUT / 'nuisance_features.npz'
    if cache.exists():
        z = np.load(cache, allow_pickle=False); fid = z['sample_id'].tolist(); F = z['x']
        assert fid == [r['sample_id'] for r in rows]
    else:
        with ProcessPoolExecutor(int(os.environ.get('NPROC', 16))) as ex:
            F = np.array(list(ex.map(feats, rows, chunksize=256)), np.float32)
        np.savez(cache, sample_id=np.array([r['sample_id'] for r in rows]), x=F)
    test = [i for i, r in enumerate(rows) if r['split'] == 'test']
    tid = [rows[i]['sample_id'] for i in test]
    scores = {}
    for s in (17, 23, 42):
        z = np.load(CAMP / f'results/medaka/frozen_attn_reg/seed_{s}/predictions.npz')
        pos = {k: j for j, k in enumerate(z['sample_id'].tolist())}
        scores[f'L_{s}'] = z['tta'][[pos[k] for k in tid], 1]
    z = np.load(CAMP / 'results/medaka/official/predictions_selected.npz')
    pos = {k: j for j, k in enumerate(z['sample_id'].tolist())}
    scores['EmbryoNet'] = z['tta'][[pos[k] for k in tid], 1]
    assert all(len(v) == len(test) for v in scores.values())
    scores['BioPanoL'] = np.mean([scores[f'L_{s}'] for s in (17, 23, 42)], 0)
    y_all = np.array([r['label'] for r in rows]); frame = np.array([r['frame'] for r in rows])
    split = np.array([r['split'] for r in rows])
    cols = {'BG': [BG.index(c) for c in BG], 'BG+PHOTO': list(range(len(BG) + len(PHOTO)))}
    out, perdate = [], []
    for a, b in WINDOWS:
        win = (frame >= a) & (frame <= b) & (y_all != 2)
        tr = np.where(win & (split == 'train'))[0]
        for name, cix in cols.items():
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000))
            m.fit(F[tr][:, cix], y_all[tr])
            scores[f'nuis_{name}'] = np.full(len(test), np.nan)
            ti = np.array([i for i in test if win[i]])
            scores[f'nuis_{name}'][[test.index(i) for i in ti]] = m.predict_proba(F[ti][:, cix])[:, 1]
        emb = defaultdict(list)
        for j, i in enumerate(test):
            if win[i]:
                r = rows[i]; emb[(r['group'][:6], r['group'], r['embryo'])].append(j)
        keys = ['BioPanoL', 'EmbryoNet', 'nuis_BG', 'nuis_BG+PHOTO']
        for date in sorted({k[0] for k in emb}):
            ks = [k for k in emb if k[0] == date]
            yy = np.array([y_all[test[emb[k][0]]] for k in ks])
            if len(set(yy)) < 2:
                continue
            S = {n: np.array([scores[n][emb[k]].mean() for k in ks]) for n in keys}
            lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
            X = np.c_[np.ones(len(ks)), lg(S['nuis_BG+PHOTO'])]
            res = lg(S['BioPanoL']) - X @ np.linalg.lstsq(X, lg(S['BioPanoL']), rcond=None)[0]
            row = dict(start=a, end=b, date=date, n_normal=int((yy == 0).sum()), n_nodal=int((yy == 1).sum()),
                       n_wells=len({k[1] for k in ks}), n_train_frames=len(tr))
            row.update({f'auc_{n}': roc_auc_score(yy, S[n]) for n in keys})
            row['auc_BioPanoL_resid_on_nuis'] = roc_auc_score(yy, res)
            perdate.append(row)
    for a, b in WINDOWS:
        d = [r for r in perdate if r['start'] == a and r['end'] == b]
        agg = dict(start=a, end=b, n_dates=len(d))
        for k in [k for k in d[0] if k.startswith('auc_')]:
            agg[k] = float(np.mean([r[k] for r in d]))
        L, n1, n2, rs = agg['auc_BioPanoL'], agg['auc_nuis_BG'], agg['auc_nuis_BG+PHOTO'], agg['auc_BioPanoL_resid_on_nuis']
        agg['confounded_nuis_ge_0.8'] = max(n1, n2) >= 0.8
        agg['early_claim_supported'] = (L - max(n1, n2) >= 0.05) and rs >= 0.75 and not agg['confounded_nuis_ge_0.8']
        out.append(agg)
    for fn, t in [('confound_by_date.csv', perdate), ('confound_summary.csv', out)]:
        with open(OUT / fn, 'w', newline='') as f:
            w = csv.DictWriter(f, list(t[0])); w.writeheader(); w.writerows(t)
    for r in out:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

if __name__ == '__main__':
    main()
