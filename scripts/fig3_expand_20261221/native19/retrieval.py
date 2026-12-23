"""Evaluate frozen features. Input npz keys are paths, features, model, labels."""
from pathlib import Path
import argparse, csv, json
import numpy as np

def unit(x):
    x = x.astype('float32')
    n = np.linalg.norm(x, axis=1, keepdims=True)
    assert np.all(np.isfinite(n) & (n > 0))
    return x / n

def score(data, models, output):
    files = [r['filename'] for r in data]
    assert len(files)==len(set(files))
    keys, rows = np.unique([r['group'] for r in data],return_inverse=True)
    def col(name):
        d = {}
        for i,r in zip(rows,data):
            assert d.setdefault(i,r[name]) == r[name]
        return np.array([d[i] for i in range(len(keys))])
    y, cluster = col('label'), col('cluster')
    valid = ~np.eye(len(keys),dtype=bool)
    for k in ['source','batch','context']:
        a = col(k)
        if a[0]:
            sets = [set(i.split('|')) for i in a]
            valid &= np.array([[s.isdisjoint(t) for t in sets] for s in sets])
    pos = valid & (y[:,None] == y)
    mask = pos.any(1)
    n, m = valid.sum(1)[mask],pos.sum(1)[mask]
    yy, cc = y[mask], cluster[mask]
    classes, ix = np.unique(yy,return_inverse=True)
    clusters, ci = np.unique(cc,return_inverse=True)
    def macro(a):
        return np.mean(np.bincount(ix,weights=a)/np.bincount(ix))
    # Random rank expectation conditional on each query's actual eligible gallery.
    h = np.cumsum(1/np.arange(1,n.max()+1))[n-1]
    eap = (h + (m-1)/(n-1)*(n-h))/n
    rng = np.random.default_rng(20261222)
    if len(clusters)==len(yy):
        # Stratify singleton gene query clusters by location to retain rare classes.
        b = np.zeros((2000,len(clusters)))
        for c in range(len(classes)):
            ids = ci[ix==c]
            b[:,ids] = rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),2000)
    else:
        b = rng.multinomial(len(clusters), np.full(len(clusters),1/len(clusters)),2000)
    weights = b[:,ci].astype(float)
    for c in range(len(classes)):
        idx = ix==c
        den = weights[:,idx].sum(axis=1,keepdims=True)
        weights[:,idx] /= np.where(den, den, np.nan)
    weights /= len(classes)
    report = dict(images=len(data),groups=len(keys),eligible=int(mask.sum()),classes=len(classes),
                  query_clusters=len(clusters), gallery_range=[int(n.min()),int(n.max())],
                  random_map=100*macro(eap),random_hit1=100*macro(m/n),results=[])
    print(json.dumps(report),flush=True)
    output.mkdir(parents=True,exist_ok=True)
    for name, path in models:
        with np.load(path) as a:
            assert str(a['model']) == name
            paths = a['paths']
            lut = {Path(p).name:i for i,p in enumerate(paths)}
            assert len(lut)==len(paths)
            inds = [lut[f] for f in files]
            assert np.array_equal(a['labels'][inds], [int(r['code']) for r in data])
            feats = unit(a['features'][inds])
        x = np.zeros((len(keys),feats.shape[1]),dtype='float32')
        np.add.at(x,rows,feats)
        x = unit(x)
        scores = np.where(valid[mask], x[mask]@x.T,-np.inf)
        order = np.argsort(-scores,axis=1,kind='stable')
        rel = np.take_along_axis(pos[mask],order,axis=1)
        sorted_scores = np.take_along_axis(scores,order,axis=1)
        ties = (sorted_scores[:,1:]==sorted_scores[:,:-1]) & np.isfinite(sorted_scores[:,1:])
        # Precision at the end of each tied block (non-interpolated AP).
        precision = np.cumsum(rel,axis=1)/np.arange(1,len(keys)+1)
        hit = rel[:,0].astype(float)
        for i in np.where(ties.any(axis=1))[0]:
            ends = np.r_[np.where(~ties[i])[0], len(keys)-1]
            precision[i] = precision[i,ends[np.searchsorted(ends,np.arange(len(keys)))]]
            hit[i] = precision[i,0]
        ap = (precision*rel).sum(1)/m
        draws = weights@ap*100
        row = dict(model=name,macro_map=100*macro(ap),macro_hit1=100*macro(hit),
                   map_sd=np.nanstd(draws,ddof=1),map_ci=np.nanpercentile(draws,[2.5,97.5]).tolist(),
                   ties_at_top=int(ties[:,0].sum()),valid_draws=int(np.isfinite(draws).sum()))
        report['results'].append(row)
        print(json.dumps(row),flush=True)
        np.savez_compressed(output/(name+'.npz'),query=keys[mask],label=yy,cluster=cc,
                            positives=m,gallery=n,hit=hit,ap=ap,draws=draws,top=keys[order[:,0]])
        (output/'scores.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('manifest',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('models',nargs='+',help='model_id=/path/to/features.npz')
    args = p.parse_args()
    with args.manifest.open() as f:
        score(list(csv.DictReader(f)),[s.split('=',1) for s in args.models],args.out)
