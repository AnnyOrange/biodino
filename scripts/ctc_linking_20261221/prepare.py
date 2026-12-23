"""Create model-independent candidate edges and masks. TRA is written separately for scoring only."""
import io
import json
from pathlib import Path
import argparse
import zipfile
import cv2
import numpy as np
import tifffile
from scipy.spatial import cKDTree

cv2.setNumThreads(1)
PILOT = ['DIC-C2DH-HeLa','Fluo-N2DL-HeLa']
MANIFEST = Path("outputs/02_eval_inputs/formal_v3/ctc/split_manifest.jsonl")
ROOT = Path("outputs/02_eval_runs/ctc_linking_20261221")


def dump(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **values)
    tmp.replace(path)


def detections(mask, base, grid):
    # First occupied voxel gives an ordering independent of all original IDs.
    flat = mask.ravel()
    idx, = np.nonzero(flat)
    labels, first = np.unique(flat[idx], return_index=True)
    order = labels[np.argsort(first)]
    lut = np.zeros(int(flat.max()) + 1, np.int32)
    lut[order] = np.arange(1, len(order) + 1)
    ids = lut[flat[idx]] - 1
    count = np.bincount(ids).astype(np.float64)
    axes = np.unravel_index(idx, mask.shape)
    center = np.column_stack([np.bincount(ids, a)/count for a in axes])
    # Project area onto detector plane, retain z for centroid displacement and 3-D IoU.
    h,w = mask.shape[-2:]
    if len(axes) == 3:
        area = np.bincount(np.unique(ids.astype('int64')*h*w + idx%(h*w))//(h*w))
    else:
        area = count
    diam = 2*np.sqrt(area/np.pi)
    gy,gx = grid
    patch = ((2*axes[-2]+1)*gy//(2*h))*gx + (2*axes[-1]+1)*gx//(2*w)
    key, mass = np.unique(ids*(gy*gx)+patch, return_counts=True)
    row, col = np.divmod(key,gy*gx)
    pool = np.column_stack([row+base, col, mass/count[row]])
    return lut[mask], count, center, diam, pool


def edges(last, now, base):
    prev, a, u, du = last
    mask, b, v, dv = now
    # sparse_matrix.nonzero skips stationary objects; use stored indices instead.
    pairs = cKDTree(u).sparse_distance_matrix(cKDTree(v),
            2.5*max(du.max(initial=0),dv.max(initial=0)), output_type='coo_matrix')
    i,j = pairs.row, pairs.col
    dist = pairs.data / ((du[i]+dv[j])*.5)
    ok = dist <= 2.5
    i,j,dist = i[ok],j[ok],dist[ok]
    hit = (prev>0)&(mask>0)
    codes, cnt = np.unique((prev[hit].astype('int64')-1)*len(b)+mask[hit]-1,return_counts=True)
    common = np.zeros(len(i))
    if len(codes):
        keys = i.astype('int64')*len(b)+j
        ix = np.searchsorted(codes,keys).clip(max=len(codes)-1)
        common = cnt[ix]*(codes[ix]==keys)
    iou = common/(a[i]+b[j]-common)
    return np.column_stack([i+base-len(a),j+base,dist,iou])


def match_gt(seg, gt, n):
    # Strict majority of a TRA marker must fall in exactly one candidate.
    assert gt.shape==seg.shape
    pick = gt>0
    ref = gt[pick].astype('int64')
    sizes = np.bincount(ref)
    code,mass = np.unique(ref*(n+1)+seg[pick],return_counts=True)
    ref,obj = np.divmod(code,n+1)
    ok = (mass*2>sizes[ref]) & (obj>0)
    mapping = np.zeros(n,np.int32)
    assert len(np.unique(obj[ok])) == ok.sum(), "non-unique marker"
    mapping[obj[ok]-1] = ref[ok]
    return mapping


def prepare(domain, archive, seq):
    name = domain+'_'+seq+'.npz'
    inp = ROOT/'inputs'/name
    truth = ROOT/'truth'/name
    if inp.exists() and truth.exists():
        return
    prefix = domain+'/'+seq
    with zipfile.ZipFile(archive) as z:
        masks = sorted(s for s in z.namelist() if s.startswith(prefix+'_ERR_SEG/mask') and s.endswith('.tif'))
        def read(s):
            return tifffile.imread(io.BytesIO(z.read(s))).squeeze()
        pools, nodes, links, targets, imgs = [], [], [], [], []
        ptr = [0]
        for t,key in enumerate(masks):
            suffix = key.rsplit('mask',1)[1]
            assert int(suffix[:-4])==t
            seg = read(key)
            raw = read(prefix+'/t'+suffix)
            assert raw.shape==seg.shape and seg.ndim in (2,3)
            plane = raw if raw.ndim==2 else raw.max(axis=0)
            h,w = plane.shape
            gy,gx = [max(1,round(32*s/max(h,w))) for s in [h,w]]
            lo,hi = np.percentile(plane,[1,99])
            im = np.clip((plane.astype('float32')-lo)/max(hi-lo,1e-6),0,1)
            imgs.append(np.rint(cv2.resize(im,(gx*16,gy*16),interpolation=cv2.INTER_AREA)*255).astype('uint8'))
            relabeled, count, center, diam, pool = detections(seg, ptr[-1], (gy,gx))
            now = relabeled,count,center,diam
            if t:
                links.append(edges(last,now,ptr[-1]))
            last = now
            nodes.append(np.column_stack([count,diam,center]))
            pools.append(pool)
            ptr.append(ptr[-1]+len(count))
            gt = read(prefix+'_GT/TRA/man_track'+suffix)
            targets.append(match_gt(relabeled,gt,len(count)))
        tracks = np.loadtxt(io.BytesIO(z.read(prefix+'_GT/TRA/man_track.txt')),dtype=np.int64,ndmin=2)
        y = np.concatenate(targets)
        e = np.concatenate(links)
        dump(truth, tracks=tracks, mapping=y)
        dump(inp, ptr=np.array(ptr), images=np.stack(imgs), pool=np.concatenate(pools).astype('float32'),
             nodes=np.concatenate(nodes).astype('float32'), pairs=e[:,:2].astype('int32'), geom=e[:,2:].astype('float32'))
        print(name, len(imgs),'frames',len(y),'detections',sum(y==0),'unmatched',len(e),'edges',inp.stat().st_size,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('domains',nargs='*')
    args = p.parse_args()
    data = {r['domain']:r['archive'] for r in map(json.loads,MANIFEST.open()) if r['role']=='test'}
    for domain in args.domains or PILOT:
        for seq in ('01','02'):
            prepare(domain,data[domain],seq)
