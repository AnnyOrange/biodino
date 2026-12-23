"""Verify partition order and independently re-score adjacent identities from saved features."""
import hashlib
import json
from pathlib import Path
import numpy as np

def replay(base,tag,name):
    dataset=name[:-7]
    score=base/'scores'/tag/dataset
    with np.load(base/'truth'/name) as f:
        keys=f['keys']
    with np.load(base/'inputs'/name) as f:
        ends=f['ptr']
    with np.load(base/'features'/tag/name) as f:
        a=f['x'].astype(np.float32)
    with np.load(score.with_suffix('.npz')) as f:
        expected=dict(zip(f['query'].tolist(),f['hit'].tolist(),strict=True))
    assert len(keys)==len(a)==ends[-1]
    a/=np.sqrt(np.sum(a*a,axis=1,keepdims=True))
    assert np.isfinite(a).all()
    total=ties=0
    for t,(i,j,k) in enumerate(zip(ends,ends[1:],ends[2:])):
        if k-j<2:
            continue
        # Reverse candidate order. Find eligible links by explicit ID, with no row-alignment assumption.
        dest={v:pos for pos,(f,v) in enumerate(keys[j:k][::-1]) if f==t+1}
        assert len(dest)==k-j
        valid=[(ii,dest[v]) for ii,(f,v) in enumerate(keys[i:j],start=i) if f==t and v in dest]
        if not valid:
            continue
        q,y=map(np.asarray,zip(*valid))
        scores=a[q]@np.ascontiguousarray(a[j:k][::-1]).T
        winners=(scores==scores.max(1)[:,None])
        counts=winners.sum(1)
        credits=winners[np.arange(len(q)),y]/counts
        assert np.array_equal(credits,[expected.pop(v) for v in q]),(tag,dataset)
        total+=len(q)
        ties+=int(np.sum(counts>1))
    assert not expected
    return dict(queries=total,tied_queries=ties)

for tag in ['ck24575','ck25599']:
    base=Path(tag)
    manifest=json.loads((base/'manifest.json').read_text())
    audit={}
    for name,info in manifest['files'].items():
        if not name.endswith('_01.npz'):
            continue
        with np.load(base/'inputs'/name) as f:
            pixels=f['pixels']
        with np.load(base/'features'/tag/name) as f:
            features=f['x']
        assert len(pixels)==len(features)==info['limits'][-1]
        for i,(l,r) in enumerate(zip(info['limits'],info['limits'][1:])):
            assert hashlib.sha256(memoryview(pixels[l:r])).hexdigest()==info['digests'][i]
            shard=base/f'part{i}'/'features'/tag/name
            if shard.exists():
                with np.load(shard) as f:
                    assert np.array_equal(features[l:r],f['x'])
        if (base/'verified_merge.json').is_file():
            proof=json.loads((base/'verified_merge.json').read_text())['files'][name]
            assert proof['features']==hashlib.sha256(memoryview(features)).hexdigest()
            assert proof['pixels']==hashlib.sha256(memoryview(pixels)).hexdigest()
        del pixels,features
        audit[name]=replay(base,tag,name)
    assert len(audit)==8 and sum(r['queries'] for r in audit.values())==95559
    (base/'replay.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(tag,'all matched; tied queries',sum(r['tied_queries'] for r in audit.values()),flush=True)
