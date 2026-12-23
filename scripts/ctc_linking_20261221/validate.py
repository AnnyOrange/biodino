"""Independent, read-only sanity checks for prepared inputs, scores and pilot predictions."""
import json
from pathlib import Path
import numpy as np
from experiment import Case,LOCK,MODELS,OUT,PILOT,ROOT,core,sha
from prepare import detections
from rerank import LOCK2
from link import Scene,trajectories
from evaluate import Reference

def check():
    dev=json.loads(LOCK.read_text())
    assert core()==dev['code']
    assert sha(OUT/'search_01.csv')==dev['search_sha256']
    r=json.loads(LOCK2.read_text())
    assert sha(LOCK)==r['parent'] and sha(OUT/'rerank_search_01.csv')==r['search']
    # Empty frames and arbitrary sparse instance IDs must not change the input data.
    rng=np.random.default_rng(782)
    for shape in [(128,160),(5,96,80)]:
        z=rng.integers(0,4,size=shape,dtype=np.uint16)
        other=np.array([0,603,18,75],np.uint16)[z]
        for a,b in zip(detections(z,0,(8,10)),detections(other,0,(8,10))):
            np.testing.assert_array_equal(a,b)
        empty=detections(np.zeros_like(z),0,(8,10))
        assert not len(empty[1])
    for d in PILOT:
        c=Case(d,'02',MODELS)
        assert c.provenance==json.loads((OUT/'pilot_metadata.json').read_text())['data'][d]
        for model in MODELS:
            for k in ('weight_id','config_hash'):
                assert c.provenance[model][k]==dev['data'][d][model][k]
        values=[c.data[m] for m in MODELS]
        assert all(not np.array_equal(values[i],values[j]) for i in range(3) for j in range(i))
        for method in ('pilot','rerank_pilot'):
            for p in (OUT/'predictions'/method).glob('*/*/'+d+'_02.npz'):
                with np.load(p) as t:
                    prev,split=t['prev'],t['division']
                    ids,tracks=trajectories(c.scene,prev,split)
                    np.testing.assert_array_equal(ids,t['ids'])
                    np.testing.assert_array_equal(tracks,t['tracks'])
                    assert np.all(prev<np.arange(len(prev)))
                    active=prev>=0
                    degree=np.bincount(prev[active])
                    assert np.all(degree<=2)
                    assert np.all((degree[prev[active]]==2)==split[active])
    for p in sorted((ROOT/'inputs').glob('*_02.npz')):
        s=Scene(p)
        ref=Reference(s,ROOT/'truth'/p.name)
        perfect=(np.maximum(ref.prev,ref.parent),ref.parent>=0)
        assert ref.score(s,perfect)==1
        assert ref.score(s,(np.full_like(ref.prev,-1),np.zeros_like(ref.prev,bool)))==0
        print(p.name,'matched',len(ref.m),'reference edges',ref.n_edges,flush=True)
    print('PASS',flush=True)


if __name__=='__main__':
    check()
