"""Verify the held-out summary against the frozen settings and saved predictions."""
import csv,json
from pathlib import Path
import numpy as np
from experiment import OUT,ROOT,MODELS,LOCK,sha,core
from rerank import LOCK2
from prepare import PILOT
from prepare_external import domains
from link import Scene,trajectories
from evaluate import Reference
from report import REPORT


def audit():
    direct=json.loads(LOCK.read_text())
    rank=json.loads(LOCK2.read_text())
    assert core()==direct['code'] and sha(LOCK)==rank['parent']
    rows=list(csv.DictReader((REPORT/'linking_02.csv').open()))
    verified=set()
    for tag,ds in {'pilot':PILOT,'extra9':domains[:9],'extrabf':domains[9:11],'extra3d':domains[11:]}.items():
        meta=json.loads((OUT/f'{tag}_metadata.json').read_text())
        assert meta['lock']==sha(LOCK) and set(meta['data'])==set(ds)
        for d in ds:
            fn=d+'_02.npz'
            provenance=meta['data'][d]
            pack=ROOT/'inputs'/fn
            truth=ROOT/'truth'/fn
            assert sha(pack)==provenance['input_hash'] and sha(truth)==provenance['reference']
            scene=Scene(pack)
            ref=Reference(scene,truth)
            for m in MODELS:
                assert sha(ROOT/'scores'/m/fn)==provenance[m]['file_hash']
                for k in ['config_hash','weight_id']:
                    assert provenance[m][k]==direct['data'][PILOT[0]][m][k]
            for r in rows:
                m=r['model']
                if r['domain']!=d or m not in MODELS+['geometry']:
                    continue
                method=r['method']
                mode=r['protocol']
                key=(d,m,mode,method)
                assert key not in verified
                locked=direct if method=='add' else rank
                if m!='geometry':
                    params=locked['shared'] if mode=='shared' else locked['individual'][m]
                    assert [r['feature'],float(r['weight'])]==params
                folder=tag if method=='add' else 'rerank_'+tag
                with np.load(OUT/'predictions'/folder/mode/m/fn) as f:
                    prev,division=f['prev'],f['division']
                    assert np.all(prev<np.arange(len(prev)))
                    connected=prev>=0
                    degree=np.bincount(prev[connected])
                    assert np.all(degree<=2)
                    assert np.all((degree[prev[connected]]==2)==division[connected])
                    assert ref.score(scene,(prev,division))==float(r['LNK_local'])
                    assert int(r['ref_edges'])==ref.n_edges
                    assert abs((float(r['LNK_local'])+float(r['BIO2_local']))/2-float(r['OP_CLB2_local']))<1e-12
                    assert np.isfinite([float(r[k]) for k in ['CT','TF','observed_link_F1']]).all()
                verified.add(key)
            print(d,sum(k[0]==d for k in verified),'rows checked',flush=True)
    assert len(verified)==16*13
    print('PASS',len(verified),'verified predictions',flush=True)


if __name__=='__main__':
    audit()
