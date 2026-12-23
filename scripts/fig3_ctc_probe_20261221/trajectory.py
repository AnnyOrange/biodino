"""Reuse the locked tracking model and optimizer with crop embeddings. No ID is an input feature."""
import os, json,sys,pickle,math
from pathlib import Path
import torch,numpy as np
from design import work,sets,models,sha
import pilot
from scoring import score
from check_graph import check

def inputs(d,split,arm):
    name=d+'_'+split
    with open('objects/'+name+'.pkl','rb') as f:
        frames=pickle.load(f)
    with np.load('objects/'+name+'.truth.npz') as old,np.load('truth/'+name+'.npz') as crop:
        assert np.array_equal(old['keys'],crop['keys'])
        assert np.allclose(np.concatenate([f.coords for f in frames]),crop['coords'],atol=.0001)
        digest=str(crop['digest'])
        archive=str(old['archive_sha'])
    with np.load('features/'+arm+'/'+name+'.npz') as z:
        assert str(z['tag'])==arm and str(z['digest'])==digest
        assert str(z['protocol'])==sha('code/PROTOCOL.md') and str(z['extract_sha'])==sha('code/embed_cells.py')
        x=z['x']
        assert len(x)==sum(map(len,frames)) and np.isfinite(x).all()
        meta=dict(channels=x.shape[1],extract=str(z['extract_sha']),protocol=str(z['protocol']),
                  loader=str(z['loader']),data_sha=archive)
    bank=torch.as_tensor(x,device='cuda')
    bank=(torch.nn.functional.normalize(bank.float(),dim=1)*math.sqrt(x.shape[1])).half()
    return frames,bank,meta

def main(d,arm,seed):
    assert arm in models and d in sets and seed in range(8)
    baseline=Path('pilot',d,'none',str(seed),'result.json')
    ref=json.loads(baseline.read_text())
    assert sha(pilot.__file__)==ref['pilot_sha']
    dst=Path('pilot',d,arm,str(seed))
    dst.mkdir(exist_ok=False,parents=True)
    pilot.inputs=inputs
    net,proj,meta,draws=pilot.train(d,arm,seed,pilot.STEPS)
    assert ref['paired_draws']==draws and ref['model']==net.config and ref['metadata']['data_sha']==meta['data_sha']
    torch.save({'net':net.state_dict(),'proj':proj.state_dict()},dst/'final.pt')
    edges=pilot.infer(d,arm,net,proj,meta)
    np.save(dst/'edges.npy',edges)
    result=dict(dataset=d,arm=arm,seed=seed,train='02',evaluate='01',updates=pilot.STEPS,batch=pilot.BATCH,
                metadata=meta,paired_draws=draws,model=net.config,pilot_sha=sha(pilot.__file__),
                wrapper_sha=sha(__file__),**score(d,edges))
    tmp=dst/'result.tmp'
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    check(tmp)
    tmp.replace(dst/'result.json')
    print('audit passed',arm,d,seed)
if __name__=='__main__':
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
