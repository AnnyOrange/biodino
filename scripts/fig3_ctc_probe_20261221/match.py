"""Untrained matching readout. Original track IDs determine eligibility and correctness only."""
from design import work,sets,models,sha,Path
import numpy as np,sys,json,hashlib,time

def unit(v):
    z=v.astype('float32')
    return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-10)

def credit(sim,target):
    best=sim.max(axis=1)
    equal=sim==best[:,None]
    return equal[np.arange(len(target)),target]/equal.sum(axis=1)

def score(d,model):
    name=d+'_01.npz'
    with np.load(work/'truth'/name) as t:
        keys,xy,digest=t['keys'],t['coords'],str(t['digest'])
    with np.load(work/'inputs'/name) as inp:
        ptr=inp['ptr']
        assert str(inp['digest'])==digest
        if model=='pixels':
            # exact cosine on flattened original crops
            x=inp['pixels']
    if model in models:
        with np.load(work/'features'/model/name) as f:
            assert str(f['tag'])==model and str(f['digest'])==digest
            assert str(f['protocol'])==sha(work/'code/PROTOCOL.md')
            x=unit(f['x'])
            assert len(x)==len(keys)
    assert len(keys)==ptr[-1]
    results=[]
    for frame,(i,j,k) in enumerate(zip(ptr,ptr[1:],ptr[2:])):
        if k-j<2:continue
        assert np.all(keys[i:j,0]==frame) and np.all(keys[j:k,0]==frame+1)
        _,a,b=np.intersect1d(keys[i:j,1],keys[j:k,1],assume_unique=True,return_indices=True)
        if not len(a):continue
        if model=='centroid':
            sim=-np.square(xy[i+a,None,:]-xy[None,j:k,:]).sum(2)
        elif model=='pixels':
            sim=unit(x[i+a].reshape(len(a),-1))@unit(x[j:k].reshape(k-j,-1)).T
        else:
            sim=x[i+a]@x[j:k].T
        assert np.isfinite(sim).all()
        results.append(np.column_stack((i+a,j+b,np.full(len(a),k-j),credit(sim,b))))
    u=np.concatenate(results)
    data=dict(model=model,dataset=d,sequence='01',n=int(len(u)),n_available=int(ptr[-2]),
        tracks=int(len(np.unique(keys[u[:,0].astype(int),1]))),chance=float(np.mean(1/u[:,2])),
        top1=float(np.mean(u[:,3])),pixel_sha=digest,query_sha=hashlib.sha256(u[:,:3].astype('<i8').tobytes()).hexdigest(),
        scoring_sha=sha(__file__),protocol=sha(work/'code/PROTOCOL.md'))
    out=work/'scores'/model
    out.mkdir(exist_ok=True,parents=True)
    dest=out/(d+'.json')
    assert not dest.exists()
    np.savez_compressed(out/(d+'.npz'),query=u[:,0].astype('int32'),hit=u[:,3])
    dest.with_suffix('.tmp').write_text(json.dumps(data,indent=2))
    dest.with_suffix('.tmp').replace(dest)
    print('scored',model,d,len(u),flush=True)
if __name__=='__main__':
    assert np.allclose(credit(np.array([[1,1,0],[5,0,1],[1,1,1]]),np.array([1,2,0])),[.5,0,1/3])
    for model in sys.argv[1:]:
        assert model in models+['centroid','pixels']
        for d in sets:
            if model in models:
                feat=work/'features'/model/(d+'_01.npz')
                while not feat.exists():
                    if (work/'STOP').exists() or (work/'logs'/(model+'.failure')).exists():
                        raise RuntimeError('interrupted')
                    time.sleep(15)
            score(d,model)
