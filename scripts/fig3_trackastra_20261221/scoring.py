"""Score predicted links only after they have been fixed. All vertices are supplied."""
import numpy as np
from ctc_metrics.metrics.technical.lnk import lnk
from ctc_metrics.metrics.biological.ct import ct
from ctc_metrics.metrics.biological.tf import tf

def truth(d):
    with np.load('objects/'+d+'_01.truth.npz') as f:
        keys,tracks=f['keys'],f['tracks']
    ids={tuple(key):i for i,key in enumerate(keys)}
    end={k:b for k,a,b,p in tracks}
    ref={}
    for k,a,b,p in tracks:
        for t in range(a,b):
            ref[ids[t,k],ids[t+1,k]]=False
        if p:
            ref[ids[end[p],p],ids[a,k]]=True
    return keys, tracks, ref

def score(d,edges):
    keys,tracks,ref=truth(d)
    n=len(keys)
    t=keys[:,0]
    assert np.all((edges>=0)&(edges<n))
    src,dst=edges.T
    assert len(np.unique(dst))==len(dst) and np.all(t[dst]>t[src])
    degree=np.bincount(src,minlength=n)
    assert degree.max()<=2
    pred={(i,j): (degree[i]>1 or t[j]>t[i]+1) for i,j in edges}
    ed=len(pred.keys()-ref.keys())
    ea=len(ref.keys()-pred.keys())
    ec=sum(int(pred[e]!=ref[e]) for e in pred.keys()&ref.keys())
    acc=lnk(ED=ed,EA=ea,EC=ec,num_edges=len(ref))
    prev=np.full(n,-1,int)
    prev[dst]=src
    ids=np.zeros(n,int)
    comp=[]
    for i,j in enumerate(prev):
        if j<0 or pred[j,i]:
            ids[i]=len(comp)+1
            comp.append([ids[i],t[i],t[i],0 if j<0 else ids[j]])
        else:
            ids[i]=ids[j]
            comp[ids[i]-1][2]=t[i]
    original=[[] for _ in range(t.max()+1)]
    mapped=[[] for _ in original]
    for (frame,k),l in zip(keys,ids):
        original[frame].append(k)
        mapped[frame].append(l)
    return dict(LNK=acc,CT=ct(np.asarray(comp),tracks,original,original,mapped),
                TF=tf(tracks,original,original,mapped),ED=ed,EA=ea,EC=ec,
                n_ref_edges=len(ref),n_pred_edges=len(edges),n_objects=n,
                n_ref_tracks=len(tracks),n_pred_tracks=len(comp))

if __name__=='__main__':
    for d in ['DIC-C2DH-HeLa','Fluo-N2DL-HeLa']:
        ref=truth(d)[2]
        ideal=score(d,np.array(list(ref)))
        empty=score(d,np.empty((0,2),int))
        print(d,ideal,'empty LNK',empty['LNK'])
        assert all(abs(ideal[k]-1)<1e-6 for k in ['LNK','CT','TF']) and empty['LNK']==0
