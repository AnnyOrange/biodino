"""Matched normal-reference and time probes. Only normal training frames enter fits."""
import csv, json, sys
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import r2_score,roc_auc_score
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize

W=Path(__file__).resolve().parent
rows=json.loads((W/'sample.json').read_text())
f=np.array([r['frame'] for r in rows])
d=np.array([r['group'][:6] for r in rows])
y=np.array([r['label'] for r in rows])
k=np.array([r['group']+'#'+r['embryo'] for r in rows])
test=np.array([r['split']=='test' for r in rows])
ref=(~test)&(y==0)
assert not set(k[test])&set(k[ref])
dates=sorted(set(d[ref]))
def write(path,data):
    with open(W/path,'w') as stream:
        wr=csv.DictWriter(stream,list(data[0]))
        wr.writeheader()
        wr.writerows(data)
def fit(x,train,valid,alpha):
    return Ridge(alpha=alpha,solver='cholesky').fit(x[train],f[train]).predict(x[valid])
def run(model):
    z=np.load(W/(model+'.npz'))
    assert z['ids'].tolist()==[r['sample_id'] for r in rows]
    x=normalize(z['x'].astype(float))
    print(model,x.shape,'date holdout')
    outcomes=[]
    metrics=[]
    distances=[]
    byframe=[]
    for date in dates:
        train=ref&(d!=date)
        tgt=test&(d==date)&(y==0)
        candidates=[.001,.01,.1,1.,10.]
        def error(a):
            return np.mean([np.abs(f[train&(d==t)]-fit(x,train&(d!=t),train&(d==t),a)).mean()
                            for t in dates if t!=date])
        alpha=min(candidates,key=error)
        pred=fit(x,train,tgt,alpha)
        for idx,p in zip(np.flatnonzero(tgt),pred):
            outcomes.append(dict(date=date,embryo=k[idx],frame=f[idx],sample_id=rows[idx]['sample_id'],pred=p))
        rho=[spearmanr(f[tgt][k[tgt]==e],pred[k[tgt]==e]).statistic for e in set(k[tgt]) if sum(k[tgt]==e)>=3]
        metrics.append(dict(date=date,n=tgt.sum(),embryos=len(set(k[tgt])),alpha=alpha,
                            mae_hours=np.abs(f[tgt]-pred).mean()/12,r2=r2_score(f[tgt],pred),rho=np.mean(rho)))
        for frame in sorted(set(f)):
            tr=train&(f==frame)
            v=test&(d==date)&(f==frame)
            center=normalize(x[tr].mean(0,keepdims=True))[0]
            dist=1-x[v]@center
            for i,b in zip(np.flatnonzero(v),dist):
                distances.append(dict(date=date,embryo=k[i],frame=frame,label=y[i],distance=b,sample_id=rows[i]['sample_id']))
            for c in [1,2]:
                mask=(y[v]==0)|(y[v]==c)
                if len(set(y[v][mask]))==2:
                    byframe.append(dict(date=date,frame=frame,label=c,normal=sum(y[v]==0),cases=sum(y[v]==c),
                                        auc=roc_auc_score(y[v][mask]==c,dist[mask])))
    for name,data in [('age',metrics),('pred',outcomes),('deviation',distances),('discrimination',byframe)]:
        write(model+'_'+name+'.csv',data)
    print(metrics)
    print('mean',[(name,np.mean([m[name] for m in metrics])) for name in ('mae_hours','r2','rho')])
    print('Nodal AUC',[round(np.mean([r['auc'] for r in byframe if r['frame']==a and r['label']==1]),3) for a in sorted(set(f))])
for model in sys.argv[1:]:
    run(model)
