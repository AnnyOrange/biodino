from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import normalize
from sklearn.metrics import r2_score,mean_absolute_error
W=Path('outputs/02_eval_runs/twinnet_medaka_l_20261217')
T=Path('outputs/00_reports/fig4/embryonet/twinnet_medaka_temp_20261217')
d=pd.read_csv(T/'time_predictions.csv')
r=d[d.temp==28];x=normalize(np.load(W/'L28.npz')['x']);y=r.hpf.to_numpy()
def anchors(test,train,seed):
 rng=np.random.default_rng(seed)
 cand=np.stack([np.flatnonzero(train&(y==t)) for t in sorted(set(y))])
 sel=cand[np.arange(len(cand))[:,None],rng.random(cand.shape).argsort(axis=1)[:,:10]].ravel()
 return y[sel[(test@x[sel].T).argmax(axis=1)]]
a=np.zeros((len(d),10))
for temp,u in d.groupby('temp'):
 z=np.load(W/f'L{temp}.npz')
 assert np.all(z['ids'][:,0]==u.embryo)
 q=normalize(z['x'])
 for fold,k in u.groupby('fold'):
  i=np.flatnonzero(u.fold==fold)
  for s in range(10): a[k.index,s]=anchors(q[i],np.asarray(r.fold!=fold),s)
d['anchor0']=a[:,0];d['anchor_mean']=a.mean(1)
d[['temp','embryo','xy','hpf','anchor0','anchor_mean']].to_csv(T/'anchor_predictions.csv',index=False)
out=[]
for t,v in d[d.hpf<=18.5].groupby('temp'):
 slopes=np.polyfit(v.hpf,a[v.index],1)[0]
 out.append(dict(temp=t,mean_slope=slopes.mean(),sd_anchors=slopes.std(ddof=1),**{'seed'+str(j):w for j,w in enumerate(slopes)}))
pd.DataFrame(out).to_csv(T/'anchor_sensitivity.csv',index=False)
print(pd.DataFrame(out).iloc[:,:3].round(3).to_string(index=False))
print('anchor0',mean_absolute_error(y,a[r.index,0]),r2_score(y,a[r.index,0]))
