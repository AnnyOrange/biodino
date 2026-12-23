"""Nested grouped time probe and out-of-temperature transfer. No temperature or time in model inputs."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize,StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.linalg import eigh
W=Path('outputs/02_eval_runs/twinnet_medaka_l_20261217')
T=Path('outputs/00_reports/fig4/embryonet/twinnet_medaka_temp_20261217')
def load(t):
 z=np.load(W/f'L{t}.npz');e,xy,f=z['ids'].T
 time=1+(f.astype(int)-1)/30
 d=pd.DataFrame(dict(temp=t,embryo=e,xy=xy,frame=f.astype(int),hpf=time))
 assert len(d)==len(d.drop_duplicates(['embryo','frame'])) and d.groupby('embryo').xy.nunique().max()==1
 return d,normalize(z['x'].astype(float))
d,x=load(28);g=d.xy.to_numpy();y=d.hpf.to_numpy();idx=np.arange(len(y))
assert len(d)==2208 and d.embryo.nunique()==46
K=x@x.T
alphas=np.array([1e-4,.001,.01,.1,1.,10.,100.])
ks=[1,5,10,20,50,100]
def allp(i,j):
 k=K[np.ix_(i,i)];b=K[np.ix_(j,i)]
 cm=k.mean(0)
 kc=k-cm[None,:]-cm[:,None]+cm.mean()
 bc=b-cm[None,:]-b.mean(1)[:,None]+cm.mean()
 lam,u=eigh(kc,check_finite=False)
 coef=(u.T@(y[i]-y[i].mean()))[:,None]/(lam[:,None]+alphas)
 pr=bc@(u@coef)+y[i].mean()
 nn=np.argsort(-b,axis=1)[:,:max(ks)]
 kn=np.cumsum(y[i][nn],axis=1)[:,np.array(ks)-1]/np.array(ks)
 return pr,kn
cv=[]
def select(i,tag):
 a=np.zeros((len(y),len(alphas)));k=np.zeros((len(y),len(ks)))
 for tr,va in GroupKFold(3).split(i,groups=g[i]):
  tr,va=i[tr],i[va]
  a[va],k[va]=allp(tr,va)
 ma=np.abs(y[i,None]-a[i]).mean(0);mk=np.abs(y[i,None]-k[i]).mean(0)
 for m,params,loss in [('ridge',alphas,ma),('knn',ks,mk)]:
  for par,err in zip(params,loss):cv.append(dict(outer=tag,method=m,parameter=par,inner_mae_h=err,chosen=par==params[loss.argmin()]))
 return ma.argmin(),mk.argmin()
def ctrl(t):
 a=np.load(W/f'{t}.npz')['x'].astype(np.float32)
 return np.column_stack([a.mean((1,2)),a.std((1,2))])
if not (W/'oof.npz').exists():
 oof=np.zeros((len(x),5));folds=np.zeros(len(x),int)
 c=ctrl(28)
 for h,(i,j) in enumerate(GroupKFold(5).split(idx,groups=g),1):
  assert not set(g[i])&set(g[j])
  ai,ki=select(i,h)
  r,k=allp(i,j)
  oof[j]=np.column_stack((r[:,ai],k[:,ki],k[:,ks.index(20)],make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(c[i],y[i]).predict(c[j]),np.full(len(j),y[i].mean())))
  folds[j]=h;print(h,alphas[ai],ks[ki],flush=True)
 ai,ki=select(idx,'full28')
 pd.DataFrame(cv).to_csv(T/'tuning.csv',index=False)
 np.savez(W/'oof.npz',oof=oof,folds=folds,ai=ai,ki=ki)
p=np.load(W/'oof.npz');ai=int(p['ai']);ki=int(p['ki'])
d['fold']=p['folds'];methods=['ridge','knn','knn20','brightness_contrast','constant']
d[methods]=p['oof']
out=[]
for m in methods:
 out.append(dict(method=m,n=len(y),mae_h=mean_absolute_error(y,d[m]),r2=r2_score(y,d[m]),median_within_embryo_rho=np.median([spearmanr(u.hpf,u[m]).statistic for _,u in d.groupby('embryo')]) if m!='constant' else np.nan))
tab=pd.DataFrame(out);print(tab.to_string(index=False));tab.to_csv(T/'time_metrics.csv',index=False)
model=Ridge(alpha=alphas[ai],solver='cholesky').fit(x,y)
print('full',alphas[ai],ks[ki],flush=True)
frames=[d]
for f in sorted(W.glob('L??.npz')):
 t=int(f.stem[1:])
 if t==28:continue
 a,z=load(t);a['fold']=0;a['ridge']=model.predict(z)
 nn=np.argsort(-(z@x.T),axis=1)
 for m,k in [('knn',ks[ki]),('knn20',20)]:a[m]=y[nn[:,:k]].mean(1)
 frames.append(a)
df=pd.concat(frames,ignore_index=True)
df.to_csv(T/'time_predictions.csv',index=False)
# Shared 1 to 18.5 hpf. Equal numbers of samples per track across all ten temperatures.
res=[];tracks=[];rng=np.random.default_rng(1217)
for (t,e),r in df[df.hpf<=18.5].groupby(['temp','embryo']):
 assert len(r)==36
 tracks.append(dict(temp=t,embryo=e,xy=r.xy.iloc[0],**{m:np.polyfit(r.hpf,r[m],1)[0] for m in methods[:3]}))
s=pd.DataFrame(tracks);s.to_csv(T/'slopes_by_embryo.csv',index=False)
for t,r in s.groupby('temp'):
 group=r.groupby('xy').ridge.agg(['size','sum'])
 w=rng.multinomial(len(group),np.ones(len(group))/len(group),size=5000)
 boot=(w@group['sum'])/(w@group['size'])
 res.append(dict(temp=t,n=len(r),fields=len(group),ridge=r.ridge.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),knn=r.knn.mean(),knn20=r.knn20.mean(),median=r.ridge.median()))
a=pd.DataFrame(res);print(a.round(3).to_string(index=False));a.to_csv(T/'tempo.csv',index=False)
