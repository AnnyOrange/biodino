from pathlib import Path
import numpy as np,pandas as pd,datetime
X=Path('outputs/02_eval_runs/fig3_expand_20261221/round3')
O=Path('plot/fig3/expansion_20261221/round3')
fm=Path('plot/fig3/retrieval_candidates_20261221/fm11.txt').read_text().split()[:-1]+['official']
marks=['ck22527','ck24575','ck26383']
def get(k,n):
 with np.load(X/'results'/k/(n+'.npz')) as v:return dict(v)
def metric(d,w):
 y,x=d['target'],d['pred']
 if d['kind']=='reg':
  mu=w@y/w.sum(1)
  den=(w*(y-mu[:,None])**2).sum(1)
  return 100*(1-(w@(y-x)**2)/np.where(den>1.e-10,den,np.nan))
 if d['kind']=='seg':return 100*(w@x)/w.sum(1)
 v=(x==y).astype(float) if d['kind']=='cls' else x
 parts=[]
 for c in np.unique(y):
  ix=y==c;den=w[:,ix].sum(1)
  parts.append((w[:,ix]@v[ix])/np.where(den,den,np.nan))
 return 100*np.mean(parts,axis=0)
rows=[]
for path in sorted((X/'data').glob('*.npz')):
 n=path.stem
 vals={};base=None
 for k in fm+marks:
  if not (X/'results'/k/path.name).exists():continue
  d=get(k,n)
  if base is None:base=d
  assert all(np.array_equal(d[j],base[j]) for j in ['kind','sha','ids','target','fold','g']) and str(d['model'])==k,(n,k)
  vals[k]=float(d['score'])
  assert np.isclose(metric(d,np.ones((1,len(d['g']))))[0],vals[k])
 if base is None:continue
 kind=str(base['kind']);m={'cls':'BA','reg':'R²','seg':'Dice','ret':'mAP','det':'F1'}[kind]
 groups,ix=np.unique(base['g'],return_inverse=True)
 choices=[k for k in fm if k in vals]
 row=dict(dataset=n,task=kind,metric=m,N=len(ix),groups=len(groups),n_fm=len(choices),**vals,decision='pending')
 if choices and 'ck24575' in vals:
  lead=max(choices,key=vals.get);gap=vals['ck24575']-vals[lead]
  rank=1+sum(vals[k]>vals['ck24575']+1e-8 for k in choices)
  rng=np.random.default_rng(20261222)
  w=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),2000)[:,ix].astype(float)
  a=metric(get('ck24575',n),w);b=metric(get(lead,n),w)
  diff=a-b; lo,hi=np.nanpercentile(diff,[2.5,97.5])
  row.update(leader=lead,top=vals[lead],gap=gap,rank=rank,sd=np.nanstd(a,ddof=1),ref_sd=np.nanstd(b,ddof=1),lo=lo,hi=hi,valid=np.isfinite(diff).sum())
  if len(choices)==11:
   row['decision']='first' if gap>1e-8 else 'tie' if abs(gap)<=1e-8 else 'near' if rank<=3 and gap>=-1-1e-8 and lo<=0<=hi else 'archive'
 rows.append(row)
if not rows:raise SystemExit()
df=pd.DataFrame(rows)
for key in ['gap','ck22527','ck24575','leader','top','rank','sd','lo','hi']:
 if key not in df:df[key]=np.nan
df=df.sort_values('gap',ascending=False)
def write(df,name):
 path=O/name
 df.to_csv(path.with_suffix('.tmp'),index=False)
 path.with_suffix('.tmp').replace(path)
write(df,'all.csv')
kept=df[df.decision.isin(['first','tie','near'])]
write(kept,'candidates.csv')
lines=['# 新增数据集筛查',datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),'',f'过筛 {len(kept)} 个，目标 10 个，已完成 FM11 对照 {sum(df.decision!="pending")} 个。按自训 ck24575 相对各项最强外部对照的差值排序，ck22527 独立列示。结果按测试表现事后筛选。','',
'|数据集|指标|ck22527|ck24575 ± SD|对照第一|分数|差值|排名|对照数|结论|','|---|---|---:|---:|---|---:|---:|---:|---:|---|']
for _,row in df.iterrows():
 def f(k,fmt='.2f'):return '' if pd.isna(row.get(k)) else format(row[k],fmt)
 lines.append('| '+' | '.join([row.dataset,row.metric,f('ck22527'),f('ck24575')+(' ± '+f('sd') if f('sd') else ''),f('leader',''),f('top'),f('gap','+.2f'),f('rank','.0f'),str(row.n_fm),row.decision])+' |')
(O/'status.tmp').write_text('\n'.join(lines)+'\n');(O/'status.tmp').replace(O/'STATUS.md')
print(lines[3],flush=True)
print(kept[['dataset','metric','ck24575','leader','top','rank','gap','lo','hi']].round(2).to_string(index=False))
