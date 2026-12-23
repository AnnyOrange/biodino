"""Snapshot the pure-SSL scaling candidates. Run from repo root with PYTHONPATH=scripts."""
import json, pickle, csv, statistics, collections, concurrent.futures
from pathlib import Path
import scaling_readout_overlay_20261218 as ov
import build_scaling_monotonicity_20261203 as m
Q=Path('outputs/02_eval_runs/ssl7b_fp32_20261222').resolve()
out=Q/'scaling_blood'
found,loc=pickle.loads(ov.CACHE.read_bytes())
found['1TB']={n:c for n,c in found['1TB'].items() if not n.startswith('DDP') and n!='ck25999'}
found['7B']={}
for i in (6143,21503):
 p=Q.parent/'7b_ld094_lyx_20261204'/'results_hxw'/f'biodino_7b_ld094_ssl_ld094_ck{i}_evalfp32'
 found['7B'][f'ck{i}']=m.raw_scores(p)
 loc['7B',f'ck{i}']=str(p)
def update(t):
 g,n=t
 c=found[g][n]
 l=loc.get(t,'')
 paths=[str(p) for p in (l if isinstance(l,tuple) else (l,)) if p and not str(p).endswith('.csv')]
 c5=ov.clust5_cells(ov.dirnames(l),paths)
 for k in list(c):
  if k[0]=='clustering':del c[k]
 c.update(c5)
with concurrent.futures.ThreadPoolExecutor(6) as ex:
 list(ex.map(update,[(g,n) for g in found for n in found[g]]))
raw=collections.defaultdict(list)
for ck,h,t,d,part,metric,val,job in list(csv.reader(open(Q/'scores.csv',encoding='utf-8-sig')))[1:]:
 if t=='bbbc038_official':continue
 if t=='segmentation' and not part.endswith('/E20'):continue
 f={'global':'regression' if metric=='r2' else 'classification','retrieval':'clustering' if metric=='NMI' else 'retrieval','segmentation':'E20','detection':'detection','native_detection':'native_det'}[t]
 raw[ck,f,d].append((part,float(val)))
for (ck,f,d),v in raw.items():
 assert len(set(part for part,x in v))==len(v)=={'pannuke':3,'nucls_qc':4}.get(d,1)
 found['7B'].setdefault('ck'+ck,{})[f,d]=statistics.mean(x for part,x in v)
 loc['7B','ck'+ck]=str(Q/'jobs.csv')
G=['1TB','5TB','L','S+','B','H+','7B','1000TB','100TB']
K=sorted({k for c in found['L'].values() for k in c if k[0] in ('classification','regression','E20','clustering','detection','native_det','retrieval') and k[1] not in ('bbbc005','bbbc013','rxrx3-core','bbbc038','lc25000','nct-crc-he-100')})
N=[sorted(found[g]) for g in G]
V=[[[found[g][n].get(k) for k in K] for n in ns] for g,ns in zip(G,N)]
json.dump(dict(G=G,K=K,N=N,V=V,src=[[loc.get((g,n)) for n in ns] for g,ns in zip(G,N)]),open(out/'matrix.json','w'),ensure_ascii=False,indent=1,allow_nan=False)
with open(out/'matrix.txt','w') as a:
 print(len(K),K.index(('classification','bloodmnist')),file=a)
 print(*[sorted(set(x[0] for x in K)).index(k[0]) for k in K],file=a)
 for ns,vs in zip(N,V):
  print(len(ns),file=a)
  for v in vs:print(*[j if j is not None else 'nan' for j in v],file=a)
print(len(K),[len(n) for n in N], [(n,len(K)-v.count(None)) for n,v in zip(N[6],V[6])])
