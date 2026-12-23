"""Cell partition based on author's DL-SR MATLAB defaults for BioSR."""
import numpy as np,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os
base=Path('/mnt/huawei_deepcad/benchmark/Generation/BioSR/extracted')
out=Path('outputs/02_eval_runs/fig3_expand_20261221/native19/data')
def get(f):
 v=f.read_bytes()
 w,h,z,t=np.frombuffer(v[:16],'<i4')
 assert t==6 and w==h
 return np.frombuffer(v[1024:],'<u2').reshape(z,h,w)
def norm(x):
 x=x.astype('f')
 assert np.ptp(x)>0
 return np.rint(255*(x-x.min())/np.ptp(x)).astype('uint8')
def process(key):
 p,i=key
 folder=p/f'Cell_{i:03}'
 files=sorted(folder.rglob('RawSIMData_level_*.mrc'))
 gt=sorted(folder.rglob('GTSIM_level_*.mrc')) if p.name=='ER' else sorted(folder.glob('SIM_gt*.mrc'))[:1]
 assert len(gt)==(len(files) if p.name=='ER' else 1)
 a=[norm(get(f).mean(axis=0,dtype='f')) for f in files]
 b=[norm(get(f)[0]) for f in gt]
 assert all(x.shape==a[0].shape and len(x) in [502,758] for x in a)
 assert all(y.shape==tuple(v*(3 if p.name.endswith('Nonlinear') else 2) for v in a[0].shape) for y in b)
 return a,b,[str(f.relative_to(base)) for f in files],[str(f.relative_to(base)) for f in gt]
for p in sorted(base.iterdir()):
 if not p.is_dir():continue
 name='sr_'+p.name
 if (out/(name+'.sha')).is_file():continue
 x=[];y=[];idx=[];ids=[];groups=[];te=[];targets=[];dims=[]
 order=list(range(6,36))+list(range(1,6))+list(range(36,51))
 with ThreadPoolExecutor(4) as pool:
  for i,(a,b,k,m) in zip(order,pool.map(process,[(p,i) for i in order])):
   dims.extend([len(a[0])]*len(a));x.extend(a);ids.extend(k);groups.extend([i]*len(a));te.extend([int(i<=5)+2*int(i>35)]*len(a))
   idx.extend([len(y)+j%len(b) for j in range(len(a))]);y.extend(b);targets.extend(m)
 assert len(x)==len(set(ids)) and len(x)==50*len(a)
 def pad(v):
  h=max(len(i) for i in v)
  return [np.pad(i,((0,h-len(i)),(0,h-len(i)))) if len(i)!=h else i for i in v]
 x=pad(x);y=pad(y)
 dest=out/(name+'.npz')
 with dest.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,x=x,y=y,idx=idx,ids=ids,groups=groups,te=te,targets=targets,dims=dims)
 dest.with_suffix('.tmp').replace(dest)
 dest.with_suffix('.sha').write_text(hashlib.sha256(dest.read_bytes()).hexdigest())
 print(name,len(x),len(y),dest.stat().st_size,flush=True)
