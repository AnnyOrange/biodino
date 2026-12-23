from pathlib import Path
import numpy as np, pandas as pd, hashlib,json
X=Path('outputs/02_eval_runs/fig3_expand_20261221/round3')
O=Path('plot/fig3/expansion_20261221/round3')
studies=pd.read_csv(X/'raw/studies.csv')
lookup=studies.set_index(['dir_name','idx','filename'])
assert lookup.index.is_unique
seen={};same=[];manifest=[]
for root in [X,X.parent/'round2']:
 for f in sorted((root/'data').glob('*.npz')):
  with np.load(f) as d:
   x=d['x'];names=d['ids'];labels=d['y'];fold=d['fold'];g=d['groups']
   key=f.stem;cy=key in studies.dir_name.values and root==X
   if cy:
    idx=[i.split('|')[0] for i in names]
    assert len(set(idx))==len(idx)
    cats=[lookup.loc[(key,i.split('|')[0],i.split('|')[1]),'label'] for i in names]
    assert np.array_equal(np.unique(cats,return_inverse=True)[1],labels)
   for n,(i,img) in enumerate(zip(names,x)):
    if img.ndim==2:img=np.repeat(img[...,None],3,axis=-1)
    h=hashlib.sha256(img).hexdigest()
    if h in seen:same.append((key,seen[h],str(i),h))
    if root!=X:continue
    seen[h]=(key,str(i))
    manifest.append(dict(dataset=key,image_id=i,fold=fold[n],group=g[n],sha256_rgb=h,label=labels[n],weak_label=cats[n] if cy else ''))
pd.DataFrame(manifest).to_csv(O/'sample_manifest.csv',index=False)
(O/'pixel_audit.json').write_text(json.dumps(dict(checked=len(manifest),unique=len(seen),duplicates=same),indent=2))
print('checked',len(manifest),'duplicates',len(same),same[:2])
