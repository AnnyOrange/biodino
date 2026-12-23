"""Frozen feature retrieval on the full DermaMNIST test -> train split."""
import os,json,hashlib,sys
from pathlib import Path
import numpy as np
from retrieval import unit
work=Path(os.environ['WORK'])
src=Path(os.environ['BENCH'])/'Classification/MedMNIST/dermamnist.npz'
sha=hashlib.sha256(src.read_bytes()).hexdigest()
d=np.load(src)
train,test=(d[k+'_labels'].flatten() for k in ['train','test'])
assert not set(map(bytes,d['train_images'])).intersection(map(bytes,d['test_images']))
nt=len(train)
def macro(v):return float(np.mean([v[test==k].mean() for k in np.unique(test)])*100)
for path in sorted((work/'results').glob('*/dermamnist/result.json')):
    folder=path.parent
    model=folder.parent.name
    if len(sys.argv)>1 and model not in sys.argv[1:]:continue
    dest=folder/'test_train.npz'
    if dest.is_file() or not (folder/'features.npz').is_file():continue
    assert json.loads(path.read_text())['source_sha256']==sha
    with np.load(folder/'features.npz') as a:
        x=unit(a['features'])
        ids=a['ids']
    assert len(x)==len(ids)==nt+len(test) and np.array_equal(ids,np.arange(len(x)))
    precision=np.arange(1,nt+1)
    result=[]
    for i in range(nt,len(x),64):
        s=x[i:i+64]@x[:nt].T
        for j,score in enumerate(s):
            order=np.argsort(-score,kind='stable')
            labs=train[order]==test[i+j-nt]
            sc=score[order]
            ends=np.r_[np.flatnonzero(sc[:-1]!=sc[1:]),nt-1]
            p=np.cumsum(labs)/precision
            ap=p[ends[np.searchsorted(ends,np.flatnonzero(labs))]].mean()
            result.append((ap,p[ends[0]]))
    ap,hit=np.array(result).T
    h=(1/precision).sum()
    rand=(h+(np.bincount(train)[test]-1)/(nt-1)*(nt-h))/nt
    print(model,macro(ap),macro(hit),macro(rand),flush=True)
    with dest.with_suffix('.tmp').open('wb') as f:
        np.savez(f,ap=ap,hit=hit,ids=ids[nt:],label=test,random=rand)
    dest.with_suffix('.tmp').replace(dest)
