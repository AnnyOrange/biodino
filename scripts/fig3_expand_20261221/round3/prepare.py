from pathlib import Path
import csv,io,zipfile,hashlib,os,re,sys
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes
from sklearn.model_selection import GroupKFold
X=Path('outputs/02_eval_runs/fig3_expand_20261221/round3')
r=X/'raw'
D=Path('/mnt/huawei_deepcad/benchmark')
V=D/'ood/ood_regression/datasets'
def zipdata(f):
 z=zipfile.ZipFile(r/f)
 return {Path(k).stem: (z,k) for k in sorted(z.namelist()) if k.lower().endswith(('.tif','.tiff','.jpg','.png','.bmp','.jpeg')) and not k.startswith('__MACOSX') and not Path(k).name.startswith('.')}
def read(p):
 if isinstance(p,tuple):p=io.BytesIO(p[0].read(p[1]))
 with Image.open(p) as im:return np.array(im)
def scale(a,s=224,mask=False):
 a=np.asarray(a)
 if mask:
  if a.ndim==3:a=a[:,:,:3].any(-1)
  a=(a>0).astype('uint8')
 else:
  if a.ndim==3:a=a[:,:,:3]
  if a.ndim==2:
   a=a.astype(float);a=np.rint((a-a.min())*255/max(float(np.ptp(a)),1.e-9)).astype('uint8')
   a=np.repeat(a[...,None],3,-1)
  assert a.dtype==np.uint8
 im=Image.fromarray(a);w,h=im.size;m=max(w,h)
 b=Image.new(im.mode,(m,m),0 if mask else tuple(np.rint(a.mean((0,1))).astype(int)))
 b.paste(im,((m-w)//2,(m-h)//2))
 return np.array(b.resize((s,s),Image.Resampling.NEAREST if mask else Image.Resampling.BICUBIC))
def save(name,kind,items,cv=0):
 dest=X/'data'/(name+'.npz')
 if dest.exists():return
 s=448 if kind=='seg' else 224
 ids,x,y,g,split=zip(*items)
 ids=np.array(ids);g=np.array(g);x=np.stack(x);y=np.array(y);split=np.array(split)
 if y.dtype.kind=="U":y=np.unique(y,return_inverse=True)[1]
 assert len(set(ids))==len(x) and np.isfinite(y).all() and x.shape==(len(x),s,s,3)
 if cv>0:
  split=np.zeros(len(x),int)
  for i,(_,te) in enumerate(GroupKFold(cv).split(x,groups=g)):split[te]=i
  assert len(np.unique(split))==cv
 if cv<0:cv=-cv
 if kind=="seg":assert y.shape==(len(x),s,s) and y.min()==0 and y.max()==1
 if np.array_equal(x[...,0],x[...,1]) and np.array_equal(x[...,1],x[...,2]):x=x[...,0].copy()
 dig=[hashlib.sha256(a).hexdigest() for a in x]
 assert len(set(dig))==len(x),(name,'duplicate image',len(x)-len(set(dig)))
 print(name,kind,len(x),len(set(g)),np.unique(split,return_counts=True),y.mean(),flush=True)
 with dest.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,x=x,y=y,ids=ids,groups=g,fold=split,kind=kind,cv=cv)
 dest.with_suffix('.tmp').replace(dest)
def seg(i,x,y,g=None,fold=-1):
 assert x.shape[:2]==y.shape[:2],(i,x.shape,y.shape)
 return str(i),scale(x,448),scale(y,448,True),str(i if g is None else g),fold
