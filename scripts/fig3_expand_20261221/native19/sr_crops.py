"""Shared deterministic paired crops. Fixed membership per DL-SR scripts."""
import numpy as np
from scipy import ndimage as nd
import torch
from torch.nn import functional as F
def coords(y,h,ratio,rng,n,sz):
 g=y[:h*ratio,:h*ratio].astype('f').reshape(h,ratio,h,ratio).mean((1,3))/255.
 signal=nd.gaussian_filter(g,sigma=3,radius=1,mode='nearest')-nd.gaussian_filter(g,sigma=50,radius=50,mode='nearest')
 border=sz*3//4
 mask=np.zeros_like(g,bool)
 mask[border:h-border+1,border:h-border+1]=True
 ij=np.argwhere(mask&(signal>=.01))
 if len(ij)==0:ij=np.argwhere(mask)
 return np.column_stack([ij[rng.integers(len(ij),size=n)],rng.integers(1,361,size=n)])
def images(data,training_only=False,hr=False):
 x,y,idx,gr,te=[data[k] for k in ['x','y','idx','groups','te']]
 dims=data['dims'] if 'dims' in data else np.full(len(x),x.shape[-1])
 scale=y.shape[-1]//x.shape[-1]
 assert scale in (2,3)
 rng=np.random.default_rng(20261222)
 assert set(gr[te==0])==set(range(6,36)) and set(gr[te==1])==set(range(1,6)) and set(gr[te==2])==set(range(36,51))
 assert np.array_equal(te,np.sort(te))
 # Keep validation cells separate. Hyperparameters are fixed before fitting.
 pos=[];ixs=[];split=[];counts=[]
 for cell in dict.fromkeys(gr):
  indices=np.flatnonzero(gr==cell)
  i=indices[0]
  if te[i]==1:continue
  sz,n=(128,8) if te[i]==0 else (256,10)
  c=coords(y[idx[i]],int(dims[i]),scale,rng,n,sz)
  for j in indices:
   pos.extend(c);ixs.extend([j]*n);split.extend([te[i]]*n);counts.extend([sz]*n)
 pos=np.array(pos);ixs=np.array(ixs);split=np.array(split);counts=np.array(counts)
 def crop(source,ratio,lookup):
  v=torch.from_numpy(source).cuda()
  parts=[]
  for size in (128,256):
   size=int(size)
   sel=np.flatnonzero(counts==size)
   a=torch.arange(size*ratio,device='cuda').float()+.5-size*ratio/2
   yy,xx=torch.meshgrid(a,a,indexing='ij')
   cc=[]
   for j in range(0,len(sel),12):
    ss=sel[j:j+12];r=torch.tensor(pos[ss],device='cuda',dtype=torch.float32)[:,:,None,None]
    ang=r[:,2]*np.pi/180
    u,vv=ang.cos(),ang.sin()
    grid=torch.stack([r[:,1]*ratio+xx*u-yy*vv,r[:,0]*ratio+xx*vv+yy*u],3)
    grid=grid*(2/source.shape[-1])-1
    arr=F.grid_sample(v[lookup[ss],None].float(),grid,align_corners=False)[:,0]
    arr=arr-arr.amin((1,2),keepdim=True)
    arr=(arr*255/arr.amax((1,2),keepdim=True).clamp_min(1.e-6)).round().byte()
    cc.append(arr.cpu())
   parts.append(torch.cat(cc))
  return parts
 parts=crop(x,1,ixs)
 if hr:return parts,crop(y,scale,idx[ixs]),ixs,pos,scale
 # Keep both patch sizes at their own resolution until the 224x224 encoder resize.
 return parts,split,ixs,pos
