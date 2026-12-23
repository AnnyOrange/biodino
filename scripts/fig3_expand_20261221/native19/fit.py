"""Locked seed-0 frozen probes for the authors' native tasks and original partitions."""
from pathlib import Path
import json,hashlib,sys,os,time
import numpy as np
from scipy import ndimage as nd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(2)
torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=True
model=sys.argv[1]
root=Path('native19')
out=root/'results'/model
out.mkdir(parents=True,exist_ok=True)
cache=Path('/tmp')/('native19_20261222_'+model)
spacing=np.array([1.9999,.3594,.3594])
def score3d(g,p):
 def scaled(v):
  a=np.asarray(v).reshape(-1,3)*spacing
  return a[((a>=5)&(a<spacing*[46,256,256]-5)).all(1)]
 a,b=scaled(g),scaled(p)
 dist=cdist(a,b,'sqeuclidean')
 dist[dist>25]=max(dist.max(initial=26),26)
 tp=int((dist[linear_sum_assignment(dist)]<=25).sum())
 return [tp,len(b)-tp,len(a)-tp]
def segmentation(y,p):
 n=int(p.max())+1;m=int(y.max())+1
 a=np.bincount((y.astype('int64')*n+p).ravel(),minlength=m*n).reshape(m,n)
 v=a[1:,1:];tt=a.sum(1)[1:,None];pp=a.sum(0)[None,1:]
 iou=v/np.maximum(tt+pp-v,1)
 return [v.sum()/max(1,tt.sum()+pp.sum()-v.sum()),iou.max(1,initial=0)[tt.ravel()>0].mean() if tt.sum() else 0.,iou.max(0,initial=0)[pp.ravel()>0].mean() if pp.sum() else 0.]
def instances(pred):
 mask=pred[0]>.5
 ids,n=nd.label(mask)
 mask=(np.bincount(ids.ravel())[ids]>=12)&mask
 d=nd.distance_transform_edt(mask,sampling=(2.2,1,1))
 s=nd.gaussian_filter(d*(.5+pred[1]),(.45,.85,.85))
 pts=np.argwhere((nd.maximum_filter(s,size=(3,7,7))==s)&(s>1.35)&mask)
 if not len(pts):return nd.label(mask)[0]
 # seed assignment by 3D physical distance inside predicted foreground
 lab=np.zeros_like(ids)
 f=np.argwhere(mask)
 lab[tuple(f.T)]=cKDTree(pts*[2.2,1,1]).query(f*[2.2,1,1])[1]+1
 return lab
def markers(a):
 peak=(nd.maximum_filter(a,size=(3,5,5))==a)&(a>=.25)
 pos=np.argwhere(peak)
 order=np.argsort(-a[peak],kind='stable')
 pts=pos[order]*[1,4,4]+[0,1.5,1.5]
 keep=np.ones(len(pts),bool)
 if len(pts):
  neighbors=cKDTree(pts*spacing).query_ball_tree(cKDTree(pts*spacing),r=5-1e-7)
  for j,nnn in enumerate(neighbors):
   if keep[j]:keep[nnn]=False;keep[j]=True
 return pts[keep]
class Dense(nn.Module):
 def __init__(self,channels,num):
  super().__init__()
  self.f=nn.Sequential(nn.Conv3d(channels,48,1),nn.GroupNorm(6,48),nn.GELU(),nn.Conv3d(48,32,3,padding=1),nn.GELU(),
     nn.Conv3d(32,16,1))
  self.dec=nn.Sequential(nn.Conv3d(16,12,3,padding=1),nn.GELU(),nn.Conv3d(12,4*num,1))
 def forward(self,x):
  y=F.interpolate(self.f(x),size=(x.size(2),32,32),mode='trilinear',align_corners=False)
  a=self.dec(y)
  return F.pixel_shuffle(a.transpose(1,2),2).transpose(1,2)
def point_target(p):
 a=np.zeros((46,64,64),'f')
 for pt in p:
  q=(np.array(pt)-[0,1.5,1.5])/[1,4,4]
  lo=np.maximum(0,np.floor(q).astype(int)-5);hi=np.minimum(a.shape,lo+12)
  sl=tuple(slice(l,h) for l,h in zip(lo,hi))
  r=np.ogrid[sl]
  a[sl]=np.maximum(a[sl],np.exp(-sum(((u-v)*s)**2 for u,v,s in zip(r,q,spacing*[1,4,4]))/8))
 return a
def volumetric(task,feat,d):
 bb=task=='bb'
 tr=np.flatnonzero(~d['te']);te=np.flatnonzero(d['te'])
 assert len(tr)==(121 if bb else 30)
 g=d['y'] if bb else json.loads(d['y'].item())
 f=torch.from_numpy(feat).view(len(g),-1,feat.shape[1],16,16).transpose(1,2).contiguous().cuda()
 net=Dense(f.shape[1],2 if bb else 1).cuda()
 if bb:
  masks=torch.from_numpy((g[tr]>0).astype('f')).cuda()[:,None]
  mask=F.adaptive_avg_pool3d(masks,(51,64,64))
  core=1-F.max_pool3d(1-mask,(3,5,5),1,(1,2,2))
  target=torch.cat([mask,core],1)
  dims=d['dims']
 else:
  target=torch.from_numpy(np.stack([point_target(g[i]) for i in tr]))[:,None].cuda()
 opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
 epochs=16 if bb else 50
 bs=4 if bb else 3
 sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00015)
 for epoch in range(epochs):
  losses=[]
  for ii in torch.randperm(len(tr),device='cuda').split(bs):
   t=target[ii];x=f[ii].float()
   logits=net(x)
   p=logits.sigmoid()
   if bb:
    loss=F.binary_cross_entropy_with_logits(logits,t)+1-((2*(p*t).sum((2,3,4))+1)/((p+t).sum((2,3,4))+1)).mean()
   else:
    loss=((p-t).square()*(1+80*t)).mean()+.15*(1-(2*(p*t).sum()+1)/(p.square().sum()+t.square().sum()+1))
   opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(loss.detach())
  sched.step()
  if epoch%5==0:print(task,epoch,torch.stack(losses).mean().item(),time.ctime())
 net.eval()
 rows=[];ids=d['ids'];preds=[]
 with torch.no_grad():
  for i in te:
   a=net(f[i:i+1].float()).sigmoid()
   if bb:
    h,w=dims[i]
    pr=instances(F.interpolate(a,size=(51,140,140),mode='trilinear',align_corners=False)[0,:,:,:h,:w].cpu().numpy())
    val=segmentation(g[i,:,:h,:w],pr)
    preds.append(np.pad(pr,((0,0),(0,140-h),(0,140-w))).astype('uint16'))
   else:
    pr=markers(a[0,0].cpu().numpy())
    val=score3d(g[i],pr)
    preds.append(pr.tolist())
   rows.append([str(ids[i])]+list(val))
 if bb:
  names=['IoU','GT_best_IoU','Pred_best_IoU']
  scores=dict(zip(names,np.array([row[1:] for row in rows]).mean(0).tolist()))
  np.savez_compressed(out/'bb_masks.npz',ids=ids[te],pred=preds,dims=dims[te])
 else:
  names=['tp','fp','fn']
  tp,fp,fn=np.array([row[1:] for row in rows]).sum(0).tolist()
  scores=dict(f1=2*tp/(2*tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),tp=tp,fp=fp,fn=fn)
  (out/'sph_points.json').write_text(json.dumps(dict(zip(ids[te],preds))))
 return dict(metrics=scores,columns=['id']+names,rows=rows)
class Restore(nn.Module):
 def __init__(self,c):
  super().__init__()
  self.f=nn.Sequential(nn.Conv2d(c,64,1),nn.GELU(),nn.Conv2d(64,64,3,padding=1),nn.PixelShuffle(4))
  self.body=nn.Sequential(nn.Conv2d(20,32,3,padding=1),nn.GELU(),nn.Conv2d(32,32,3,padding=1),nn.GELU(),nn.Conv2d(32,16,3,padding=1))
 def forward(self,x,y):
  raw=F.pixel_unshuffle(x,4)
  return x+F.pixel_shuffle(self.body(torch.cat((raw,self.f(y)),1)),4)
def stats(a,b):
 a=a.double();b=b.clamp(0,1).double()
 ps=-10*(a-b).square().mean((1,2,3)).log10()
 avg=lambda v:F.avg_pool2d(v,7,1)
 u,v=avg(a),avg(b)
 s=((2*u*v+.0001)*(2*(avg(a*b)-u*v)*49/48+.0009))/((u*u+v*v+.0001)*((avg(a*a)+avg(b*b)-u*u-v*v)*49/48+.0009))
 return torch.stack((ps,s.mean((1,2,3))),1)
def denoise(feat,d):
 ids=d['ids'];test=d['te'];idx=d['idx']
 n=int((test==0).sum())*4
 def crop(v):return torch.from_numpy(v).view(-1,2,256,2,256).transpose(2,3).reshape(-1,1,256,256).cuda()
 x=crop(d['x']);y=crop(d['y']);ii=torch.from_numpy((idx[:,None]*4+np.arange(4)).reshape(-1)).cuda()
 f=torch.from_numpy(feat).cuda()
 assert n==4560 and len(f)==len(x)==17520 and ii[:n].max()<ii[n:].min()
 net=Restore(f.shape[1]).cuda()
 opt=torch.optim.AdamW(net.parameters(),lr=.0015)
 sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,12,eta_min=.0001)
 for epoch in range(12):
  for ix in torch.randperm(n,device='cuda').split(32):
   a=net(x[ix].float()/255,f[ix].float())
   loss=F.mse_loss(a,y[ii[ix]].float()/255)
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  sched.step()
  print('denoise',epoch,loss.item(),time.ctime())
 net.eval();vals=[]
 with torch.no_grad():
  for ix in torch.arange(n,len(x),device='cuda').split(32):
   raw=x[ix].float()/255
   gt=y[ii[ix]].float()/255
   p=net(raw,f[ix].float())
   vals.append(torch.cat((stats(gt,p),stats(gt,raw)),1).cpu().numpy())
 v=np.concatenate(vals).reshape(-1,4,4)
 names=['PSNR','SSIM','input_PSNR','input_SSIM']
 scores={}
 for label,k in [('all',1),('mix',2)]:
  q=v[test[n//4:]==k]
  scores[label]=dict(zip(names,q.mean((0,1)).tolist()))
 np.savez_compressed(out/'fmd_quadrants.npz',ids=ids[n//4:],metrics=v)
 return dict(metrics=scores,columns=['id']+names,rows=[[str(i)]+a.tolist() for i,a in zip(ids[n//4:],v.mean(1))])
for task in sys.argv[2:]:
 t=out/(task+'.json')
 if t.exists():raise RuntimeError(str(t))
 sha=(root/'data'/(task+'.sha')).read_text().strip()
 p=cache/(task+'.npy')
 assert sha==p.with_suffix('.sha').read_text()
 torch.manual_seed(0);np.random.seed(0)
 with np.load(root/'data'/(task+'.npz')) as d:
  f=np.load(p);print('fit',task,model,f.shape,time.ctime())
  res=denoise(f,d) if task=='fmd' else volumetric(task,f,d)
  assert [v[0] for v in res['rows']]==list(d['ids'][d['te']!=0])
  res.update(model=model,task=task,sha=sha,seed=0,fit_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
  t.with_suffix('.tmp').write_text(json.dumps(res,allow_nan=False))
  t.with_suffix('.tmp').replace(t)
  print(task,res['metrics'],flush=True)
  del f
  p.unlink();p.with_suffix('.sha').unlink()
  torch.cuda.empty_cache()
