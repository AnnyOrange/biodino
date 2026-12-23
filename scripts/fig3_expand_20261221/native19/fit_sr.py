from pathlib import Path
import numpy as np, torch, json,hashlib,sys,time,gc
from torch import nn
import torch.nn.functional as F
from sr_crops import images
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=True
model=sys.argv[1]
cache=Path('/tmp')/('native19_20261222_'+model)
root=Path('native19')
out=root/'results'/model
class SuperResolution(nn.Module):
 def __init__(self,c,r):
  super().__init__()
  self.scale=r
  self.f=nn.Sequential(nn.Conv2d(c,64,1),nn.GELU(),nn.Conv2d(64,64,3,padding=1),nn.PixelShuffle(4))
  self.body=nn.Sequential(nn.Conv2d(20,48,3,padding=1),nn.GELU(),nn.Conv2d(48,48,3,padding=1),nn.GELU(),nn.Conv2d(48,16*r*r,3,padding=1))
 def forward(self,x,f):
  v=F.pixel_unshuffle(x,4)
  a=F.interpolate(self.f(f),size=v.shape[-2:],mode='bilinear',align_corners=False)
  return F.interpolate(x,scale_factor=self.scale,mode='bicubic',align_corners=False)+F.pixel_shuffle(self.body(torch.cat((v,a),1)),4*self.scale)
def stats(a,b):
 def norm(x):
  x=x.double();x=x-x.amin((2,3),keepdim=True)
  return x/(x.amax((2,3),keepdim=True)+1.e-7)
 a=norm(a);b=norm(b)
 ps=-10*(a-b).square().mean((1,2,3)).log10()
 avg=lambda v:F.avg_pool2d(v,7,1)
 u,v=avg(a),avg(b)
 def ssim(c):
  return (((2*u*v+.0001*c)*(2*(avg(a*b)-u*v)*49/48+.0009*c))/((u*u+v*v+.0001*c)*((avg(a*a)+avg(b*b)-u*u-v*v)*49/48+.0009*c))).mean((1,2,3))
 return torch.stack((ps,ssim(1),ssim(4)),1)
def fit(task):
 t=out/(task+'.json')
 assert not t.exists()
 torch.manual_seed(0);np.random.seed(0)
 sha=(root/'data'/(task+'.sha')).read_text().strip()
 p=cache/(task+'.npy');pp=cache/(task+'.positions.npz')
 assert sha==p.with_suffix('.sha').read_text().strip()
 with np.load(root/'data'/(task+'.npz')) as d:
  x,y,idx,pos,r=images(d,hr=True)
  ids=d['ids'];te=d['te']
 with np.load(pp) as lookup: assert np.array_equal(idx,lookup['ix']) and np.array_equal(pos,lookup['pos'])
 n=len(x[0]); assert (te[idx[:n]]==0).all() and (te[idx[n:]]==2).all()
 f=torch.from_numpy(np.load(p)).cuda()
 assert len(f)==len(idx)
 net=SuperResolution(f.shape[1],r).cuda()
 opt=torch.optim.AdamW(net.parameters(),lr=.001)
 sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,16,eta_min=.00008)
 train=x[0].cuda();gt=y[0].cuda()
 print('start',model,task,train.shape,gt.shape,time.ctime())
 for ep in range(16):
  for j in torch.randperm(n,device='cuda').split(24):
   pred=net(train[j,None].float()/255,f[j].float())
   loss=F.l1_loss(pred,gt[j,None].float()/255)
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  sched.step()
  if ep%5==0:print(ep,loss.item(),time.ctime())
 vals=[]
 net.eval()
 with torch.no_grad():
  for k in range(0,len(x[1]),8):
   raw=x[1][k:k+8,None].cuda().float()/255
   ref=y[1][k:k+8,None].cuda().float()/255
   pred=net(raw,f[n+k:n+k+8].float())
   base=F.interpolate(raw,scale_factor=r,mode='bicubic',align_corners=False)
   vals.append(torch.cat((stats(ref,pred),stats(ref,base)),1).cpu().numpy())
 a=np.concatenate(vals)
 names=['PSNR','SSIM','SSIM_legacy_range2','bicubic_PSNR','bicubic_SSIM','bicubic_SSIM_legacy_range2']
 rows=[[str(ids[i])]+coord.tolist()+v.tolist() for i,coord,v in zip(idx[n:],pos[n:],a)]
 res=dict(model=model,task=task,seed=0,sha=sha,columns=['id','row','col','angle']+names,metrics=dict(zip(names,a.mean(0).tolist())),rows=rows,fit_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 t.with_suffix('.tmp').write_text(json.dumps(res,allow_nan=False));t.with_suffix('.tmp').replace(t)
 print('DONE',task,res['metrics'],time.ctime())
 p.unlink();p.with_suffix('.sha').unlink();pp.unlink()
for task in sys.argv[2:]:
 fit(task)
 gc.collect();torch.cuda.empty_cache()
