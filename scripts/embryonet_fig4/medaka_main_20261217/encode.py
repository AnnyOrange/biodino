from pathlib import Path
import hashlib,numpy as np,torch,yaml,time,sys
from dinov3.eval.bio_segmentation.model_utils import load_dinov3_backbone
W=Path('outputs/02_eval_runs/twinnet_medaka_l_20261217')
C=Path('outputs/02_eval_runs/l20tb_selected29_20261019/assets/20tb_distill_lw5')
ck=C/'teacher_checkpoint.pth'; cfg=C/'config.yaml'
assert hashlib.file_digest(ck.open('rb'),'sha256').hexdigest()=='f63544ca11ab72d7c3e05b5765c613ebc9d6374ba45ee5ca0c619eaa2f4cc423'
assert hashlib.file_digest(cfg.open('rb'),'sha256').hexdigest()=='e33cb26b1eecbec0efa7a466b17fb59f16f7a77ae25aa6b4b138028aa95eabe3'
d=yaml.safe_load(cfg.read_text())['crops']; device=torch.device('cuda:0')
torch.set_num_threads(2)
model=load_dinov3_backbone(str(ck),str(cfg),device=torch.device('cpu'),freeze=True).eval().to(device)
mu,sd=[torch.tensor(d[k],device=device)[None,:,None,None] for k in ['rgb_mean','rgb_std']]
check={l.split()[1]:l.split()[0] for l in (W/'input.sha256').read_text().splitlines()}
with torch.inference_mode():
 for f in sorted(W.glob('[0-9][0-9].npz')):
  out=W/('L'+f.name)
  if out.exists(): continue
  assert hashlib.file_digest(f.open('rb'),'sha256').hexdigest()==check[f.name]
  z=np.load(f);x=z['x'];v=[];start=time.time()
  for j in range(0,len(x),32):
   a=torch.as_tensor(x[j:j+32],device=device)[:,None]
   b=(a.float()/255-mu)/sd
   with torch.autocast('cuda',dtype=torch.bfloat16):
    p,c=model.get_intermediate_layers(b,n=1,reshape=False,return_class_token=True)[0]
   v.append(torch.cat([c.float(),p.float().mean(1)],1).cpu().numpy())
  v=np.vstack(v);assert v.shape==(len(x),2048) and np.isfinite(v).all()
  np.savez(out,ids=z['ids'],x=v,name=z['name'])
  print(out,v.shape,round(time.time()-start,2),torch.cuda.max_memory_allocated()//2**20,flush=True)
