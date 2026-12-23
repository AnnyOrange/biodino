"""Native task frozen feature extraction. No model fitting uses test labels."""
import json,os,sys,hashlib
from pathlib import Path
from encoder import make_encoder,work,model,root
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,r2_score,mean_absolute_error,average_precision_score
from sklearn.preprocessing import StandardScaler
from retrieval import unit
torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(2)
enc=make_encoder(model)
if hasattr(enc,'resize_size'):enc.resize_size=224
if hasattr(enc,'resize'):enc.resize=224
@torch.inference_mode()
def extract(x,dense=True):
    features=[];grids=[]
    for i in range(0,len(x),8):
        v=F.interpolate(torch.from_numpy(x[i:i+8]).float()[:,None],(224,224),mode='bilinear',align_corners=False).expand(-1,3,-1,-1).contiguous()/255
        if hasattr(enc,'features'):
            grid=enc.features(v)
            avg=grid.mean((2,3))
            f=torch.cat((enc.features.final_global,avg),1) if enc.features.prefix else avg
        elif hasattr(enc,'channel_policy'):
            t=torch.stack([enc.transform.transforms[-1](im) for im in v]).cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                patch,cls=enc.model.backbone.get_intermediate_layers(t,n=1,return_class_token=True)[0]
            f=torch.cat((cls,patch.mean(1)),1)
            grid=patch.transpose(1,2).reshape(len(v),-1,14,14)
        elif getattr(enc,'adapter',None) is not None:
            ad=enc.adapter
            with torch.autocast('cuda',dtype=torch.bfloat16):
                cls,patch,(h,w)=ad.tokens(ad.preprocess(v.cuda()))
            f=cls.float() if ad.readout=='pooled' else torch.cat((cls.float(),patch.float().mean(1)),1)
            grid=patch.transpose(1,2).reshape(len(v),-1,h,w)
        elif model=='genbio_pathfm':
            vv=v.cuda()
            vv=(vv-vv.new_tensor(enc.mean)[None,:,None,None])/vv.new_tensor(enc.std)[None,:,None,None]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                cls,patch=enc.model.forward_with_patches(vv.contiguous())
            f=torch.cat((cls.float(),patch.float().mean(1)),1)
            g=int(patch.shape[1]**.5)
            grid=patch.transpose(1,2).reshape(len(v),-1,g,g)
        else:
            a=enc.encode_images(list(v))
            features.append(a)
            continue
        features.append(F.normalize(f.float(),dim=1).cpu().numpy())
        if dense:grids.append(grid.float().half().cpu())
    return unit(np.concatenate(features)),torch.cat(grids).float() if grids else None

import time,gc
base=work/'native19'
cache=Path('/tmp')/('native19_20261222_'+model)
cache.mkdir(mode=0o700,exist_ok=True)
for task in sys.argv[2:]:
    src=base/'data'/(task+'.npz')
    while not src.with_suffix('.sha').is_file():
        if (base/'STOP').exists():sys.exit(0)
        time.sleep(10)
    sha=hashlib.sha256(src.read_bytes()).hexdigest()
    assert sha==src.with_suffix('.sha').read_text().strip()
    from sr_crops import images
    with np.load(src) as d:
        parts,te,indices,pos=images(d)
    x=np.concatenate([F.interpolate(q[:,None].float(),size=(224,224),mode="bilinear",align_corners=False)[:,0].round().byte().numpy() for q in parts])
    n,z,h,w=len(x),1,224,224
    ntr=int(sum(te==0))
    assert (te[:ntr]==0).all() and (te[ntr:]!=0).all()
    np.savez(cache/(task+'.positions'),ix=indices,pos=pos)
    out=cache/(task+'.npy')
    assert not out.exists()
    print('START',task,n,z,h,w,time.ctime())
    # Estimate a shared PCA transform only from the training subset. Sample slices
    # uniformly across all training volumes/fields. Use the same transform for held-out volumes.
    x=x.reshape(-1,h,w)
    ix=np.linspace(0,ntr*z-1,128,dtype=int)
    _,pre=extract(x[ix])
    ch=pre.shape[1]
    pre=F.normalize(pre,dim=1)
    sample=pre.permute(0,2,3,1).reshape(-1,ch)
    sample=sample[::max(1,len(sample)//8192)][:8192].contiguous()
    mean=sample.mean(0)
    # CPU covariance eigensolver on randomized range, fixed seed, all models
    torch.manual_seed(0)
    c=min(64,ch)
    with torch.no_grad():
        _,s,U=torch.pca_lowrank(sample-mean,q=min(c+12,ch),center=False,niter=3)
        U=U[:,:c]
        scale=(s[:c]/len(sample)**.5).clamp_min(1e-6)
    print('PCA',pre.shape,scale[0],scale[-1],time.ctime())
    a=np.lib.format.open_memmap(out.with_suffix('.building'),mode='w+',dtype='float16',shape=(n*z,c,16,16))
    for i in range(0,len(x),32):
        _,grid=extract(x[i:i+32])
        with torch.no_grad():
            q=(F.normalize(grid,dim=1).permute(0,2,3,1)-mean)@U/scale
            q=F.interpolate(q.permute(0,3,1,2),size=(16,16),mode='bilinear',align_corners=False)
            assert q.isfinite().all()
            a[i:i+len(q)]=q.clamp(-12,12).numpy()
        if i%512==0:print(task,i,len(x),time.ctime(),flush=True)
    a.flush()
    del a,pre,x,sample
    out.with_suffix('.building').replace(out)
    out.with_suffix('.sha').write_text(sha)
    print('DONE',task,time.ctime(),flush=True)
    gc.collect()
