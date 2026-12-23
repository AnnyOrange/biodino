"""Exploratory screen. No model fitting uses test labels."""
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
def extract(x,dense):
    features=[];grids=[]
    for i in range(0,len(x),8):
        v=torch.from_numpy(x[i:i+8]).permute(0,3,1,2).float()/255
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
        if i%400==0:print(task,i,len(x))
    return unit(np.concatenate(features)),torch.cat(grids).float() if grids else None

def dense(z,y,tr):
    # FP32 full ridge on normalized features, solved on GPU
    train=torch.tensor(tr,device='cuda')
    z=F.normalize(z.cuda(),dim=1)
    lab=F.adaptive_avg_pool2d(torch.tensor(y,device='cuda',dtype=torch.float32)[train,None],z.shape[2:]).flatten()
    f=z[train].permute(0,2,3,1).flatten(0,2)
    mean=f.mean(0);std=f.std(0).clamp_min(1.e-5)
    f=(f-mean)/std
    A=f.T@f
    A.diagonal().add_(0.01*len(f))
    w=torch.linalg.solve(A,f.T@(lab-lab.mean()))
    pred=((z[~train].permute(0,2,3,1)-mean)/std@w+lab.mean())
    return F.interpolate(pred[:,None],size=y.shape[-2:],mode='bilinear',align_corners=False)[:,0].cpu().numpy()
def run(name):
    src=base/'data'/(name+'.npz')
    dst=out/(name+'.npz')
    if dst.exists():return
    with np.load(src) as a:
        x,y,ids,g,fold,kind,cv=[a[k] for k in ['x','y','ids','groups','fold','kind','cv']]
    if x.ndim==3:x=np.repeat(x[...,None],3,axis=-1)
    print('start',name,kind,len(x),flush=True)
    if kind in ('seg','det'):
        t=x.shape[1]//224
        tile=x.reshape(len(x),t,224,t,224,3).transpose(0,1,3,2,4,5).reshape(-1,224,224,3)
        _,z=extract(tile,True)
        assert z is not None
        _,c,h,w=z.shape
        z=z.reshape(len(x),t,t,c,h,w).permute(0,3,1,4,2,5).reshape(len(x),c,t*h,t*w)
    else:f,_=extract(x,False)
    if name=='qpi' and model in ('ck22527','ck24575','ck26383','official'):
        enc.model.cpu()
        torch.cuda.empty_cache()
    pp=[];idx=[]
    for k in (range(int(cv)) if cv else [1]):
        te=fold==k;tr=~te
        assert not set(g[te])&set(g[tr])
        if kind=='reg':
            sim=f[te]@f[tr].T
            j=np.argsort(-sim,axis=1,kind='stable')[:,:20]
            weights=np.exp(np.take_along_axis(sim,j,axis=1)/.07)
            pred=(weights*y[tr][j]).sum(1)/weights.sum(1)
        elif kind=='seg':
            raw=dense(z,y,tr)
            assert np.isfinite(raw).all()
            mask=raw>.5;truth=y[te]>0
            pred=(2*(mask&truth).sum((1,2))+1e-6)/(mask.sum((1,2))+truth.sum((1,2))+1e-6)
        elif kind=='cls':
            scaler=StandardScaler().fit(f[tr])
            clf=LogisticRegression(class_weight='balanced',max_iter=1200).fit(scaler.transform(f[tr]),y[tr])
            pred=clf.predict(scaler.transform(f[te]))
        elif kind=='ret':
            sim=f[te]@f[tr].T
            pred=np.array([average_precision_score(y[tr]==l,s) for l,s in zip(y[te],sim)])
        else:raise ValueError(kind)
        pp.append(pred);idx.append(np.flatnonzero(te))
    i=np.concatenate(idx);pred=np.concatenate(pp)
    target=y[i] if kind!='seg' else np.zeros(len(i))
    assert np.isfinite(pred).all()
    score=r2_score(target,pred) if kind=='reg' else (balanced_accuracy_score(target,pred) if kind=='cls' else (np.mean([pred[target==l].mean() for l in np.unique(target)]) if kind=='ret' else pred.mean()))
    print('score',name,model,score*100,flush=True)
    with dst.with_suffix('.tmp').open('wb') as fp:
        np.savez_compressed(fp,model=model,kind=kind,ids=ids[i],g=g[i],fold=fold[i],target=target,pred=pred,sha=hashlib.sha256(src.read_bytes()).hexdigest(),score=score*100)
    dst.with_suffix('.tmp').replace(dst)
base=work/'round3'
out=base/'results'/model
out.mkdir(parents=True,exist_ok=True)
for task in sys.argv[2:]:
    if (base/'STOP').exists():break
    run(task)
    torch.cuda.empty_cache()
