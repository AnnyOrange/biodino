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

def segment(z,y,train):
    # Fixed 1x1 linear head. Soft occupancy targets, full-image foreground Dice.
    train=torch.from_numpy(train)
    y=torch.tensor(y).float()
    z=F.normalize(z,dim=1)
    f=z[train].permute(0,2,3,1).flatten(0,2)
    lab=F.adaptive_avg_pool2d(y[train,None],z.shape[2:]).flatten()
    mean=f.mean(0)
    std=f.std(0).clamp_min(1.e-5)
    f=(f-mean)/std
    # Kernel ridge in feature space on patch occupancies, fixed penalty.
    f=f.double()
    A=f.T@f
    A.diagonal().add_(0.01*len(f))
    w=torch.linalg.solve(A,f.T@(lab-lab.mean()).double()).float()
    out=(z[~train].permute(0,2,3,1)-mean)/std@w+lab.mean()
    pred=F.interpolate(out[:,None],size=y.shape[-2:],mode='bilinear',align_corners=False)[:,0]>.5
    truth=y[~train]>0
    dims=(1,2)
    scores=((2*(pred&truth).sum(dims)+1e-6)/(pred.sum(dims)+truth.sum(dims)+1e-6)).numpy()
    return scores,pred.numpy()

def retrieve(f,y,valid,labels,tag):
    s=f@f.T
    ap=[];hit=[];base=[];idx=[]
    for i,allowed in enumerate(valid):
        rel=y[allowed]==y[i]
        n=len(rel);r=int(rel.sum())
        if r==0:continue
        sc=s[i,allowed]
        idx.append(i)
        ap.append(average_precision_score(rel,sc))
        hit.append(rel[sc==sc.max()].mean())
        h=(1/np.arange(1,n+1)).sum()
        base.append((h+(r-1)/(n-1)*(n-h))/n)
    idx=np.asarray(idx)
    def macro(x):
        return 100*float(np.mean([np.mean(np.array(x)[y[idx]==c]) for c in np.unique(y[idx])]))
    summary[tag]={'macro_mAP':macro(ap),'random_mAP':macro(base),'hit1':float(np.mean(hit)*100),
                  'macro_hit1':macro(hit),'eligible':len(idx),'total':len(y)}
    np.savez(out/(tag+'.npz'),query=labels[idx],label=y[idx],ap=ap,hit=hit,random=base)

def evaluate(task):
    if task=='dermamnist':
        src=root/'Classification/MedMNIST/dermamnist.npz'
        with np.load(src) as d:
            x=np.concatenate([d[k+'_images'] for k in ['train','test']])
            y=np.concatenate([d[k+'_labels'] for k in ['train','test']]).ravel()
            train=np.arange(len(y))<len(d['train_labels'])
            ids=np.arange(len(x))
        x=np.array([np.asarray(Image.fromarray(im).resize((224,224),Image.Resampling.BICUBIC)) for im in x])
    else:
        src=work/'data'/(task+'.npz')
        d=np.load(src)
        ids=d['ids'];x=d['x']
        if 'split' in d:train=d['split']=='train'
        if 'y' in d:y=d['y']
    print(task,len(x))
    summary['source_sha256']=hashlib.sha256(src.read_bytes()).hexdigest()
    if task=='nuclei672':
        tiled=x.reshape(len(x),3,224,3,224,3).transpose(0,1,3,2,4,5).reshape(-1,224,224,3)
        _,z=extract(tiled,True)
        assert z is not None
        _,c,h,w=z.shape
        z=z.reshape(len(x),3,3,c,h,w).permute(0,3,1,4,2,5).reshape(len(x),c,3*h,3*w)
        f=unit(z.mean((2,3)).numpy())
    else:
        f,z=extract(x,task in ('glas','bbbc039'))
    assert np.isfinite(f).all()
    np.savez(out/'features.npz',features=f.astype('float16'),ids=ids)
    if task in ('glas','dermamnist'):
        scaler=StandardScaler()
        tr=scaler.fit_transform(f[train])
        classifier=LogisticRegression(class_weight='balanced',max_iter=1200,solver='lbfgs').fit(tr,y[train])
        pred=classifier.predict(scaler.transform(f[~train]))
        summary['classification']={'balanced_accuracy':float(balanced_accuracy_score(y[~train],pred)*100),'test':len(pred)}
        np.savez(out/'classification.npz',ids=ids[~train],target=y[~train],pred=pred)
    if task=='glas':
        group=d['group']
        retrieve(f,y,group[:,None]!=group,ids,'cross_patient_grade')
    if task in ('glas','bbbc039','nuclei672') and z is not None:
        dice,pred=segment(z,d['mask'],train)
        summary['segmentation']={'mean_fg_dice':float(dice.mean()*100),'test':len(dice)}
        np.savez_compressed(out/'segmentation.npz',ids=ids[~train],dice=dice,pred=pred)
    if task=='cellfm':
        sim=f[~train]@f[train].T
        k=np.argsort(-sim,axis=1,kind='stable')[:,:20]
        w=np.exp(np.take_along_axis(sim,k,axis=1)/.07)
        pred=(w*y[train][k]).sum(1)/w.sum(1)
        summary['regression']={'r2':float(100*r2_score(y[~train],pred)),'mae':float(mean_absolute_error(y[~train],pred)),'test':len(pred)}
        np.savez(out/'regression.npz',ids=ids[~train],target=y[~train],pred=pred)
    if task=='bbbc021':
        well=d['well'];compound=d['compound'];week=d['week'];treat=np.char.add(np.char.add(compound,'@'),d['dose'].astype(str))
        names=np.unique(treat)
        fs=[];cs=[];ys=[];weeks=[]
        for t in names:
            idx=treat==t
            wells=np.unique(well[idx])
            assert len(wells)*4==idx.sum()
            fs.append(np.mean([f[well==p].mean(0) for p in wells],axis=0))
            cs.append(compound[idx][0]);ys.append(y[idx][0]);weeks.append(set(week[idx]))
        cs=np.array(cs);ys=np.array(ys)
        valid=cs[:,None]!=cs
        assert len(names)==103
        retrieve(unit(np.stack(fs)),ys,valid,names,'moa_nsc')
        retrieve(unit(np.stack(fs)),ys,valid & np.array([[a.isdisjoint(b) for a in weeks] for b in weeks]),names,'moa_no_shared_week')
        assert summary['moa_no_shared_week']['eligible']==91
    print(summary)
    (out/'result.tmp').write_text(json.dumps(summary,indent=2))
    (out/'result.tmp').replace(out/'result.json')

for task in sys.argv[2:]:
    if (work/'STOP').exists():break
    out=work/'results'/model/(task+'_dense')
    out.mkdir(exist_ok=True,parents=True)
    if (out/'result.json').exists():continue
    summary={'model':model,'task':task}
    evaluate(task)
