#!/usr/bin/env python3
"""Shared FM/DINOv3 frozen spatial readout for the author FILM/SPEND task."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
PY=os.environ.get('UNIFIED_PAPER_PYTHON','/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python')
if sys.executable!=PY:os.execv(PY,[PY,'-u',__file__,*sys.argv[1:]])
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),'/mnt/huawei_deepcad/benchmark_model']
import numpy as np
import torch
import torch.nn.functional as F
import tifffile
from dinov3.eval.eval_ood.film_native import training_pairs,sha
from unified_ood_task_protocol import admit,OUT,PROTOCOL


def save(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


class FrozenSpatial:
    def __init__(self,spec):
        if spec['kind']=='biodino':
            from dinov3.eval.bio_frozen_eval.encoder import Dinov3CkptEncoder
            self.owner=Dinov3CkptEncoder(Path(spec['checkpoint']),Path(spec['train_config']),'cuda:0',1,False,torch.bfloat16)
            self.body=self.owner.model.backbone;self.layers=[self.body.n_blocks-1]
        else:
            from unified_paper_native_backbone import NativeFMBackbone
            self.owner=NativeFMBackbone(spec['model']);self.body=self.owner;self.layers=[0]
        self.body.eval()
        for p in self.body.parameters():p.requires_grad_(False)

    @torch.no_grad()
    def __call__(self,cube):
        planes=torch.as_tensor(np.ascontiguousarray(cube),dtype=torch.float32)
        output=[]
        # A common bounded two-plane microbatch for all frozen encoders.
        for start in range(0,len(planes),2):
            x=planes[start:start+2,None].expand(-1,3,-1,-1).cuda()
            x=F.interpolate(x.clamp(0,1),size=(224,224),mode='bilinear',align_corners=False,antialias=True)
            mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
            std=x.new_tensor([.229,.224,.225])[None,:,None,None]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                maps=self.body.get_intermediate_layers((x-mean)/std,n=self.layers,reshape=True)[0]
            output.append(F.interpolate(maps.float(),size=(14,14),mode='bilinear',align_corners=False).cpu())
        # Features are ordinary tensors, not inference tensors, for head autograd.
        return torch.cat(output).permute(1,0,2,3).contiguous()


class LinearReconstructionHead(torch.nn.Module):
    def __init__(self,channels):
        super().__init__();self.readout=torch.nn.Conv3d(channels,1,3,padding=1)
        torch.nn.init.zeros_(self.readout.weight);torch.nn.init.zeros_(self.readout.bias)

    def forward(self,features,raw):
        residual=F.interpolate(self.readout(features),size=raw.shape[-3:],mode='trilinear',align_corners=False)
        return raw+residual


def cache_features(encoder,x,path):
    bank=None
    try:
        for i,cube in enumerate(x):
            value=encoder(cube).numpy().astype(np.float16)
            if bank is None:
                required=len(x)*value.nbytes
                if shutil.disk_usage(path.parent).free<required+2*1024**3:raise OSError('Insufficient temporary feature storage')
                bank=np.lib.format.open_memmap(path,mode='w+',dtype=np.float16,shape=(len(x),*value.shape))
            bank[i]=value
            if i%32==0:print('FILM FROZEN PATCHES',i+1,len(x),flush=True)
        bank.flush()
    finally:del bank
    return np.load(path,mmap_mode='r')


def tensors(bank,x,y,index):
    features=torch.from_numpy(np.array(bank[index],dtype=np.float32,copy=True))[None].cuda()
    raw=torch.from_numpy(x[index])[None,None].cuda()
    target=torch.from_numpy(y[index])[None,None].cuda()
    return features,raw,target


@torch.no_grad()
def validation(head,bank,x,y,ntrain):
    rows=[];head.eval()
    for i in range(ntrain,len(x)):
        features,raw,target=tensors(bank,x,y,i);pred=head(features,raw)
        rows.append(dict(patch_index=i,mae=float((pred-target).abs().mean()),mse=float((pred-target).square().mean())))
    return float(np.mean([r['mae'] for r in rows])),rows


def fit(bank,x,y,manifest,seed,directory,identity):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    head=LinearReconstructionHead(bank.shape[1]).cuda()
    optimizer=torch.optim.Adam(head.parameters(),lr=4e-5,eps=1e-7)
    ntrain=manifest['pairing']['n_train'];history=[];best=float('inf');bad=0;first=0
    state_path=directory/'training_state.pth';best_path=directory/'head_best.pth'
    if state_path.exists():
        state=torch.load(state_path,map_location='cpu',weights_only=False)
        if state['identity']!=identity:raise ValueError('FILM resume identity changed')
        head.load_state_dict(state['head']);optimizer.load_state_dict(state['optimizer'])
        rng.bit_generator.state=state['rng'];history=state['history'];best=state['best'];bad=state['bad'];first=len(history)
    for epoch in range(first,100):
        head.train();losses=[]
        for step in range(20):
            optimizer.zero_grad(set_to_none=True);loss_value=0.
            # Accumulate exactly16 patch losses to preserve the shared batch budget.
            for i in rng.integers(0,ntrain,size=16):
                features,raw,target=tensors(bank,x,y,int(i));pred=head(features,raw)
                loss=F.l1_loss(pred,target)
                if not torch.isfinite(loss):raise ValueError('Nonfinite FILM reconstruction loss')
                (loss/16).backward();loss_value+=float(loss.detach())/16
            optimizer.step();losses.append(loss_value)
        val,rows=validation(head,bank,x,y,ntrain)
        history.append(dict(epoch=epoch+1,train_noisy_pair_mae=float(np.mean(losses)),validation_noisy_pair_mae=val,lr=optimizer.param_groups[0]['lr']))
        if val<best:
            best=val;bad=0
            tmp=best_path.with_suffix('.tmp')
            torch.save(dict(head=head.state_dict(),identity=identity,selected_epoch=epoch+1),tmp);tmp.replace(best_path)
        else:
            bad+=1
            if bad>=10:
                for group in optimizer.param_groups:group['lr']*=.5
                bad=0
        state=dict(identity=identity,head=head.state_dict(),optimizer=optimizer.state_dict(),rng=rng.bit_generator.state,history=history,best=best,bad=bad)
        tmp=state_path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(state_path)
        save(directory/'history.json',history)
        print('FILM EPOCH',seed,epoch+1,val,flush=True)
    best_state=torch.load(best_path,map_location='cpu',weights_only=False);head.load_state_dict(best_state['head'])
    value,rows=validation(head,bank,x,y,ntrain)
    save(directory/'validation_predictions.json',dict(scope='Noisy self-permutation pairs, not clean test truth',patches=rows))
    return head,value,best_state['selected_epoch']


def starts(n,patch,stride):
    return sorted(set(range(0,n-patch+1,stride))|{n-patch})


@torch.no_grad()
def reconstruct(encoder,head,raw):
    # Author prediction normalizer: percentiles2/99.8, then invert to raw units.
    low,high=np.percentile(raw,[2,99.8]);scale=float(high-low)+1e-20
    normalized=(raw-low)/scale;total=np.zeros(raw.shape,np.float32);counts=np.zeros(raw.shape,np.uint16)
    head.eval()
    # Fixed overlapping tiles cover all126 spectral planes and all image pixels.
    for z in starts(raw.shape[0],16,8):
        for y in starts(raw.shape[1],64,32):
            for x in starts(raw.shape[2],64,32):
                sl=np.s_[z:z+16,y:y+64,x:x+64];cube=np.asarray(normalized[sl],np.float32)
                feature=encoder(cube)[None].cuda();source=torch.from_numpy(cube.copy())[None,None].cuda()
                prediction=head(feature,source)[0,0].cpu().numpy()
                total[sl]+=prediction;counts[sl]+=1
    if np.any(counts==0):raise ValueError('Uncovered FILM output voxels')
    return (total/counts*scale+low).astype(np.float32)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True);a=parser.parse_args()
    admission=admit('film_spend_reconstruction',a.model)
    manifest=json.loads(Path(admission['manifest']).read_text())
    spec=next(m for m in json.loads((OUT/'config.json').read_text())['models'] if m['model']==a.model)
    directory=OUT/'author_task_v2/results'/a.model/'film_spend_reconstruction';directory.mkdir(parents=True,exist_ok=True)
    identity=dict(manifest_sha256=admission['manifest_sha256'],model=spec,
                  implementation_sha256={str(p):sha(p) for p in [Path(__file__),ROOT/'dinov3/eval/eval_ood/film_native.py',ROOT/'scripts/unified_paper_native_backbone.py']})
    with (directory/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        final=directory/'component_result.json'
        if final.exists():
            result=json.loads(final.read_text())
            if result['identity']!=identity:raise ValueError('FILM result identity changed')
            for row in result['seeds']:
                if sha(row['prediction_path'])!=row['prediction_sha256']:raise ValueError('FILM saved prediction changed')
            return
        from unified_paper_host_admission import reserve_for_current_command as host_reserve
        host_reserve(dict(key=f"ood_film_spend:{a.model}",entrypoint=Path(__file__).name))
        from unified_paper_gpu_admission import reserve_for_current_command
        reserve_for_current_command();torch.set_num_threads(2)
        x,y,pairing=training_pairs()
        for name,array in [('input',x),('target',y)]:
            if hashlib.sha256(array.tobytes()).hexdigest()!=manifest['pairs_sha256'][name]:raise ValueError('Shared author pairs changed')
        cache=directory/'features.npy';bank=None
        try:
            encoder=FrozenSpatial(spec);bank=cache_features(encoder,x,cache)
            raw=tifffile.imread(manifest['raw']);results=[]
            for seed in manifest['seeds']:
                seed_dir=directory/f'seed{seed}';seed_dir.mkdir(exist_ok=True);target=seed_dir/'component_result.json'
                if target.exists():
                    result=json.loads(target.read_text())
                    if result['identity']!=identity or sha(result['prediction_path'])!=result['prediction_sha256']:raise ValueError('FILM completed seed identity changed')
                    results.append(result);continue
                head,value,epoch=fit(bank,x,y,manifest,seed,seed_dir,identity)
                prediction=reconstruct(encoder,head,raw)
                path=seed_dir/'reconstructed_hyperspectral.tif';tifffile.imwrite(path,prediction,metadata={'axes':'ZYX'})
                # Comparator outputs are references, never ground-truth scores.
                spectra={'wavenumber_index':list(range(len(raw))),'raw_spatial_mean':raw.mean((1,2)).tolist(),'prediction_spatial_mean':prediction.mean((1,2)).tolist()}
                for name,source in manifest['published_comparators'].items():spectra[name+'_spatial_mean']=tifffile.imread(source).mean((1,2)).tolist()
                save(seed_dir/'spectra.json',spectra)
                result=dict(protocol=PROTOCOL,task='film_spend_reconstruction',model=a.model,seed=seed,identity=identity,task_admission=admission,
                    metrics={'validation_self_permutation_mae':value},official_test_score=False,clean_ground_truth_available=False,
                    evaluation_scope=manifest['evaluation_scope'],selected_epoch=epoch,epochs=100,optimizer_updates=2000,
                    encoder_frozen=True,prediction_path=str(path),prediction_sha256=sha(path),head_path=str(seed_dir/'head_best.pth'))
                save(target,result);results.append(result);del head
            save(final,dict(protocol=PROTOCOL,task='film_spend_reconstruction',model=a.model,identity=identity,task_admission=admission,
                metrics={'validation_self_permutation_mae':float(np.mean([r['metrics']['validation_self_permutation_mae'] for r in results]))},
                completed_seeds=len(results),required_seeds=5,seeds=results,official_test_score=False,clean_ground_truth_available=False,evaluation_scope=manifest['evaluation_scope']))
        finally:
            del bank;cache.unlink(missing_ok=True)

if __name__=='__main__':main()
