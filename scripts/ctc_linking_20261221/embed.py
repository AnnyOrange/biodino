"""Frozen 7B inference. Takes input packs only. No access to reference tracks."""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from dinov3.configs import get_default_config
from dinov3.models import build_model_from_cfg

LAYERS = (19,29,39)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def load(weight, config):
    cfg = OmegaConf.merge(get_default_config(), OmegaConf.load(config))
    assert not cfg.student.fp8_enabled
    model, dim = build_model_from_cfg(cfg, only_teacher=True)
    assert dim==4096 and len(model.blocks)==40 and model.patch_size==16
    state = torch.load(weight,map_location='cpu',weights_only=False,mmap=True)
    if 'teacher' in state:
        state = {k.removeprefix('backbone.'):v for k,v in state['teacher'].items() if k.startswith('backbone.')}
    model.to_empty(device='cpu')
    model.load_state_dict(state,strict=True)
    model.eval().requires_grad_(False).cuda()
    assert next(model.parameters()).dtype == torch.float32
    print('strict load',len(state),'keys',weight,torch.cuda.get_device_name(),flush=True)
    mean,std = [torch.tensor(list(x),device='cuda')[None,:,None,None]
                for x in (cfg.crops.rgb_mean,cfg.crops.rgb_std)]
    return model,mean,std


@torch.inference_mode()
def compute(network, pack, batch):
    model,mean,std = network
    with np.load(pack) as data:
        images,ptr,pool,pairs = [data[k] for k in ['images','ptr','pool','pairs']]
    keys = [f'l{n}_{mode}' for n in LAYERS for mode in ('raw','center')]
    result = np.empty((len(pairs),len(keys)),np.float32)
    previous = {}
    for t in range(0,len(images),batch):
        x = torch.as_tensor(images[t:t+batch],device='cuda')[:,None].float()/255
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            feats = model.get_intermediate_layers((x-mean)/std,n=LAYERS)
        a,b = ptr[t],ptr[t+len(x)]
        n = int(b-a)
        sub = pool[(pool[:,0]>=a)&(pool[:,0]<b)]
        index = sub[:,0].astype('int64') - a
        tokens = feats[0].shape[1]
        frame = np.repeat(np.arange(len(x)),np.diff(ptr[t:t+len(x)+1]))
        mat = np.zeros((n,len(x)*tokens),dtype='float32')
        mat[index,frame[index]*tokens+sub[:,1].astype('int64')] = sub[:,2]
        assert np.allclose(mat.sum(1),1,atol=1e-5)
        matrix = torch.as_tensor(mat,device='cuda')
        current = (pairs[:,1]>=a)&(pairs[:,1]<b)
        first = ptr[max(0,t-1)]
        idx = torch.as_tensor(pairs[current]-first,dtype=torch.long,device='cuda')
        assert not len(idx) or (idx.min()>=0 and idx.max()<b-first)
        for k,tensor in enumerate(feats):
            values = tensor.float()
            pooled = matrix @ values.flatten(0,1)
            for off,vec in enumerate((pooled,pooled-values.mean(1)[frame])):
                c = 2*k+off
                normed = torch.nn.functional.normalize(vec,dim=-1)
                full = torch.cat([previous[c],normed]) if t else normed
                dots = [(full[q[:,0]]*full[q[:,1]]).sum(1) for q in idx.split(2048)]
                result[current,c] = torch.cat(dots).cpu().numpy()
                previous[c] = normed[int(ptr[t+len(x)-1]-a):].clone()
        del feats, tensor, values, full, pooled, matrix, normed
        if t%100==0:
            print(pack.name,t+len(x),'/',len(images),'peak MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    assert np.isfinite(result).all() and np.abs(result).max(initial=0)<=1.001
    return keys,result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('name')
    parser.add_argument('weight',type=Path)
    parser.add_argument('config',type=Path)
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--sets',nargs='+',default=['DIC-C2DH-HeLa','Fluo-N2DL-HeLa'])
    args = parser.parse_args()
    start=time.time()
    print('starting',args.name,flush=True)
    if args.name.startswith('ck'):
        marker=(args.weight.parent/'VERIFIED').read_text().strip().split()
        assert marker[:2]==['VERIFIED',args.name[2:]] and len(marker[2])==64
        weight_id=marker[2]
    else:
        weight_id=args.weight.name
    net=load(args.weight,args.config)
    out=args.root/'scores'/args.name
    out.mkdir(parents=True,exist_ok=True)
    for seq in ['01','02']:
        for domain in args.sets:
            pack=args.root/'inputs'/f'{domain}_{seq}.npz'
            dest=out/pack.name
            assert not dest.exists(), dest
            keys,result=compute(net,pack,args.batch)
            tmp=dest.with_suffix('.part')
            with tmp.open('wb') as f:
                np.savez_compressed(f,keys=keys,cosine=result,input_hash=digest(pack),
                     config_hash=digest(args.config),weight_id=weight_id,script=digest(Path(__file__)))
            tmp.replace(dest)
            print(dest,len(result),round(time.time()-start,1),'seconds',flush=True)


if __name__=='__main__':
    main()
