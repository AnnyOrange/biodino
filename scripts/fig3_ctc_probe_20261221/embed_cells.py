"""The extractor reads only pixel arrays. It never opens the truth file."""
import hashlib,json,time,sys
import numpy as np
import torch
from torch.nn import functional as F
from design import work,sets,models,sha,Path
from encoder import make_encoder,model
assert model in models
np.random.seed(0)
torch.manual_seed(0)
torch.set_num_threads(2)
bs=16 if model in ('official','ck26383','genbio_pathfm','musk') else 32
if model=='cytoself': bs=8
enc=make_encoder(model)
if getattr(enc,'model',None) is not None:
    enc.model.eval()
if hasattr(enc,'features') and hasattr(enc.features,'model'):
    enc.features.model.eval()
@torch.inference_mode()
def forward(pixels):
    x=torch.as_tensor(pixels,device='cuda',dtype=torch.float32)[:,None]/255.
    x=F.interpolate(x,(224,224),mode='bilinear',align_corners=False).repeat(1,3,1,1)
    if hasattr(enc,'features'):
        z=enc.features(x).float().mean((2,3))
    else:
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            if hasattr(enc,'channel_policy'):
                t=enc.transform.transforms[-1](x)
                patch=enc.model.backbone.get_intermediate_layers(t,n=1)[0]
            elif getattr(enc,'adapter',None) is not None:
                ad=enc.adapter
                _,patch,shape=ad.tokens(ad.preprocess(x))
                assert patch.shape[1]==shape[0]*shape[1]
            elif model=='genbio_pathfm':
                t=(x-x.new_tensor(enc.mean)[None,:,None,None])/x.new_tensor(enc.std)[None,:,None,None]
                _,patch=enc.model.forward_with_patches(t.contiguous())
            else:
                raise ValueError(model)
        assert patch.ndim==3
        z=patch.float().mean(1)
    assert z.ndim==2 and z.shape[0]==len(pixels)
    return F.normalize(z,dim=1).half().cpu().numpy()

def extract(d,seq):
    name=f'{d}_{seq}.npz'
    dest=work/'features'/model/name
    dest.parent.mkdir(exist_ok=True,parents=True)
    assert not dest.exists(),dest
    inp=work/'inputs'/name
    while not inp.is_file():
        if (work/'STOP').exists() or time.monotonic()-started>7200:
            raise RuntimeError(f'missing input {name}')
        time.sleep(10)
    with np.load(inp) as f:
        pix,digest=f['pixels'],str(f['digest'])
    assert digest==hashlib.sha256(memoryview(pix)).hexdigest()
    arr=[]
    for i in range(0,len(pix),bs):
        if (work/'STOP').exists():raise InterruptedError('STOP')
        arr.append(forward(pix[i:i+bs]))
        if i%4096==0:print(time.ctime(),model,name,i,len(pix),arr[-1].shape,flush=True)
    x=np.concatenate(arr)
    assert len(x)==len(pix) and np.isfinite(x).all()
    assert np.allclose(np.linalg.norm(x.astype('float32'),axis=1),1.,atol=.002)
    with dest.with_suffix('.tmp').open('wb') as fp:
        np.savez(fp,x=x,tag=model,digest=digest,extract_sha=sha(__file__),
                 protocol=sha(work/'code/PROTOCOL.md'),loader=sha(work/'code/encoder.py'))
    dest.with_suffix('.tmp').replace(dest)
    print('done',name,x.shape,torch.cuda.max_memory_allocated()//2**20,flush=True)

started=time.monotonic()
for seq in ('01','02'):
    for d in sets:
        extract(d,seq)
