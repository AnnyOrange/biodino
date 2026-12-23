"""One frozen last-block feature per annotated mask. No trajectories enter the encoder."""
import hashlib,io,zipfile,time,sys
from pathlib import Path
import numpy as np
import tifffile,torch
from torch.nn.functional import pad
from backbone import load,digest

def aggregate(x,mask,patch=16):
    # Adjoint of bilinear interpolation (align_corners=False), averaged over each marker.
    h,w=mask.shape
    y,z=np.nonzero(mask)
    labels,ids,mass=np.unique(mask[y,z],return_inverse=True,return_counts=True)
    H,W=(h+patch-1)//patch,(w+patch-1)//patch
    assert x.shape[0]==H*W
    if not len(labels):
        return labels,np.zeros((0,x.shape[1]),'float16')
    v=(y+.5)/patch-.5
    u=(z+.5)/patch-.5
    i,j=np.floor(v).astype(int),np.floor(u).astype(int)
    pool=np.zeros((len(labels),H*W),np.float32)
    for row,a in [(i,1-v+i),(i+1,v-i)]:
        for col,b in [(j,1-u+j),(j+1,u-j)]:
            index=row.clip(0,H-1)*W+col.clip(0,W-1)
            np.add.at(pool,(ids,index),a*b/mass[ids])
    assert np.allclose(pool.sum(1),1,atol=1e-4)
    f=(torch.as_tensor(pool,device=x.device) @ x.float()).half().cpu().numpy()
    assert np.isfinite(f).all()
    return labels,f

@torch.inference_mode()
def encode(net,archive,d,seq):
    model,mean,std=net
    rows,keys=[],[]
    with zipfile.ZipFile(archive) as z:
        paths=sorted(p for p in z.namelist() if p.startswith(f'{d}/{seq}/t') and p.endswith('.tif'))
        assert paths
        def read(path):
            return tifffile.imread(io.BytesIO(z.read(path))).squeeze()
        for t,p in enumerate(paths):
            suffix=p.rsplit('/t',1)[1]
            assert int(suffix[:-4])==t
            im=read(p).astype('float32')
            mask=read(f'{d}/{seq}_GT/TRA/man_track{suffix}')
            assert im.shape==mask.shape and im.ndim==2
            lo,hi=np.percentile(im,[1,99])
            gray=np.clip((im-lo)/max(hi-lo,1e-6),0,1).astype('float32')
            h,w=im.shape
            x=torch.as_tensor(gray,device=mean.device)[None,None]
            x=pad((x-mean)/std,(0,-w%16,0,-h%16),mode='reflect')
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                feat=model.get_intermediate_layers(x,n=[39])[0][0]
            labels,vec=aggregate(feat,mask)
            keys.extend((t,int(a)) for a in labels)
            rows.append(vec)
            if (t+1)%50==0 or t in (0,len(paths)-1):
                print(time.ctime(),d,seq,t+1,len(paths),len(keys),'peak MiB',torch.cuda.max_memory_allocated()//2**20,flush=True)
    return np.asarray(keys,dtype=np.int32),np.vstack(rows)

def main():
    root,tag,weight,config,data=sys.argv[1:6]
    root,weight,config,data=map(Path,(root,weight,config,data))
    if tag=='official':
        weight_hash=digest(weight)
        assert weight_hash.startswith('a955f4ea')
    else:
        a,b,weight_hash=(weight.parent/'VERIFIED').read_text().split()
        assert a=='VERIFIED' and tag=='ck'+b
    net=load(weight,config)
    for d in sys.argv[6:]:
        archive=data/(d+'.zip')
        expected=(root/'expected'/(d+'.sha256')).read_text().split()[0]
        assert digest(archive)==expected
        for seq in ['02','01']:
            dst=root/'features'/tag/f'{d}_{seq}.npz'
            dst.parent.mkdir(exist_ok=True,parents=True)
            assert not dst.exists(),dst
            keys,vec=encode(net,archive,d,seq)
            assert len(set(map(tuple,keys)))==len(vec)
            with dst.with_suffix('.part').open('wb') as f:
                np.savez_compressed(f,keys=keys,x=vec,archive_sha=expected,weight_sha=weight_hash,
                                    cfg_sha=digest(config),code_sha=digest(Path(__file__)),tag=tag)
            dst.with_suffix('.part').replace(dst)

if __name__=='__main__':
    main()
