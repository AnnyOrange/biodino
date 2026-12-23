"""Transmit sparse arrays only. Recreate the images from the existing 02 TIFFs on hxw."""
import cv2, hashlib, tifffile, sys
from pathlib import Path
import numpy as np

cv2.setNumThreads(1)
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def strip(root,d):
    pack=root/'inputs'/(d+'_02.npz')
    dst=root/'sparse'/pack.name
    with np.load(pack) as f:
        arrays={k:f[k] for k in f.files if k!='images'}
        np.savez_compressed(dst,**arrays,hash=sha(pack),images_hash=hashlib.sha256(f['images']).hexdigest())
    print(d,dst.stat().st_size,flush=True)


def restore(root,d):
    p=root/'sparse'/(d+'_02.npz')
    dst=root/'inputs'/p.name
    folder=Path('/data/xuzijing/benchmark/tracking/ctc_native_full')/d/'02'
    with np.load(p) as f:
        files=sorted(folder.glob('t*.tif'))
        imgs=[]
        for t in range(len(f['ptr'])-1):
            assert int(files[t].stem[1:])==t
            raw=tifffile.imread(files[t]).squeeze()
            plane=raw if raw.ndim==2 else raw.max(axis=0)
            h,w=plane.shape
            gy,gx=[max(1,round(32*s/max(h,w))) for s in (h,w)]
            lo,hi=np.percentile(plane,[1,99])
            im=np.clip((plane.astype('float32')-lo)/max(hi-lo,1e-6),0,1)
            imgs.append(np.rint(cv2.resize(im,(gx*16,gy*16),interpolation=cv2.INTER_AREA)*255).astype('uint8'))
        images=np.stack(imgs)
        assert hashlib.sha256(images).hexdigest()==f['images_hash'].item(), 'different raw images'
        tmp=dst.with_suffix('.part')
        with tmp.open('wb') as out:
            np.savez_compressed(out,ptr=f['ptr'],images=images,pool=f['pool'],nodes=f['nodes'],pairs=f['pairs'],geom=f['geom'])
        assert sha(tmp)==f['hash'].item(), 'different pack bytes'
        tmp.replace(dst)
        print(d,'byte-identical',flush=True)

if __name__=='__main__':
    root=Path(sys.argv[2])
    (root/'sparse').mkdir(exist_ok=True)
    for d in sys.argv[3:]:
        (strip if sys.argv[1]=='strip' else restore)(root,d)
