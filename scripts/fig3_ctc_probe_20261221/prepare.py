"""Extract crops using only current-frame locations. Identity keys go to a separate score file."""
import io, zipfile, os, sys
import numpy as np
import tifffile
from design import Path,work,sets,sha,width

def read_split(d,seq):
    archive=Path(os.environ['ARCHIVES'])/(d+'.zip')
    zipsha=sha(archive)
    assert zipsha==(work/'expected'/(d+'.sha256')).read_text().split()[0]
    crops=[]; keys=[]; coords=[]; ptr=[0]
    with zipfile.ZipFile(archive) as z:
        paths=sorted(p for p in z.namelist() if p.startswith(d+'/'+seq+'/t') and p.endswith('.tif'))
        tracks=np.loadtxt(io.BytesIO(z.read(f'{d}/{seq}_GT/TRA/man_track.txt')),dtype=int,ndmin=2)
        for t,p in enumerate(paths):
            if (work/'STOP').exists():raise InterruptedError
            suffix=p.rsplit('/t',1)[1]
            assert int(suffix[:-4])==t
            def read(name):
                return tifffile.imread(io.BytesIO(z.read(name))).squeeze()
            x=read(p)
            mask=read(f'{d}/{seq}_GT/TRA/man_track{suffix}')
            assert mask.shape==x.shape and x.ndim==2
            y,u=np.nonzero(mask)
            ids,order,index,count=np.unique(mask[y,u],return_index=True,return_inverse=True,return_counts=True)
            index=index.ravel()
            cy=np.bincount(index,weights=y)/count
            cx=np.bincount(index,weights=u)/count
            lo,hi=np.percentile(x,[1,99])
            im=np.pad(np.rint(np.clip((x.astype('float64')-lo)/max(1.,hi-lo),0,1)*255).astype('uint8'),width//2,mode='reflect')
            for k in np.argsort(order):
                a,b=round(cy[k]),round(cx[k])
                crops.append(im[a:a+width,b:b+width].copy())
                coords.append((cy[k],cx[k]))
                keys.append((t,int(ids[k])))
            ptr.append(len(keys))
    assert len(paths)>1 and set(keys)=={(t,int(i)) for i,a,b,_ in tracks for t in range(a,b+1)}
    assert len(set(keys))==len(keys)
    inp=work/'inputs'/f'{d}_{seq}.npz'
    truth=work/'truth'/inp.name
    assert not inp.exists()
    pixels=np.stack(crops)
    digest=hashlib_sha(pixels)
    np.savez(truth,keys=np.asarray(keys),coords=np.asarray(coords),tracks=tracks,digest=digest)
    with inp.with_suffix('.tmp').open('wb') as f:
        np.savez(f,pixels=pixels,ptr=np.array(ptr),digest=digest,zipsha=zipsha)
    inp.with_suffix('.tmp').replace(inp)
    print(d,seq,len(paths),len(keys),digest,flush=True)

def hashlib_sha(p):
    import hashlib
    return hashlib.sha256(memoryview(p)).hexdigest()
if __name__=='__main__':
    for seq in sys.argv[1:]:
        assert seq in ['01','02']
        for d in sets:
            read_split(d,seq)
