"""Define fixed screening sets once for all models. Full image padded to square."""
import csv,io,zipfile,os,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import pandas as pd
root=Path('/mnt/huawei_deepcad/benchmark')
out=Path('outputs/02_eval_runs/fig3_expand_20261221/data')
def spatial(x,mask=False):
    im=Image.fromarray(x)
    w,h=im.size
    s=max(w,h)
    bg=0 if mask else tuple(np.rint(x.mean((0,1))).astype(int))
    a=Image.new(im.mode,(s,s),bg)
    a.paste(im,((s-w)//2,(s-h)//2))
    return np.asarray(a.resize((672,672),Image.Resampling.NEAREST if mask else Image.Resampling.BICUBIC))
def grey(x,percentile=False):
    x=x.astype(float)
    lo,hi=np.percentile(x,[1,99]) if percentile else (x.min(),x.max())
    assert hi>lo
    return np.rint(np.clip((x-lo)*255/(hi-lo),0,255)).astype('uint8')
def save(key,**more):
    x=np.array(xs)
    assert x.shape[1:]==(672,672,3) and x.dtype==np.uint8
    assert len(x)==len(ids)==len(set(ids))
    with (out/(key+'.tmp')).open('wb') as f:
        np.savez_compressed(f,x=x,ids=ids,**more)
    (out/(key+'.tmp')).replace(out/(key+'.npz'))
    print(key,x.shape,flush=True)
def read(z,key):
    return Image.open(io.BytesIO(z.read(key)))
if os.getenv('PACK')=='glas' and not (out/'glas.npz').exists():
    z=zipfile.ZipFile(next((root/'segmentation/GlaS_MICCAI2015').glob('*.zip')))
    df=pd.read_csv(io.BytesIO(z.read('Warwick_QU_Dataset/Grade.csv')),skipinitialspace=True)
    xs=[];ids=[];masks=[]
    for i in df.name:
        p='Warwick_QU_Dataset/'+i
        xs.append(spatial(np.asarray(read(z,p+'.bmp').convert('RGB'))))
        masks.append(spatial((np.asarray(read(z,p+'_anno.bmp'))>0).astype('uint8'),True))
        ids.append(i)
    assert len(ids)==165
    print(df.iloc[:,2].value_counts())
    save('glas',mask=masks,y=(df.iloc[:,2].str.strip()=='malignant').to_numpy().astype(int),
        split=np.array([i.split('_')[0] for i in ids]),group=df.iloc[:,1].to_numpy(int))
if os.getenv('PACK')=='cellfm' and not (out/'cellfm.npz').exists():
    r=root/'ood/ood_regression/datasets/CellFMCount/extracted'
    df=pd.read_csv(r/'metadata.csv')
    df=df[(df.staining=='DAPI') & ~df.id.isin([2840,2877,2839,2876,2842,2882,2843,2883,2841,2879,2846,2884])].sort_values('id')
    ids=df.id.tolist()
    assert len(ids)==1361 and df.cell_count.sum()==383565
    xs=[]
    for i in ids:
        a=grey(np.asarray(Image.open(r/'img'/f'{i}.tiff').convert('L')))
        xs.append(spatial(np.repeat(a[:,:,None],3,axis=2)))
    assert len({hashlib.sha256(x).hexdigest() for x in xs})==1361
    save('cellfm',y=df.cell_count.to_numpy(),split=np.where(df.set=='trainval','train','test'))
if os.getenv('PACK')=='bbbc021' and not (out/'bbbc021.npz').exists():
    r=root/'Generation/BBBC021/images'
    df=pd.read_csv('plot/fig3/retrieval_candidates_20261221/bbbc021_fields.csv')
    xs=[];ids=[]
    for j,row in df.iterrows():
        v=[grey(np.asarray(Image.open(r/row.plate/row['Image_FileName_'+ch])),True) for ch in ('Actin','Tubulin','DAPI')]
        xs.append(spatial(np.stack(v,-1)))
        ids.append(row.Image_FileName_DAPI)
        if j%200==0:print('BBBC021',j,flush=True)
    assert len(ids)==2528
    save('bbbc021',compound=df.compound.to_numpy(str),dose=df.concentration.to_numpy(),week=df.week.to_numpy(str),
         well=(df.plate+'_'+df.well).to_numpy(str),y=df.moa.to_numpy(str))
if os.getenv('PACK')=='nuclei672' and not (out/'nuclei672.npz').exists():
    import time
    r=out/'BBBC039'
    for _ in range(360):
        if (r/'images.zip').exists():break
        time.sleep(10)
    z,m,a=[zipfile.ZipFile(r/(s+'.zip')) for s in ('images','masks','metadata')]
    ims={Path(f).stem:f for f in z.namelist() if f.startswith('images/') and not f.endswith('/')}
    ids=[];xs=[];masks=[];split=[]
    for part in ['training','test']:
        for name in a.read('metadata/'+part+'.txt').decode().splitlines():
            name=name.strip()
            if not name:continue
            nam=Path(name).stem
            g=grey(np.asarray(read(z,ims[nam])).squeeze())
            mask=np.asarray(read(m,'masks/'+nam+'.png').convert('RGB')).any(-1)
            xs.append(spatial(np.repeat(g[:,:,None],3,axis=2)))
            masks.append(spatial(mask.astype('uint8'),True))
            ids.append(nam)
            split.append('train' if part=='training' else 'test')
    assert len(ids)==150
    save('nuclei672',split=split,mask=masks)
