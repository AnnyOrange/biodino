from pathlib import Path
import hashlib,json,zipfile,io,sys
from PIL import Image
import numpy as np, pandas as pd, tifffile
r=Path('outputs/02_eval_runs/fig3_expand_20261221')
dest=r/'native19/data'
def pack(task,**kw):
 p=dest/(task+'.npz')
 with p.with_suffix('.tmp').open('wb') as stream:np.savez_compressed(stream,**kw)
 p.with_suffix('.tmp').replace(p)
 sha=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):sha.update(b)
 p.with_suffix('.sha').write_text(sha.hexdigest())
 print(task,p.stat().st_size,sha.hexdigest(),flush=True)
if 'sph' in sys.argv:
 rows=json.loads(Path('outputs/02_eval_runs/unified_paper/spheroid_spatial_audit.json').read_text())['records']
 data=[];y=[];te=[];ids=[]
 for a in sorted(rows,key=lambda a: (a['split']=='test',a['image'])):
  p=Path(a['image']); assert hashlib.sha256(p.read_bytes()).hexdigest()==a['sha256']
  v=tifffile.imread(p)
  assert v.shape==(46,256,256) and v.min()>=0 and v.max()<=1
  data.append(np.rint(v*255).astype('uint8'))
  y.append(pd.read_csv(a['points'])[['axis-0','axis-1','axis-2']].values.tolist())
  te.append(a['split']=='test')
  ids.append(a['split']+'/'+a['sample']+'/'+p.stem)
 assert len(data)==48 and sum(te)==18
 pack('sph',x=data,y=json.dumps(y),ids=ids,te=te)
if 'bb' in sys.argv:
 a,b=[zipfile.ZipFile(r/f'round2/raw/BBBC050_{i}.zip') for i in ('Images','GroundTruth')]
 def read(z,k):
  f=Image.open(io.BytesIO(z.read(k)))
  assert f.n_frames==51
  return np.stack([np.asarray(f.seek(i) or f) for i in range(51)])
 xs=[];ys=[];ids=[];te=[];dims=[]
 for split in ['train','test']:
  for k in sorted(i for i in a.namelist() if i.startswith('Images/'+split+'/Images/') and i.endswith('.tif')):
   v=read(a,k);y=read(b,'GroundTruth/'+split+'/GroundTruth_QCANet/'+Path(k).name)
   assert v.shape==y.shape and y.max()>0
   lo,hi=np.percentile(v,[.5,99.98])
   x=np.rint(255*np.clip((v.astype('f')-lo)/(hi-lo),0,1)).astype('uint8')
   dims.append(x.shape[1:]);pad=((0,0),(0,140-x.shape[1]),(0,140-x.shape[2]))
   xs.append(np.pad(x,pad));ys.append(np.pad(y,pad));ids.append(k);te.append(split=='test')
 assert len(ids)==165 and sum(te)==44
 pack('bb',x=xs,y=ys,dims=dims,ids=ids,te=te)
if 'fmd' in sys.argv:
 base=Path('/mnt/huawei_deepcad/benchmark/Generation/FMD/extracted')
 folders=sorted(f for f in base.iterdir() if (f/'gt').exists() and f.name!='test_mix')
 assert len(folders)==12
 rng=np.random.default_rng(0)
 inputs=[];gt=[];index=[];ids=[];te=[];target={}
 def image(p):
  x=np.asarray(Image.open(p))
  assert x.shape==(512,512) and x.dtype==np.uint8
  return x
 def add(p,g,k):
  if g not in target:target[g]=len(gt);gt.append(image(g))
  index.append(target[g]);inputs.append(image(p));ids.append(str(p.relative_to(base)));te.append(k)
 for k in [0,1,2]:
  for noise in ['raw','avg2','avg4','avg8','avg16']:
   if k==2:
    for p in sorted((base/'test_mix'/noise).glob('*.png')):add(p,p.parent.parent/'gt'/p.name,k)
    continue
   for folder in folders:
    for i in range(1,21):
     if (i==19)!=bool(k):continue
     files=sorted((folder/noise/str(i)).glob('*.png'))
     assert len(files)==50,(folder,noise,i,len(files))
     for p in (files if k else [files[int(rng.integers(50))]]):add(p,folder/'gt'/str(i)/'avg50.png',k)
 assert list(np.bincount(te))==[1140,3000,240] and len(gt)==288
 assert not {hashlib.sha256(g).digest() for g in gt[:228]}&{hashlib.sha256(g).digest() for g in gt[228:]}
 pack('fmd',x=inputs,y=gt,idx=index,ids=ids,te=te)
