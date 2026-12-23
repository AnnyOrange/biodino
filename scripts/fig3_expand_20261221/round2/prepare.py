from pathlib import Path
import csv,io,zipfile,hashlib,os,re,sys
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes
from sklearn.model_selection import GroupKFold
X=Path('outputs/02_eval_runs/fig3_expand_20261221/round2')
r=X/'raw'
D=Path('/mnt/huawei_deepcad/benchmark')
V=D/'ood/ood_regression/datasets'
def zipdata(f):
 z=zipfile.ZipFile(r/f)
 return {Path(k).stem: (z,k) for k in sorted(z.namelist()) if k.lower().endswith(('.tif','.tiff','.jpg','.png','.bmp','.jpeg')) and not k.startswith('__MACOSX') and not Path(k).name.startswith('.')}
def read(p):
 if isinstance(p,tuple):p=io.BytesIO(p[0].read(p[1]))
 with Image.open(p) as im:return np.array(im)
def scale(a,s=224,mask=False):
 a=np.asarray(a)
 if mask:
  if a.ndim==3:a=a[:,:,:3].any(-1)
  a=(a>0).astype('uint8')
 else:
  if a.ndim==3:a=a[:,:,:3]
  if a.ndim==2:
   a=a.astype(float);a=np.rint((a-a.min())*255/max(float(np.ptp(a)),1.e-9)).astype('uint8')
   a=np.repeat(a[...,None],3,-1)
  assert a.dtype==np.uint8
 im=Image.fromarray(a);w,h=im.size;m=max(w,h)
 b=Image.new(im.mode,(m,m),0 if mask else tuple(np.rint(a.mean((0,1))).astype(int)))
 b.paste(im,((m-w)//2,(m-h)//2))
 return np.array(b.resize((s,s),Image.Resampling.NEAREST if mask else Image.Resampling.BICUBIC))
def save(name,kind,items,cv=0):
 dest=X/'data'/(name+'.npz')
 if dest.exists():return
 s=448 if kind=='seg' else 224
 ids,x,y,g,split=zip(*items)
 ids=np.array(ids);g=np.array(g);x=np.stack(x);y=np.array(y);split=np.array(split)
 if y.dtype.kind=="U":y=np.unique(y,return_inverse=True)[1]
 assert len(set(ids))==len(x) and np.isfinite(y).all() and x.shape==(len(x),s,s,3)
 if cv>0:
  split=np.zeros(len(x),int)
  for i,(_,te) in enumerate(GroupKFold(cv).split(x,groups=g)):split[te]=i
  assert len(np.unique(split))==cv
 if cv<0:cv=-cv
 if kind=="seg":assert y.shape==(len(x),s,s) and y.min()==0 and y.max()==1
 dig=[hashlib.sha256(a).hexdigest() for a in x]
 assert len(set(dig))==len(x),(name,'duplicate image',len(x)-len(set(dig)))
 print(name,kind,len(x),len(set(g)),np.unique(split,return_counts=True),y.mean(),flush=True)
 with dest.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,x=x,y=y,ids=ids,groups=g,fold=split,kind=kind,cv=cv)
 dest.with_suffix('.tmp').replace(dest)
def seg(i,x,y,g=None,fold=-1):
 assert x.shape[:2]==y.shape[:2],(i,x.shape,y.shape)
 return str(i),scale(x,448),scale(y,448,True),str(i if g is None else g),fold
def initial():
 p=V/'VGG_Cell_Counting/extracted'
 save('vgg','reg',[(f.stem,scale(read(f)),int((read(f.with_name(f.name.replace('cell','dots')))[:,:,0]>0).sum()),f.stem,int(int(f.stem[:3])>100)) for f in sorted(p.glob('*cell.png'))])
 p=V/'IDCIA/extracted/IDCIA';l={i.name:i for i in p.glob('images/*/*.tiff')}
 annotation={i.stem.lower():i for i in p.glob('ground_truth/*/*.csv')}
 a=[]
 for s,t in [('train',0),('test',1)]:
  for row in csv.reader((p/(s+'.csv')).open()):
   if not row or not row[0].strip():continue
   f=l[row[0]];ann=annotation[f.stem.lower()]
   cnt=sum(1 for row in csv.reader(ann.open()) if row and row[0].strip().lower()!='x')
   a.append((f.name,scale(read(f)),cnt,'_'.join(f.stem.lower().split('_')[:5]),t))
 common={g for _,_,_,g,t in a if t==1}
 a=[v for v in a if v[-1] or v[-2] not in common]
 save('idcia','reg',a)
 b=zipdata('BBBC002_v1_images.zip')
 rows=list(csv.reader((r/'BBBC002_v1_counts.txt').open(),delimiter='\t'))[1:]
 save('bbbc002','reg',[(k,scale(read(b[k])),(float(v)+float(w))/2,k.split('_')[1],-1) for k,v,w in rows],5)
 z=zipfile.ZipFile(r/'TNBC.zip')
 save('tnbc','seg',[seg(Path(f).stem,read((z,f)),read((z,f.replace('/Slide_','/GT_'))),Path(f).stem.split('_')[0]) for f in sorted(z.namelist()) if f.startswith('TNBC_NucleiSegmentation/Slide_') and f.endswith('.png')],5)
 a=[]
 for sub in ('000','015','030','045','060'):
  bg=zipdata('BBBC004_v1_'+sub+'_images.zip');gt=zipdata('BBBC004_v1_'+sub+'_foreground.zip')
  for k in gt:a.append(seg(sub+'_'+k,read(bg[k+'GRAY']),read(gt[k]),sub))
 save('bbbc004','seg',a,5)
 for num in ('007','008'):
  bg=zipdata('BBBC'+num+'_v1_images.zip');gt=zipdata('BBBC'+num+'_v1_'+('outlines' if num=='007' else 'foreground')+'.zip')
  a=[]
  for k in sorted(bg):
   if num=='007':
    if not ('_D_' in k or k.endswith(('d','d0'))):continue
    y=read(gt[k]);y=binary_fill_holes(y==0 if y.mean()>.5*y.max() else y>0)
    g=k
   else:
    if not k.endswith('channel1'):continue
    y=read(gt[k]);g=k.split('_slice')[0]
   a.append(seg(k,read(bg[k]),y,g))
  save('bbbc'+num,'seg',a,4 if num=='007' else 2)
if __name__=='__main__':initial()
