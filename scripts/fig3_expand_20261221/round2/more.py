from prepare import *
from sklearn.model_selection import StratifiedKFold
def strat(name,items,kind='cls',cv=5):
 from collections import Counter
 d=[hashlib.sha256(i[1]).digest() for i in items];counts=Counter(d)
 print(name,'exclude duplicated groups',[i[0] for i,k in zip(items,d) if counts[k]>1])
 items=[i for i,k in zip(items,d) if counts[k]==1]
 labels=np.array([a[2] for a in items]);ids=np.arange(len(labels))
 split=np.zeros(len(labels),int)
 for n,(_,te) in enumerate(StratifiedKFold(cv,shuffle=True,random_state=20261221).split(ids,labels)):split[te]=n
 save(name,kind,[(k,x,l,k,int(z)) for (k,x,l),z in zip(items,split)],-cv)
def more():
 if not (X/"data/bbbc020.npz").exists():early()
 later()
def early():
 for num in ('003','009'):
  bg=zipdata('BBBC'+num+'_v1_images.zip');gt=zipdata('BBBC'+num+'_v1_'+('outlines' if num=='009' else 'foreground')+'.zip')
  def mask(k):
   a=read(gt[k])
   return a if num=='003' else binary_fill_holes(a==0 if a.mean()>.5*a.max() else a>0)
  save('bbbc'+num,'seg',[seg(k,read(bg[k]),mask(k),k[:7] if num=='003' else k.split('-')[0]) for k in bg],3 if num=='003' else 2)
 bg=zipdata('BBBC010_v2_images.zip');gt=zipdata('BBBC010_v1_foreground.zip')
 a=[]
 for k in sorted(bg):
  if '_w1_' in k:
   well=k.split('_w1_')[0][-3:];a.append(seg(well,read(bg[k]),read(gt[well+'_binary'])[:,:,:3],well[0]))
 save('bbbc010','seg',a,4)
 bg=zipdata('TScratch.zip')
 save('bbbc019','seg',[seg(k,read(bg[k]),read(bg[k+'_manual']),'PC2' if k.startswith('PC2') else 'starve') for k in bg if k+'_manual' in bg],2)
 z=zipfile.ZipFile(r/'BBBC018_v1_images.zip');gt=zipdata('BBBC018_v1_outlines.zip')
 a=[]
 for k in z.namelist():
  if not k.endswith('-DNA.DIB'):continue
  key=Path(k).name[:5];v=key+'-nuclei'
  if v not in gt:continue
  data=z.read(k);assert len(data)==524340
  x=np.frombuffer(data[-524288:],dtype='<u2').reshape(512,512)  # DNA.DIB raw rows match the distributed masks directly
  y=binary_fill_holes(read(gt[v])>0)
  a.append(seg(key,x,y))
 save('bbbc018','seg',a,5)
 bg=zipdata('BBBC020_v1_images.zip');gt=zipdata('BBBC020_v1_outlines_cells.zip')
 a=[]
 for k in sorted(bg):
  if not k.endswith('_c1'):continue
  masks=[q for q in gt if q.startswith(k+'_')]
  if not masks:continue
  x=read(bg[k]);y=np.zeros(x.shape[:2],bool)
  for q in masks:y|=binary_fill_holes(read(gt[q])>0)
  a.append(seg(k,x,y,re.sub(r' *[0-9]_c1$','',k)))
 save('bbbc020','seg',a,4)
def later():
 bg=zipdata(next(r.glob('Pollen*zip')).name)
 strat('pollen23',[(k,scale(read(bg[k])),re.split(r'[_ (0-9]',k)[0]) for k in sorted(bg)],'ret')
 for n in ('015','016'):
  bg=zipdata('BBBC'+n+'_v1_images.zip')
  a=[]
  for k in sorted(bg):
   if n=='015':
    if not k.endswith('_0'):continue
    w=int(k.split('_')[0])-49;fold=w//12;lab=(w%12)//4
    x=np.stack([read(bg[k])[...,0],read(bg[k[:-1]+'1'])[...,0],np.zeros((768,1000),dtype=np.uint8)],-1)
   else:
    if not k.endswith('d0'):continue
    w=int(k.split('_O')[1][:2])-1;fold=w%2
    dos=[float(q) for q in (r/'BBBC016_v1_platemap.txt').read_text().splitlines()[1:] if q.strip()]
    assert len(dos)==72
    v=dos[w*3];lab=int(v>=.03)+int(v>=1)
    x=np.stack([np.zeros((512,512),dtype=np.uint8),read(bg[k[:-1]+'2']),read(bg[k])],-1)
   a.append((k,scale(x),lab,w,fold))
  save('bbbc'+n,'cls',a,-(3 if n=='015' else 2))
if __name__=='__main__':more()
