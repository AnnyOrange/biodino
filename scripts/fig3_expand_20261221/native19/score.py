"""Rescore exported instances and point lists with published matching rules."""
import json,hashlib,numpy as np,pandas as pd
from pathlib import Path
from scipy import ndimage as nd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
v=Path('outputs/02_eval_runs/fig3_expand_20261221/native19')
o=Path('plot/fig3/expansion_20261221/native19')
models=Path('plot/fig3/retrieval_candidates_20261221/fm11.txt').read_text().split()[:-1]+['official','ck24575']
assert len(set(models))==12
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(m,k):
 r=json.loads((v/'results'/m/(k+'.json')).read_text())
 assert r['task']==k and r['model']==m and r['seed']==0
 assert r['sha']==(v/'data'/(k+'.sha')).read_text()
 assert r['fit_sha']==sha(Path(__file__).with_name('fit_sr.py' if k.startswith('sr_') else 'fit.py'))
 return r
def points(a):
 a=np.unique(np.asarray(a).astype(int).reshape(-1,3),axis=0)
 vox=np.array([1.9999,.3594,.3594])
 pad=np.ceil(5/vox)
 return a[((a>=pad)&(a<np.array([46,256,256])-pad)).all(1)]*vox
def matching(g,p):
 a,b=points(g),points(p)
 assert len(a) and len(b)
 d=cdist(a,b,'sqeuclidean')
 d[d>25]=max(d.max(),26)
 tp=(d[linear_sum_assignment(d)]<=25).sum()
 pr=tp/(len(b)+1e-8);rec=tp/(len(a)+1e-8)
 return [tp,len(b)-tp,len(a)-tp,pr,rec,2*pr*rec/(pr+rec+1e-6)]
# QCANet tool uses the non-first unique labels in each instance bounding box
# and a strict >0.5 ground-truth coverage test. Preserve its candidate order.
def seg(g,p):
 n=int(p.max())+1;m=int(g.max())+1
 a=np.bincount((g.astype('int64')*n+p).ravel(),minlength=m*n).reshape(m,n)
 gt=a.sum(1);pred=a.sum(0)
 v=a[1:,1:].sum()
 iou=v/(gt[1:].sum()+pred[1:].sum()-v)
 def avg(r,b,rev):
  score=[]
  for i,sl in enumerate(nd.find_objects(r),1):
   if sl is None:continue
   best=coverage=0.
   for j in np.unique(b[sl])[1:]:
    row,col=(j,i) if rev else (i,j)
    x=a[row,col];q=x/(gt[row]+pred[col]-x)
    if q>=best:
     best=q;coverage=max(coverage,x/gt[row])
   score.append(best if coverage>.5 else 0.)
  assert score
  return np.mean(score)
 return iou,avg(g,p,False),avg(p,g,True)
def dense():
 with np.load(v/'data/bb.npz') as b:
  keys=b['ids'][b['te']];gt=b['y'][b['te']];dims=b['dims'][b['te']]
 with np.load(v/'data/sph.npz') as s:
  truth={k:g for k,g,h in zip(s['ids'],json.loads(s['y'].item()),s['te']) if h}
 assert len(keys)==44 and len(truth)==18
 bb=[];sph=[];fmd=[]
 with np.load(v/'data/fmd.npz') as data: files=data['ids'][data['te']>0]
 for m in models:
  r=check(m,'bb')
  with np.load(v/'results'/m/'bb_masks.npz') as d:
   assert np.array_equal(d['ids'],keys) and np.array_equal(d['dims'],dims)
   for key,(h,w),a,b,row in zip(keys,dims,gt,d['pred'],r['rows'],strict=True):
    q=seg(a[:,:h,:w],b[:,:h,:w])
    assert key==row[0] and abs(q[0]-row[1])<1e-9
    bb.append([m,key,*q])
  r=check(m,'sph')
  pts=json.loads((v/'results'/m/'sph_points.json').read_text())
  assert set(pts)==set(truth)
  for k,g in truth.items():sph.append([m,k,*matching(g,pts[k])])
  r=check(m,'fmd')
  with np.load(v/'results'/m/'fmd_quadrants.npz') as d:
   assert np.array_equal(d['ids'],files) and d['metrics'].shape==(3240,4,4)
   for key,stats,row in zip(files,d['metrics'],r['rows'],strict=True):
    assert key==row[0] and np.allclose(stats.mean(0),row[1:])
    src,level=key.split('/')[:2]
    fmd.append([m,key,src,level,*row[1:]])
  print(m,flush=True)
 b=pd.DataFrame(bb,columns=['model','id','IoU','SEG','MUCov'])
 s=pd.DataFrame(sph,columns=['model','id','TP','FP','FN','precision','recall','F1'])
 f=pd.DataFrame(fmd,columns=['model','id','type','level','PSNR','SSIM','input_PSNR','input_SSIM'])
 assert len(b)==12*44 and len(s)==12*18 and len(f)==12*3240
 assert f.groupby('id').input_PSNR.std().max()<1e-6
 for k,d in [('BBBC050',b),('Spheroid',s),('FMD',f)]:d.to_csv(o/(k+'_test.csv'),index=False)
 f.groupby(['model','type','level']).mean(numeric_only=True).to_csv(o/'FMD_conditions.csv')
 b=b.groupby('model').mean(numeric_only=True)*100
 s=s.groupby('model')[['F1','precision','recall']].mean()*100
 main=f[f.type!='test_mix'].groupby('model').mean(numeric_only=True)
 mix=f[f.type=='test_mix'].groupby('model').mean(numeric_only=True).add_prefix('mix_')
 a=pd.concat([b,s,main,mix],axis=1).loc[models]
 a.to_csv(o/'three.csv')
 print(a[['IoU','SEG','MUCov','F1','PSNR','SSIM']].round(5))
if __name__=='__main__':dense()
