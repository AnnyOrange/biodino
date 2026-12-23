"""Independent spatial matching. Original JSONs remain untouched."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from pathlib import Path
import json,csv,sys,collections
D=Path('release/medaka_test_data')
results=Path('results')
names=['NORMAL','NODAL','BOOM']
def boxes(a):return np.array([[r[k] for k in ('tlx','tly','brx','bry')] for r in a],float).reshape(-1,4)
def area(a):return np.maximum(a,0).prod(axis=-1)
def overlaps(a,b):
 x,y=boxes(a)[:,None],boxes(b)[None,:]
 i=area(np.minimum(x[...,2:],y[...,2:])-np.maximum(x[...,:2],y[...,:2]))
 return i/np.maximum(1,area(x[...,2:]-x[...,:2])+area(y[...,2:]-y[...,:2])-i)
def pairs(iou,threshold):
 ok=iou>=threshold
 ii,jj=linear_sum_assignment(-(ok*(max(iou.shape)+1)+iou*ok))
 return {i:j for i,j in zip(ii,jj) if ok[i,j]}
def data(f):return json.loads(f.read_text())['detection_list']
def summary(y,p):
 c=np.zeros((3,4),int)
 for t,s in zip(y,p):c[names.index(t),names.index(s) if s in names else 3]+=1
 tp=c.diagonal()
 a=c.sum(1)
 return dict(n=len(y),accuracy=tp.sum()/max(1,c.sum()),macro_f1=(2*tp/np.maximum(1,a+c.sum(0)[:3])).mean(),normal=tp[0]/max(1,a[0]),nodal=tp[1]/max(1,a[1]),dead=tp[2]/max(1,a[2]),matrix=c.tolist())
def write(p,rows):
 with p.open('w') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def run(source):
 cli=source.isdigit()
 meta=collections.Counter()
 entries=[]
 if cli:
  pp=list((Path('runs')/source).glob('*/*/*/*/python_result_onnx_8_json/*.json'))
  meta['cli_files']=len(pp)
  assert len(pp)==6300
  assert len(set((tuple(p.parts[2:5]),p.name) for p in pp))==6300
 for d in sorted(D.glob('*/*/*/matvey_relabel_json')):
  well=d.parent.relative_to(D)
  files=sorted(d.glob('*.json')); assert len(files)==450
  if cli:
   folder=Path('runs')/source/well
   pred={p.name:p for p in folder.glob('*/python_result_onnx_8_json/*.json')}
   dest=Path('score_input')/('raw'+source)/well
   out=dest/('raw'+source)
   out.mkdir(parents=True,exist_ok=True)
   if not (dest/d.name).exists():(dest/d.name).symlink_to(d.resolve())
   for k,p in pred.items():
    if not (out/k).exists():(out/k).symlink_to(p.resolve())
  for f in files:
   gt=data(f); pr=data(pred[f.name] if cli else d.parent/source/f.name)
   meta['files']+=1;meta['ref']+=len(gt);meta['pred']+=len(pr)
   meta['same_n']+=int(len(gt)==len(pr))
   meta['same_order_tl']+=int(len(gt)==len(pr) and all((a['tlx'],a['tly'])==(b['tlx'],b['tly']) for a,b in zip(gt,pr)))
   iou=overlaps(gt,pr)
   pi={t:pairs(iou,t) for t in (.5,.75,.9)}
   meta['matched']+=len(pi[.5])
   for i,r in enumerate(gt):
    s=r['className']
    v=dict(well=str(well),filename=f.name,embryo=r['id'],confidence=r['confidence'],released=s,assigned=s if s!='UNKNOWN' else well.parts[0].upper())
    for t in pi:
     j=pi[t].get(i)
     v['p'+str(t)]=pr[j]['className'] if j is not None else ''
     if t==.5:v['iou']=round(iou[i,j],6) if j is not None else 0
    entries.append(v)
 assert len(entries)==43002
 meta['eligible']=sum(r['confidence'] for r in entries)
 rows=[]
 for threshold in (.5,.75,.9):
  col='p'+str(threshold)
  for protocol in ('released','assigned','released_including_low_confidence','assigned_including_low_confidence'):
   truth=protocol.split('_')[0]
   items=[r for r in entries if (r['confidence'] or 'including' in protocol) and r[truth] in names]
   g=[r for r in items if r[col]]
   rows.append(dict(source=source,iou=threshold,protocol=protocol,total=len(items),**summary([r[truth] for r in g],[r[col] for r in g])))
 write(results/(source+'_metrics.csv'),rows)
 write(results/(source+'_paired.csv'),entries)
 (results/(source+'_audit.json')).write_text(json.dumps(meta,indent=2))
 print(source,meta,rows[0],rows[1],flush=True)
for name in sys.argv[1:]:run(name)
