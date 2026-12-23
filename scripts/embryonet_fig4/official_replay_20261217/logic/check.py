"""Re-evaluate the author's public class-transition code on the released tracks."""
import csv,subprocess,re,sys,json,collections,hashlib
import numpy as np
from pathlib import Path
B=Path(sys.argv[1]).resolve()
A=Path(sys.argv[2]).resolve()
config=B/'DefaultConfigGPU.json'
assert hashlib.sha256(config.read_bytes()).hexdigest()=='531fe360d3a5b2b15fd3ec3d8e78b4cce1110e597717af35f06677929a82110e'
cls=['NORMAL','NODAL','BOOM','UNKNOWN']
target=np.array([[1,0,0],[.03,.97,0],[0,0,1]])
def write(file,rows):
 with (A/file).open('w') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def calc(rows,truth,pred):
 c=np.zeros((3,3),int)
 for r in rows:
  if r[truth] in cls[:3] and r[pred] in cls[:3]:
   c[cls.index(r[truth]),cls.index(r[pred])]+=1
 pct=c/c.sum(1)[:,None]
 return dict(n=c.sum(),acc=c.trace()/c.sum(),macro_f1=np.mean(2*c.diagonal()/(c.sum(1)+c.sum(0))),match=np.array_equal(np.around(pct,2),target),normal=pct[0,0],nodal=pct[1,1],dead=pct[2,2],counts=json.dumps(c.tolist()),matrix=json.dumps(np.around(pct,2).tolist()))
def replay(rows):
 inp=''.join('%d %d %d %d\n'%(*r['idx'],cls.index(r['p0.5'])) for r in rows)
 p=subprocess.run([str(B/'replay'),str(config)],input=inp,capture_output=True,text=True,check=True)
 output={}
 for line in p.stdout.splitlines():
  w,f,t,c=map(int,line.split());assert (w,f,t) not in output;output[w,f,t]=cls[c]
 assert len(output)==len(rows)
 for r in rows:r['cpp']=output[r['idx']]
def tracks(rows):
 d=collections.defaultdict(list)
 for r in rows:d[(r['well'],r['embryo'])].append(r)
 assert all(len(set(r['cpp'] for r in v))==1 for v in d.values())
 return d
summary=[]; boundaries=[]
for t in ('450','9000'):
 rr=list(csv.DictReader((B/'results'/(t+'_paired.csv')).open()))
 wells=sorted(set(r['well'] for r in rr))
 for r in rr:r['idx']=(wells.index(r['well']),int(re.search(r'--LO(\d+)',r['filename'])[1]),int(r['embryo']))
 rr.sort(key=lambda r:r['idx'])
 for incl in (True,False):
  rows=[r for r in rr if incl or r['confidence']=='True']
  replay(rows)
  groups=tracks(rows)
  for truth in ('released','assigned'):
   for stage,pred in [('raw','p0.5'),('cpp','cpp')]:
    res=calc(rows,truth,pred)
    summary.append(dict(t=t,include_low_conf=incl,truth=truth,stage=stage,**res))
    if incl and t=='450':print(summary[-1])
   if t=='450':
    mixed=[]
    for (well,emb),v in groups.items():
     hist=collections.Counter(r[truth] for r in v if r[truth]!='UNKNOWN')
     if len(hist)>1:mixed.append(dict(well=well,id=emb,counts=dict(hist),minimum_errors=sum(hist.values())-max(hist.values())))
    hist=collections.Counter(r[truth] for r in rows if r[truth]!='UNKNOWN')
    allowed={k:max(j for j in range(n+1) if np.around(j/n,2)==target[cls.index(k),2 if k=='NODAL' else 1]) for k,n in hist.items()}
    boundaries.append(dict(include_low_conf=incl,truth=truth,tracks=len(groups),hist=dict(hist),mixed=mixed,minimum_errors=sum(x['minimum_errors'] for x in mixed),allowed=allowed))
  if incl:
   write(t+'_tracks.csv',[dict(well=r['well'],filename=r['filename'],embryo=r['embryo'],raw=r['p0.5'],cpp=r['cpp'],released=r['released'],assigned=r['assigned'],confidence=r['confidence']) for r in rows])
write('all_protocols.csv',summary)
(A/'bounds.json').write_text(json.dumps(boundaries,indent=2))
print(len(summary),sum(s['match'] for s in summary))
