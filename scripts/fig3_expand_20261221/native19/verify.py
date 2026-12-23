from score import *
import hashlib
refs=[]
for name in ['NephNet','src_tree','QCANet','DL-SR','PAC-MAP']:
 t=json.loads((v/(name+'.json')).read_text()); paths={r['sha']:r['path'] for r in t['tree']}
 for p in sorted(v.iterdir()):
  if p.suffix not in ['.py','.m']:continue
  b=p.read_bytes()
  h=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
  if h in paths:
   url=t['url'].replace('api.github.com/repos/','github.com/').replace('/git/trees/','/blob/')+'/'+paths[h]
   refs.append([p.name,url,h,sha(p)])
assert len(refs)>=16
pd.DataFrame(refs,columns=['file','url','git_blob','SHA256']).to_csv(o/'references.csv',index=False)
for p in (v/'code').iterdir():
 if p.is_file():assert sha(p)==sha(Path(__file__).with_name(p.name))
assert all(check(m,k.stem) for m in models for k in sorted((v/'data').glob('*.npz')))
def naive(g,p):
 def direction(a,b,rev):
  scores=[]
  for lab in np.unique(a)[1:]:
   m=a==lab
   box=tuple(slice(i.min(),i.max()+1) for i in np.nonzero(m))
   best=cover=0.
   for candidate in np.unique(b[box])[1:]:
    pred=b==candidate
    intersection=np.count_nonzero(m&pred)
    q=intersection/np.count_nonzero(m|pred)
    if best<=q:
     best=q
     cover=max(cover,intersection/np.count_nonzero(pred if rev else m))
   scores.append(best if cover>.5 else 0.)
  return np.mean(scores)
 return np.count_nonzero((g>0)&(p>0))/np.count_nonzero((g>0)|(p>0)),direction(g,p,False),direction(p,g,True)
with np.load(v/'data/bb.npz') as d, np.load(v/'results/ck24575/bb_masks.npz') as r:
 y=d['y'][d['te']];z=r['pred'];dims=r['dims']
 for i in [0,6,22,42]:
  h,w=dims[i]
  args=(y[i,:,:h,:w],z[i,:,:h,:w])
  assert np.allclose(seg(*args),naive(*args),rtol=1e-12,atol=1e-12)
print('PASS',len(refs),'sources, 96 result checks, four independent volume checks')
