"""Run with v2_paper cwd. Extract exactly the normal reference frames for the dense pilot."""
import json, os, sys, csv, time
from pathlib import Path
import numpy as np
W=Path(__file__).resolve().parent
D=W/'dense_448'
D.mkdir(exist_ok=True)
mode=sys.argv[1]
anchors=[3]+list(range(25,451,25))
if mode=='select':
    source=json.load(open('medaka_manifest.json'))['rows']
    rows=[r for r in source if r['label']==0 and (r['split']=='test' or r['frame'] in anchors)]
    assert len({r['sample_id'] for r in rows})==len(rows)
    assert all(Path(r['crop_path']).is_file() for r in rows)
    (D/'sample.json').write_text(json.dumps(rows))
    with open(D/'subset.csv','w') as f:
        wr=csv.DictWriter(f,['sample_id','group','embryo','frame','label','split'],extrasaction='ignore')
        wr.writeheader(); wr.writerows(rows)
    print(len(rows),'total',flush=True)
    sys.exit()
allrows=json.loads((D/'sample.json').read_text())
old=np.load(W/(mode+'.npz'))
lookup={v:j for j,v in enumerate(old['ids'].tolist())}
ids=np.array([r['sample_id'] for r in allrows])
todo=np.array([j for j,v in enumerate(ids) if v not in lookup])
if sys.argv[2]=='join':
    z=np.empty((len(ids),2048),'f')
    known=[i for i,v in enumerate(ids) if v in lookup]
    z[known]=old['x'][[lookup[ids[i]] for i in known]]
    done=known[:]
    for f in sorted(D.glob(mode+'_part_*.npz')):
        t=np.load(f)
        ix=t['indices']
        assert np.array_equal(t['ids'],ids[ix])
        z[ix]=t['x']; done.extend(ix)
    assert sorted(done)==list(range(len(ids))) and np.isfinite(z).all()
    np.savez(D/(mode+'.npz'),ids=ids,x=z)
    print(mode,len(known),len(todo),z.shape)
    sys.exit()
part,nparts=map(int,sys.argv[2:4])
ix=todo[part::nparts]
rows=[allrows[j] for j in ix]
dest=D/f'{mode}_part_{part}.npz'
assert not dest.exists()
if mode=='L':
    import torch
    from train_v2 import Model, Frames
    torch.set_num_threads(6)
    model=Model('frozen_attn_reg',3,17).encoder.eval()
    data=Frames(rows,False,17,full256=True)
    torch.set_grad_enabled(False)
    def encode(i):
        x=torch.stack([data[j][0] for j in range(i,min(i+32,len(rows)))])
        p,c=model.get_intermediate_layers(x,n=1,reshape=False,return_class_token=True)[0]
        return torch.cat([c.float(),p.float().mean(1)],1).numpy()
    ctx=torch.autocast('cpu',dtype=torch.bfloat16)
    step=32
else:
    import contextlib
    from embryofeat import make
    encode=make(rows,W)
    ctx=contextlib.nullcontext()
    step=8
start=time.time()
blocks=[]
with ctx:
    for i in range(0,len(rows),step):
        z=encode(i)
        assert len(z)==min(step,len(rows)-i) and np.isfinite(z).all()
        blocks.append(z)
        if i%256==0: print(mode,part,i,len(rows),z.shape,round(time.time()-start,2))
np.savez(dest,ids=ids[ix],indices=ix,x=np.vstack(blocks))
print('done',mode,part,len(rows),time.time()-start)
