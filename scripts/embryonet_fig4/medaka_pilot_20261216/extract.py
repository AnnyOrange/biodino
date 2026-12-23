"""Run in the campaign/v2_paper directory with that directory on PYTHONPATH."""
import json, sys, time
from pathlib import Path
import numpy as np
W=Path(__file__).resolve().parent
mode=sys.argv[1]
if mode=='select':
    rows=json.load(open('medaka_manifest.json'))['rows']
    # One exact frame per 50-frame bin. No label-dependent frame replacement.
    keep=[r for r in rows if r['frame']%50==25 and (r['split']=='test' or '_Normal/' in r['group'])]
    print(len(keep),sum(not Path(r['crop_path']).exists() for r in keep))
    (W/'sample.json').write_text(json.dumps(keep))
    sys.exit()
rows=json.loads((W/'sample.json').read_text())
ids=np.array([r['sample_id'] for r in rows])
if mode=='L':
    import torch
    from train_v2 import Model, Frames
    torch.set_num_threads(8)
    model=Model('frozen_attn_reg',3,17).encoder.eval()
    data=Frames(rows,False,17,full256=True)
    @torch.inference_mode()
    def encode(i):
        x=torch.stack([data[j][0] for j in range(i,min(i+32,len(rows)))])
        with torch.autocast('cpu',dtype=torch.bfloat16):
            p,c=model.get_intermediate_layers(x,n=1,reshape=False,return_class_token=True)[0]
        return torch.cat([c.float(),p.float().mean(1)],1).numpy()
    step=32
else:
    from embryofeat import make
    encode=make(rows,W)
    step=8
start=time.time()
blocks=[]
for i in range(0,len(rows),step):
    z=encode(i)
    assert len(z)==min(step,len(rows)-i) and np.isfinite(z).all()
    blocks.append(z)
    if i%256==0: print(mode,i,len(rows),z.shape,round(time.time()-start,2))
np.savez(W/(mode+'.npz'),ids=ids,x=np.vstack(blocks))
print('done',mode,len(rows),time.time()-start)
