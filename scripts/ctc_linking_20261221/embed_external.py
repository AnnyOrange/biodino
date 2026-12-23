"""Use the locked, unchanged embedded feature calculator for 02-only transfer."""
import sys,time
from pathlib import Path
import numpy as np
import embed

root=Path(sys.argv[1])
model=sys.argv[2]
directory=root/'scores'/model
net=embed.load(Path(sys.argv[3]),Path(sys.argv[4]))
weight=Path(sys.argv[3])
weight_id=weight.name
if model!='official':
    marker=(weight.parent/'VERIFIED').read_text().split()
    assert marker[:2]==['VERIFIED',model[2:]]
    weight_id=marker[2]
for d in sys.argv[5:]:
    p=root/'inputs'/(d+'_02.npz')
    out=directory/p.name
    assert not out.exists(),out
    keys,cosine=embed.compute(net,p,4)
    tmp=out.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f,keys=keys,cosine=cosine,input_hash=embed.digest(p),
             config_hash=embed.digest(Path(sys.argv[4])),weight_id=weight_id,
             script=embed.digest(Path(embed.__file__)),driver=embed.digest(Path(__file__)))
    tmp.replace(out)
    print(time.ctime(),out,flush=True)
