"""Run from the G4I3 handoff directory, next to v2_20261118. Never stage image shards."""
import collections, fcntl, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch, yaml
root = Path.cwd()
v2 = root.parent / "v2_20261118"
sys.path[:0] = [str(root/"code"), str(v2/"code")]
from encode_cells import load_backbone, encode, g4i3_streams
from build_dataset import Fields, W0, W1
base = Path("/data/xuzijing/7b_ld094_lyx_20261204")
ckpt = base / "weights/26383/teacher_checkpoint.pth"
cfg = base / "e4880_lyx_20261223/train_config_26383_suxin_evalfp32.yaml"
student = yaml.safe_load(cfg.read_text())["student"]
assert student["arch"] == "vit_7b" and student["fp8_enabled"] is False
out = root/"features"
by = collections.defaultdict(list)
for line in (v2/"manifest_v2.jsonl").open():
    r = json.loads(line)
    by[r["plate"],r["split"]].append(r)
assert len(by)==829 and sum(map(len,by.values()))==12435
print(sys.executable, torch.__version__, ckpt, cfg, "batch=32", flush=True)
dev = torch.device("cuda")
bb = load_backbone(ckpt, cfg, dev)
assert bb.embed_dim == 4096 and len(bb.blocks)==40
torch.cuda.empty_cache()
print("loaded", next(bb.parameters()).dtype, flush=True)

def groups(rows):
    tasks = [(str(v2/r["archive"]), f, (r["gene"],r["tag"]), math.ceil(256/len(r["fields"][:8])))
             for r in rows for f in r["fields"][:8]]
    ds = Fields(tasks)
    buf = []
    # build_dataset.py selects before encode_cells.py sorts the IDs in each split/plate.
    for r in sorted(rows, key=lambda x: (x["gene"]+"_"+x["tag"]).replace(".","-")):
        k = 0
        block = []
        for i, task in enumerate(tasks):
            if task[2] != (r["gene"],r["tag"]): continue
            key,name,crops,cells,stats,err = ds[i]
            if err: raise RuntimeError((name,err))
            for crop,cell in zip(crops,cells):
                if k>=256: break
                pix = crop[:,W0:W1,W0:W1].clip(0,65535).astype(np.uint16)
                f = name.rsplit('_',1)[1][:-4]
                sid = f"{key[0]}_{key[1]}_f{f}_c{cell}".replace('.','-')
                block.append((sid, (*key,name,str(cell),str(k)),pix,float(stats[2])))
                k+=1
        assert k>0
        buf.extend(sorted(block,key=lambda item:item[0]))
        while len(buf)>=512:
            yield buf[:512]
            del buf[:512]
    if buf: yield buf

def process(plate,split,rows,target):
    keys,P,R,ids = [],[],[],[]
    start=time.time()
    for group in groups(rows):
        names,ks,imgs,meds = zip(*group)
        ids.extend(names)
        keys.extend(ks)
        raw=torch.from_numpy(np.stack(imgs).astype(np.float32)).to(dev)
        prot,ref=g4i3_streams(raw, torch.tensor(meds,device=dev))
        P.append(encode(bb,prot,32))
        R.append(encode(bb,ref,32))
        if len(keys)<=512:
            print("first block",plate,split,len(keys),P[-1].shape,R[-1].shape,"peak MiB",torch.cuda.max_memory_allocated()//1048576,flush=True)
        del raw,prot,ref
    assert ids == sorted(set(ids))
    p,r=np.concatenate(P),np.concatenate(R)
    assert p.shape==r.shape==(len(keys),8192) and np.isfinite(p).all() and np.isfinite(r).all()
    tmp=target.with_suffix(".tmp.npz")
    np.savez(tmp,keys=np.array(keys,dtype=str),protein=p,reference=r)
    os.replace(tmp,target)
    print("done",plate,split,len(keys),round(time.time()-start,1),flush=True)

for plate,split in sorted(by):
    if Path("STOP").exists(): sys.exit("operator stop")
    target=out/f"tryptag-g4i3-{split}-{plate}.npz"
    if target.exists(): continue
    with target.with_suffix(".lock").open("a") as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: continue
        if not target.exists(): process(plate,split,by[plate,split],target)
print("complete",flush=True)
