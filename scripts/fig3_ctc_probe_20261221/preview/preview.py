"""On hxw, run an interim Top-1 measurement outside the final queue. No change to scoring or model inputs."""
import os, sys, shutil, time, json, subprocess, hashlib
from pathlib import Path

import numpy as np

base=Path('/data/xzj/fig3_ctc_probe_20261221')
weights=base.parent/'7b_ld094_hxw_20261204'
step=sys.argv[1]
assert step in ('24575','25599')
model='ck'+step
root=base/'preview'/model
code=root/'code'
os.environ['WORK']=str(root)
sys.path.insert(0,str(code))
ranks=4

def pixel_sha(x):
    return hashlib.sha256(memoryview(x)).hexdigest()

def bounds(n):
    # Keep the same batches of 16, including the single partial batch, on all devices.
    batches=(n+15)//16
    return [min(n,16*(i*batches//ranks)) for i in range(ranks+1)]

def launch():
    root.mkdir(parents=True,exist_ok=False)
    os.chdir(root)
    for name in ['inputs','truth']:
        Path(name).symlink_to(base/name)
    for name in ['logs','features','scores','code']:
        Path(name).mkdir()
    shutil.copy2(__file__,root/'preview.py')
    for name in ['design.py','embed_cells.py','encoder.py','match.py','retrieval.py','run.sh','PROTOCOL.md',
                 'trajectory.py','track.sh','dispatch.py']:
        shutil.copyfile(base/'code'/name,code/name)
    # Only the isolated preview design admits this interim checkpoint.
    with (code/'design.py').open('a') as f:
        print(f"\nmodels = ['{model}']",file=f)
    script=code/'embed_cells.py'
    source=script.read_text()
    assert source.count("'ck26383'")==1 and source.count("for seq in ('01','02'):")==1
    source=source.replace("'ck26383'",repr(model))
    if step=='24575':
        source=source.replace("for seq in ('01','02'):","for seq in ('01',):")
    script.write_text(source)
    from design import sets,sha
    src=weights/'weights'/step
    t0=time.monotonic()
    while not (src/'VERIFIED').exists():
        if time.monotonic()-t0>4*3600 or Path('STOP').exists():
            raise RuntimeError('missing verified weight')
        time.sleep(10)
    receipt=json.loads((src/'teacher_checkpoint.export.json').read_text())
    assert (src/'VERIFIED').read_text().strip()==f"VERIFIED {step} {receipt['sha256']}"
    assert receipt['source_iteration']=='training_'+step and '/e4880/eval/' in receipt['source']
    assert receipt['tensor_roundtrip_exact'] and not receipt['optimizer_included']
    config=sha(weights/f'train_config_{step}_suxin_evalfp32.yaml')
    assert config=='530a08f5fc84a3e2ec12536eb5d72cef164d2eefe6ec423c48093d67fa26b6ee'
    refs={p.name:sha(p) for p in code.iterdir() if p.is_file()}
    manifest=dict(model=model,receipt=receipt,config=config,code=refs,preview_sha=sha(__file__),
                  partition_count=ranks,bs=16,formal=False,files={})
    shards=[root/f'part{i}' for i in range(ranks)]
    for part in shards:
        part.mkdir()
        (part/'inputs').mkdir()
        (part/'logs').mkdir()
        (part/'code').symlink_to(code)
    for seq in (['01'] if step=='24575' else ['01','02']):
        for d in sets:
            name=d+'_'+seq+'.npz'
            with np.load(base/'inputs'/name) as t:
                x=t['pixels']
                orig=str(t['digest'])
            assert pixel_sha(x)==orig
            limits=bounds(len(x))
            digests=[]
            for p,l,r in zip(shards,limits[:-1],limits[1:],strict=True):
                assert r>l and l%16==0
                u=x[l:r]
                digests.append(pixel_sha(u))
                np.savez(p/'inputs'/name,pixels=u,digest=digests[-1])
            manifest['files'][name]=dict(limits=limits,digests=digests,digest=orig)
    Path('manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    workers=[]
    for p in shards:
        workers.append(subprocess.Popen(['bash','code/run.sh','hxw',model],cwd=p,
                             stdout=(p/'driver.log').open('x'),stderr=subprocess.STDOUT))
    from match import score
    target=root/'features'/model
    target.mkdir()
    for name,meta in manifest['files'].items():
        parts=[p/'features'/model/name for p in shards]
        while not all(p.exists() for p in parts):
            if any(w.poll() not in (None,0) for w in workers) or all(w.poll()==0 for w in workers) or Path('STOP').exists():
                raise RuntimeError('incomplete shards, inspect part*/logs')
            time.sleep(2)
        rows=[]
        for i,p in enumerate(parts):
            with np.load(p) as f:
                assert str(f['tag'])==model and str(f['digest'])==meta['digests'][i]
                for key,src in [('protocol','PROTOCOL.md'),('loader','encoder.py'),('extract_sha','embed_cells.py')]:
                    assert str(f[key])==refs[src]
                rows.append(f['x'])
                assert rows[-1].shape==(meta['limits'][i+1]-meta['limits'][i],4096)
        x=np.concatenate(rows)
        assert len(x)==meta['limits'][-1] and x.dtype==np.float16 and np.isfinite(x).all()
        dest=target/name
        with dest.with_suffix('.tmp').open('xb') as fp:
            np.savez(fp,x=x,tag=model,digest=meta['digest'],extract_sha=refs['embed_cells.py'],
                     protocol=refs['PROTOCOL.md'],loader=refs['encoder.py'])
        dest.with_suffix('.tmp').replace(dest)
        if name.endswith('_01.npz'):
            score(name[:-7],model)
    assert all(w.wait()==0 for w in workers)
    Path('DONE').touch()

if __name__=='__main__':
    launch()
