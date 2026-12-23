"""Append all six real 2D datasets at the pre-committed pilot budget. No job retries."""
import os,sys,json,time,subprocess,fcntl
from pathlib import Path
from dispatch_pilot import write,stamp,sha,available
from finish import origin,verify

datasets=['PhC-C2DH-U373','Fluo-C2DL-MSC','Fluo-N2DH-GOWT1','PhC-C2DL-PSC','BF-C2DL-MuSC','BF-C2DL-HSC']
arms=['none','official','ck26383']
root=Path('extended')
plan=root/'plan.json'
state=root/'status.json'
def status(stage,**kwargs):
    write(state,dict(updated=stamp(),stage=stage,total=144,**kwargs))

def free():
    data=json.loads((origin/'campaign_fp32/status.json').read_text())
    if data['waiting'] or os.getloadavg()[0]>.8*os.cpu_count() or data['ram_available_fraction']<.25:
        return []
    if time.time()-data['time']>240 and data['complete']!=data['total']:
        return []
    return [g for g in available() if g not in {v['gpu'] for v in data['running'].values()}]

def stop():
    return any(Path(p).exists() for p in ['HOLD','STOP','STOP_EXTENDED'])

def main():
    root.mkdir()
    (root/'logs').mkdir()
    for p in ['objects','features','code','counterfactual','counterfactual.commit.json','STOP']:
        (root/p).symlink_to(Path('..')/p)
    todo=[(d,a,str(s)) for s in range(8) for d in datasets for a in arms]
    verify()
    for d in datasets:
        assert all(Path('objects',f'{d}_{seq}.pkl').exists() for seq in ('01','02'))
    write(plan,dict(created=stamp(),jobs=todo,pilot_plan_sha=sha('pilot_plan.json'),metric='LNK',updates=1024))
    while True:
        q=json.loads(Path('pilot_status.json').read_text())
        if stop() or q['hold'] or q['failed']:
            raise RuntimeError('stopped')
        if q['done']==64:
            break
        status('waiting for HeLa',done=0,pilot_done=q['done'])
        time.sleep(30)
    subprocess.run([sys.executable,'code/check_graph.py'],check=True)
    assert len(list(Path('pilot').glob('*/*/*/audit.ok')))>=64
    extracts=[('extract','ck26383','all')]
    ready=[]
    active,failed,done={},[],[]
    while True:
        for g,(job,p,f,lease) in list(active.items()):
            if p.poll() is None:
                continue
            f.close()
            if lease is not None:
                lease.close()
            del active[g]
            print(stamp(),'exit',job,p.returncode,flush=True)
            d,a,s=job
            if p.returncode:
                failed.append((job,p.returncode))
            elif d!='extract':
                path=root/'pilot'/d/a/s/'result.json'
                assert path.exists()
                records=[json.loads(x.read_text()) for x in (root/'pilot'/d).glob('*/'+s+'/result.json')]
                if len({x['paired_draws'] for x in records})!=1:
                    failed.append((job,'pairing mismatch'))
                else:
                    done.append(job)
        hold=stop() or bool(failed)
        if not hold and (todo or extracts):
            final_state=json.loads(Path('final_status.json').read_text())['stage']
            if final_state=='halted':
                raise RuntimeError('final checkpoint workflow was stopped')
            can_extract=bool(extracts) and final_state=='complete'
            ready=[d for d in datasets if all(
                   Path('features/official',f'{d}_{split}.npz.verified').exists() for split in ['02','01'])]
            def eligible(j):
                d,a,s=j
                return d in ready and (a!='ck26383' or all(Path('features',a,f'{d}_{k}.npz').is_file() for k in ('01','02')))
            if todo and not active and not can_extract and not any(map(eligible,todo)):
                status('waiting for ck26383' if all(j[1]=='ck26383' for j in todo) else 'waiting for data',
                       done=len(done),waiting=len(todo),active={},ready=ready)
                time.sleep(60)
                continue
            for gpu in free():
                if gpu in active:
                    continue
                verify()
                lease=None
                workdir='.'
                if can_extract:
                    can_extract=False
                    job=extracts.pop(0)
                    cmd=['bash','code/hxw_extract.sh',str(gpu),job[1][2:],*datasets]
                else:
                    job=next((j for j in todo if eligible(j)),None)
                    if job is None:
                        break
                    lease=open(f'gpu_{gpu}.lock','a')
                    try:
                        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        lease.close()
                        continue
                    todo.remove(job)
                    cmd=[sys.executable,'-u','code/pilot.py',*job,'pilot']
                    workdir=root
                f=(root/'logs'/('_'.join(job)+'.log')).open('x')
                p=subprocess.Popen(cmd,cwd=workdir,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),
                        pass_fds=(lease.fileno(),) if lease else (),stdout=f,stderr=subprocess.STDOUT)
                print(stamp(),'started',job,gpu,p.pid,flush=True)
                active[gpu]=(job,p,f,lease)
        status('held' if hold else 'running',done=len(done),active={g:(j,p.pid) for g,(j,p,_,_) in active.items()},
               waiting=len(todo),failed=failed,ready=ready if not hold else [])
        if not active and (hold or not todo):
            if hold:
                return 1
            break
        time.sleep(10)
    status('auditing',done=len(done))
    subprocess.run([sys.executable,'code/check_graph.py'],cwd=root,check=True)
    status('complete',done=len(done))
    return 0

if __name__=='__main__':
    lock=open('extended.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not root.exists()
    try:
        sys.exit(main())
    except Exception as e:
        status('halted',reason=repr(e))
        raise
