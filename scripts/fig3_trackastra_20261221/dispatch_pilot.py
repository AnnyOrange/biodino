"""Single local scheduler. A failed job is recorded once and never relaunched."""
import fcntl, json, os, time, subprocess, sys, hashlib, datetime
from pathlib import Path

def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def write(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2))
    temp.replace(path)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def available():
    data = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    for line in data.splitlines():
        gpu,free,util=map(int,line.split(','))
        if gpu in (0,4,5,6) and free>30300 and util<10:
            yield gpu

def main():
    lock=open('pilot.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    todo=[(d,a,str(seed)) for seed in range(8) for d in ['DIC-C2DH-HeLa','Fluo-N2DL-HeLa'] for a in ['none','official','ck21503','ck24575']]
    for d,a,s in todo:
        if a!='none':
            for split in ['02','01']:
                assert Path('features',a,f'{d}_{split}.npz').is_file()
    cfg = dict(jobs=todo,created=stamp(),train='02',evaluate='01',metric='LNK',updates=1024,batch=8,
               note='fixed-budget pilot, Trackastra 0.4.1, GT TRA markers, MMA, adjacent greedy',
               sources={p:sha(p) for p in ['code/pilot.py','code/scoring.py','code/prepare.py','counterfactual/scripts/train.py']})
    plan=Path('pilot_plan.json')
    with plan.open('x') as f:
        json.dump(cfg,f,indent=2)
    run,done,failed={},[],[]
    while True:
        for gpu,(job,proc,log,lease) in list(run.items()):
            rc=proc.poll()
            if rc is None:
                continue
            log.close()
            lease.close()
            del run[gpu]
            d,a,s=job
            result=Path('pilot',d,a,s,'result.json')
            print(stamp(),'exit',gpu,job,rc)
            if rc or not result.is_file():
                failed.append((job,rc))
            else:
                record=json.loads(result.read_text())
                paired=[json.loads(x.read_text()) for x in Path('pilot',d).glob('*/'+s+'/result.json')]
                if len({x['paired_draws'] for x in paired})!=1:
                    failed.append((job,'pairing mismatch'))
                else:
                    done.append(job)
        stop=Path('STOP').exists() or Path('HOLD').exists() or bool(failed)
        if todo and not stop and len(run)<4 and os.getloadavg()[0]<os.cpu_count()*.9:
            for gpu in available():
                if gpu in run or not todo:
                    continue
                lease=open(f'gpu_{gpu}.lock','a')
                try:
                    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    lease.close()
                    continue
                assert all(sha(p)==h for p,h in cfg['sources'].items())
                job=todo.pop(0)
                log=open('logs/'+'_'.join(job)+'.log','x')
                proc=subprocess.Popen([sys.executable,'-u','code/pilot.py',*job,'pilot'],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT,
                    pass_fds=(lease.fileno(),))
                run[gpu]=(job,proc,log,lease)
                print(stamp(),'start',gpu,job,proc.pid)
        write(Path('pilot_status.json'),dict(updated=stamp(),total=64,done=len(done),waiting=len(todo),
              active={g:(j,p.pid) for g,(j,p,_,_) in run.items()},failed=failed,hold=stop))
        if not run and (not todo or stop):
            return int(bool(failed))
        time.sleep(5)

if __name__=='__main__':
    sys.exit(main())
