"""Single-launch, no retry, process locks shared with the original frozen-feature experiment."""
import fcntl,sys,subprocess,time,os,json,shutil
from design import work,sets,models,sha,Path
base=Path('/data/xzj/fig3_trackastra_20261221')
campaign=base.parent/'7b_ld094_hxw_20261204/campaign_fp32/status.json'

def publish(path,item):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(item,indent=2))
    tmp.replace(path)

def available():
    s=json.loads(campaign.read_text())
    if s['waiting'] or s['ram_available_fraction']<.25 or os.getloadavg()[0]>.8*os.cpu_count():
        return []
    if time.time()-s['time']>240 and s['complete']!=s['total']:
        return []
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    busy={v['gpu'] for v in s['running'].values()}
    return [i for i,m,u in (list(map(int,line.split(','))) for line in rows.splitlines())
            if i in (0,4,5,6) and i not in busy and m>31500 and u<10]

def main():
    lock=open('dispatch.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not Path('jobs.json').exists()
    for d in sets:
        for s in range(8):
            old=(base if d in sets[:2] else base/'extended')/'pilot'/d/'none'/str(s)
            dst=Path('pilot',d,'none',str(s))
            dst.mkdir(parents=True,exist_ok=True)
            for fn in ['result.json','edges.npy']:shutil.copyfile(old/fn,dst/fn)
            assert json.loads((dst/'result.json').read_text())['pilot_sha']==sha(base/'code/pilot.py')
    todo=[(d,a,str(s)) for s in range(8) for d in sets for a in models]
    frozen={str(p):sha(p) for p in [base/'code/pilot.py',base/'code/scoring.py',base/'code/check_graph.py',
              *[Path('code')/n for n in ('trajectory.py','design.py','PROTOCOL.md','embed_cells.py','encoder.py')]]}
    publish(Path('jobs.json'),dict(created=time.time(),todo=todo,locked=frozen))
    running,failed,done={},[],0
    while True:
        for gpu,(p,job,lease,log) in list(running.items()):
            if p.poll() is None:continue
            print(time.ctime(),job,p.returncode,flush=True)
            log.close()
            lease.close()
            del running[gpu]
            if p.returncode or not Path('pilot',*job,'result.json').exists():
                failed.append((job,p.returncode))
            else:done+=1
        stopped=any(p.exists() for p in [work/'STOP',work/'HOLD',base/'STOP']) or bool(failed)
        if not stopped and todo:
            ready={(d,a) for d,a in set(j[:2] for j in todo)
                   if all((work/'features'/a/(d+'_'+seq+'.npz')).is_file() for seq in ('02','01'))}
            for g in available() if ready and len(running)<4 else ():
                if g in running:continue
                job=next((j for j in todo if j[:2] in ready),None)
                if job is None:break
                lease=(base/f'gpu_{g}.lock').open('a')
                try: fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    lease.close()
                    continue
                assert all(sha(k)==v for k,v in frozen.items())
                todo.remove(job)
                log=open('logs/ta_'+'_'.join(job)+'.log','x')
                p=subprocess.Popen([sys.executable,'-u','code/trajectory.py',*job],
                     env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),stdout=log,stderr=subprocess.STDOUT,
                     pass_fds=(lease.fileno(),))
                running[g]=(p,job,lease,log)
                print(time.ctime(),'start',g,job,p.pid,flush=True)
        publish(Path('progress.json'),dict(time=time.time(),complete=done,pending=len(todo),
                active={g:(j,p.pid) for g,(p,j,_,_) in running.items()},failed=failed,paused=stopped))
        if not running and (stopped or not todo):return int(bool(failed))
        time.sleep(8 if running else 90)
if __name__=='__main__':
    sys.exit(main())
