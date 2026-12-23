"""One-shot intake for the self-trained final export, independent of the archived CTC model."""
import hashlib,json,os,subprocess,sys,time,fcntl
from pathlib import Path
from dispatch_pilot import write,stamp,available,sha
origin=Path('/data/xzj/7b_ld094_hxw_20261204')
marker=origin/'weights/26383/VERIFIED'
config=origin/'train_config_26383_suxin_evalfp32.yaml'
state=Path('final_status.json')
sets=['DIC-C2DH-HeLa','Fluo-N2DL-HeLa']
def status(stage,**kw):
    write(state,dict(updated=stamp(),stage=stage,total=16,**kw))
    print(stamp(),stage,kw,flush=True)

def guard():
    if any(Path(p).exists() for p in ('HOLD','STOP','STOP_FINAL')):
        raise InterruptedError('user stop')

def verify():
    plan=json.loads(Path('pilot_plan.json').read_text())
    assert all(sha(p)==digest for p,digest in plan['sources'].items())
    record=json.loads(Path('pilot/DIC-C2DH-HeLa/ck24575/0/result.json').read_text())
    assert sha('code/extract.py')==record['metadata']['extract_code']

def idle():
    guard()
    p=origin/'campaign_fp32/status.json'
    s=json.loads(p.read_text())
    if s['waiting'] or os.getloadavg()[0]>.8*os.cpu_count():
        return []
    if time.time()-s['time']>240 and s['complete']!=s['total']:
        return []
    busy={v['gpu'] for v in s['running'].values()}
    return [g for g in available() if g in (4,5,6) and g not in busy]

def pick():
    while True:
        free=idle()
        if free:
            time.sleep(10)
            for gpu in idle():
                if gpu in free:
                    return gpu
        time.sleep(50)

def run():
    while True:
        guard()
        q=json.loads(Path('pilot_status.json').read_text())
        if q['failed'] or q['hold']:
            raise RuntimeError('pilot interrupted')
        if q['done']==64 and config.exists() and marker.exists():
            break
        status('waiting for ck26383' if q['done']==64 else 'waiting for pilot',pilot_done=q['done'])
        time.sleep(120)
    verify()
    status('verifying export')
    a,b,digest=marker.read_text().split()
    assert (a,b)==('VERIFIED','26383')
    with (marker.parent/'teacher_checkpoint.pth').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==digest
    status('waiting for free GPU')
    gpu=pick()
    status('extracting',gpu=gpu)
    with open('logs/ck26383.log','x') as fp:
        subprocess.run(['bash','code/hxw_extract.sh',str(gpu),'26383',*sets],check=True,
                       stdout=fp,stderr=subprocess.STDOUT)
    for n,(seed,d) in enumerate((i,d) for i in range(8) for d in sets):
        gpu=pick()
        verify()
        status('training',done=n,gpu=gpu,dataset=d,seed=seed)
        with open(f'gpu_{gpu}.lock','a') as lease,open(f'logs/{d}_ck26383_{seed}.log','x') as fp:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            guard()
            subprocess.run([sys.executable,'-u','code/pilot.py',d,'ck26383',str(seed),'pilot'],
                           check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),
                           stdout=fp,stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),))
        out=Path('pilot')/d
        def result(a):
            return json.loads((out/a/str(seed)/'result.json').read_text())
        assert result('ck26383')['paired_draws']==result('none')['paired_draws']
    status('auditing',done=16)
    subprocess.run([sys.executable,'code/check_graph.py'],check=True)
    status('complete',done=16)

if __name__=='__main__':
    lock=open('final.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if state.exists():
        sys.exit('existing final state, no restart')
    try:
        run()
    except BaseException as e:
        status('halted',reason=repr(e))
        raise
