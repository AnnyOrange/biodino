"""Schedule original handoff jobs. No retry after a failure or a manual stop."""
import fcntl, hashlib, json, os, subprocess, sys, time
from pathlib import Path
def idle():
    a=list(map(int,Path('/proc/stat').open().readline().split()[1:9]))
    return sum(a), a[3]+a[4]
def available():
    before=idle()
    time.sleep(0.4)
    after=idle()
    mem=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
    return (after[1]-before[1])>0.12*(after[0]-before[0]) and mem>220*2**20

work = Path.cwd()
lock = open('dispatch.lock','a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
code = work/'handoff/embryonet/code'
budget = work/'paper_budget_611'
mode = 'biodino7b_frozen_attn_reg'
main = work/'results/medaka'/mode
read = lambda p: json.loads(Path(p).read_text())
index = read(budget/'budget_index.json')
def normalized(items):
    return [{k:v for k,v in x.items() if k!='manifest'} for x in items]
assert len(index)==30 and normalized(index)==normalized(read('partner_index.json'))
assert hashlib.sha256((code/'train_v2.py').read_bytes()).hexdigest()=='219a3c6c3332834467fa46265dbaa50fe35c0d25244695c0b61ba43c1daf0151'
assert 'PASS' in Path('backbone.log').read_text() and '30/30' in Path('verify.log').read_text()
assert Path(os.environ['BIODINO7B_CKPT']).stat().st_size==27103488621
assert sys.prefix=='/data_2/suxin/envs/dinov3'
jobs={}
def add(out,manifest,seed,source=None):
    args=[sys.executable,'-s','-u',str(code/'train_v2.py'),str(manifest),str(out),mode,str(seed)]
    if source is None or out.parent==main:
        args+=['--patience','8']
    if source:
        args+=['--final','--epochs','100','--schedule-epochs','100','--selection',str(source/'result.json')]
    jobs[out]=(source,args)
add(main/'validation',work/'medaka_manifest.json',17)
for seed in (17,23,42):
    add(main/f'seed_{seed}',work/'medaka_manifest.json',seed,main/'validation')
for x in sorted(index,key=lambda x:(x['draw'],x['fraction_of_611'])):
    base=budget/'runs'/x['tag']/mode
    add(base/'select',x['manifest'],x['train_seed'])
    add(base/'final',x['manifest'],x['train_seed'],base/'select')
assert len(jobs)==64
def publish(name,data):
    tmp=Path(name+'.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(name)
publish('commands.json',{str(k.relative_to(work)):a for k,(s,a) in jobs.items()})
active,done,failed={},set(),{}
def status(state):
    publish('status.json',dict(time=time.time(),state=state,total=len(jobs),done=sorted(str(k.relative_to(work)) for k in done),
        active={str(k.relative_to(work)):dict(pid=p.pid,gpu=g) for k,(g,p) in active.items()},failed=failed))
while len(done)<len(jobs):
    for k,(g,p) in list(active.items()):
        if p.poll() is None: continue
        del active[k]
        print(time.ctime(),'EXIT',k,p.returncode)
        if p.returncode or not (k/'result.json').exists() or (jobs[k][0] and not (k/'predictions.npz').exists()):
            failed[str(k)]=p.returncode
        else:
            done.add(k)
    stop = any((d/'STOP').exists() for d in (work,budget))
    status('failed' if failed else 'paused' if stop else 'running')
    if failed and not active: sys.exit(1)
    pending=[k for k,(s,a) in jobs.items() if k not in done and k not in active and (not s or s in done)]
    if not failed and not stop and pending and len(active)<16 and available():
        free=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
        load=[sum(g==i for g,p in active.values()) for i in range(8)]
        choices=[(load[i],-int(m),i) for i,m in enumerate(free.splitlines()) if i<8 and load[i]<2 and int(m)>=34000]
        if choices:
            g=min(choices)[2]
            k=pending[0]
            k.mkdir(parents=True,exist_ok=True)
            with (k/'run.log').open('x') as log:
                p=subprocess.Popen(jobs[k][1],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),cwd=code,stdout=log,stderr=log)
            active[k]=(g,p)
            print(time.ctime(),'START',k,g,p.pid)
            status('running')
            time.sleep(3)
            continue
    time.sleep(12)
status('scoring')
rc=subprocess.call([sys.executable,'-s','-u',str(code/'paper_budget_611.py'),'score','--official',str(work.parent/'v2_paper/results/medaka/official')])
status('score_failed' if rc else 'complete')
sys.exit(rc)
