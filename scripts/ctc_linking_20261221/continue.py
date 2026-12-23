"""One-shot dispatch and collection. Stops on failed jobs, never restarts them."""
import json,os,subprocess,sys,time,shlex
from pathlib import Path
from prepare_external import domains
from prepare import ROOT
from concurrent.futures import ThreadPoolExecutor

HOST='5090-hxw-xzj'
HX='/data/xzj/7b_ld094_hxw_20261204/ctc_linking_20261221'
LOG=ROOT/'logs'
SRC=Path(__file__).parent
GROUPS={'9':domains[:9],'bf':domains[9:11],'3d':domains[11:]}
CONTROLLER=Path('outputs/02_eval_runs/7b_ld094_lyx_20261204/controller_hxw_state.json')


def pause(seconds=30):
    if (ROOT/'STOP').exists():
        raise RuntimeError('STOP requested')
    time.sleep(seconds)


def remote(command, read_only=False):
    while True:
        r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15',HOST,'cd '+HX+' && '+command],
                         stdout=subprocess.PIPE,text=True)
        if r.returncode==255 and read_only:
            pause(90)
            continue
        r.check_returncode()
        return r.stdout.strip()


def ready():
    # Keep the active FP32 queue and its startup reservations ahead of this job.
    data=json.loads(remote('cat ../campaign_fp32/status.json',True))
    return (time.time()-data['time']<150 and data['waiting']==0 and
            all(j['gpu']!=0 for j in data['running'].values()) and
            int(remote('nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits',True))>30300)


def dispatch(tag,command):
    while not ready():
        pause(90)
    pause(20)
    if not ready():
        raise RuntimeError('GPU availability changed before dispatch')
    assert not (ROOT/'STOP').exists()
    launch=f'cd {HX} && bash {command} > logs/external{tag}.log 2>&1; echo $? > logs/external{tag}.exit'
    remote(f'test ! -e STOP && test ! -e logs/external{tag}.log && tmux new-session -d -s clb_external{tag} '+shlex.quote(launch))
    print(time.ctime(),tag,'dispatched once',flush=True)


def wait_exit(tag):
    while True:
        value=remote(f"if test -s logs/external{tag}.exit; then cat logs/external{tag}.exit; "
                     f"elif tmux has-session -t =clb_external{tag} 2>/dev/null; then echo live; else echo stopped; fi",True)
        if value=='0':
            return
        if value!='live':
            raise RuntimeError((tag,'worker exited',value))
        pause()


def collect(tag):
    if tag!='final':
        for m in ['ck21503','ck24575']:
            files=[HOST+':'+HX+'/scores/'+m+'/'+d+'_02.npz' for d in GROUPS[tag]]
            subprocess.run(['rsync','-rt','--',*files,str(ROOT/'scores'/m)+'/'],check=True)
        for d in GROUPS[tag]:
            while not (ROOT/'scores'/'official'/(d+'_02.npz')).exists():
                f=LOG/f'stage{tag}.exit'
                if f.exists() and f.read_text().strip()!='0':
                    raise RuntimeError('official worker failed')
                pause(20)
        args=['extra','--tag','extra'+tag,'--domains',*GROUPS[tag]]
    else:
        subprocess.run(['rsync','-rt',HOST+':'+HX+'/scores/ck26383',str(ROOT/'scores')+'/'],check=True)
        args=['final']
    for script in ('experiment.py','rerank.py'):
        with (LOG/f'score_{tag}_{script}.log').open('w') as f:
            subprocess.run([sys.executable,'-u',str(SRC/script),*args],stdout=f,stderr=subprocess.STDOUT,check=True)
    print(time.ctime(),tag,'scores complete',flush=True)


def external():
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[]
        for tag,ds in GROUPS.items():
            if tag!='9':
                while not (LOG/f'restored{tag}').exists():
                    if (LOG/f'stage{tag}.exit').exists() and (LOG/f'stage{tag}.exit').read_text().strip()!='0':
                        raise RuntimeError('input stage error '+tag)
                    pause()
                dispatch(tag,'extra_hxw.sh '+' '.join(ds))
            wait_exit(tag)
            jobs.append(pool.submit(collect,tag))
        for j in jobs:
            j.result()
    subprocess.run([sys.executable,str(SRC/'report.py')],check=True)


def final():
    print(time.ctime(),'waiting for E4880 EMA ck26383',flush=True)
    while True:
        state=json.loads(CONTROLLER.read_text())
        if '26383' in state['failed']:
            raise RuntimeError(state['failed']['26383'])
        if 26383 in state['done']:
            break
        pause(300)
    pause(180)
    remote('test -s ../weights/26383/VERIFIED && test -s ../train_config_26383_suxin_evalfp32.yaml')
    dispatch('final','run_hxw.sh 26383')
    wait_exit('final')
    collect('final')
    subprocess.run([sys.executable,str(SRC/'report.py')],check=True)


if __name__=='__main__':
    {'external':external,'final':final}[sys.argv[1]]()
