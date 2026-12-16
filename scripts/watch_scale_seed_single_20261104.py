#!/usr/bin/env python3
"""Keep only this authorized single-run queue alive; never stop other processes."""
import argparse,fcntl,json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUNNER=ROOT/'scripts/run_scale_seed_single_20261104.py'
PYTHON='/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python'
def read(p):return json.loads(p.read_text())
def write(p,d):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def main():
 p=argparse.ArgumentParser();p.add_argument('--host',required=True);p.add_argument('--campaign',type=Path,default=ROOT/'outputs/02_eval_runs/scale_seed_fmid_single_20261104');p.add_argument('--loop',action='store_true');a=p.parse_args();out=a.campaign
 children={}
 with (out/f'watch_{a.host}.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return
  while True:
   campaign=read(out/'campaign.json');jobs=read(out/'queue.json')['tasks'];gpus=campaign['evaluation_hosts'][a.host]
   active={}
   for p in Path('/proc').glob('[0-9]*/cmdline'):
    try:argv=[x.decode() for x in p.read_bytes().split(b'\0') if x]
    except (OSError,UnicodeDecodeError):continue
    if str(RUNNER) in argv and '--worker' in argv and str(out) in argv and '--slot' in argv:active[argv[argv.index('--slot')+1]]=int(p.parent.name)
   for key,proc in list(children.items()):
    if proc.poll() is not None:children.pop(key)
   missing=[j for j in jobs if not Path(j['result']).is_file()];gpu_info=[];started=[]
   if missing and not (out/'USER_EVALUATION_PAUSED.json').exists():
    for gpu in gpus:
     row=subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',');used,total,util=map(int,row)
     ours=any(slot.startswith(f'scale_single_{a.host}_g{gpu}_') for slot in active)
     idle_required=a.host.startswith('cpu') or a.host=='5090-lyx-xr'
     eligible=not idle_required or ours or (used<512 and util<5)
     gpu_info.append(dict(gpu=gpu,used_mib=used,total_mib=total,utilization=util,empty_gpu_required=idle_required,eligible=eligible))
     if not eligible:continue
     for slot_index in range(2 if a.host=='deepcad' else 5):
      slot=f'scale_single_{a.host}_g{gpu}_{slot_index}'
      if slot in active:continue
      interpreter=campaign.get('python',PYTHON)
      cmd=[interpreter,'-u',str(RUNNER),'--campaign',str(out),'--worker','--host-label',a.host,'--gpu',str(gpu),'--slot',slot,'--python',interpreter,'--queue-file',str(out/'queue.json')]
      with (out/'logs'/f'worker_{slot}.log').open('a') as log:proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
      children[slot]=proc;started.append(dict(slot=slot,pid=proc.pid))
   write(out/f'host_{a.host}.json',dict(time=time.time(),pid=os.getpid(),job_outputs_present=len(jobs)-len(missing),jobs=len(jobs),workers=active,started=started,gpus=gpu_info,note='Output existence only; scientific verification is separate. GPU/RAM admission applies per child.'))
   if not a.loop or not missing:return
   time.sleep(45)
if __name__=='__main__':main()
