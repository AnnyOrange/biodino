"""Keep the authorized qi/zxr full-ID workers alive without restarting children."""
import concurrent.futures, fcntl, json, os, shlex, subprocess, time
from pathlib import Path
from unified_paper_transport import ssh
from prepare_five_scale_full_id_20261030 import ROOT,U,A,read,write
PY='/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python'
def main():
 A.mkdir(parents=True,exist_ok=True)
 with (A/'watch.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return
  jobs=read(U/'five_scale_full_id_queue.json')['tasks']
  pending=[j for j in jobs if not Path(j['result']).is_file()]
  failures=[]
  for j in pending:
   p=U/'states'/f"{j['key']}_attempts.json"
   if p.exists() and read(p).get('attempts',0)>=2:failures.append(dict(key=j['key'],log=j['log'],attempt=read(p)))
  launches=[]
  for lane in ['fast','ctc']:
   subset=[j for j in pending if (j['task']=='cell_tracking')==(lane=='ctc')]
   name=f'five_scale_id_{lane}_queue.json';path=U/name
   content=dict(tasks=subset)
   if not path.exists() or read(path)!=content:write(path,content)
   if not subset:continue
   for host in ['3090-qi','5090-zxr']:
    gpus=range(8) if lane=='fast' else ([2,5,6,7] if host=='3090-qi' else [0,2])
    for gpu in gpus:
     for slot in range(2 if lane=='fast' else 1):
      args=[PY,str(ROOT/'scripts/launch_unified_priority_worker.py'),'--host-label',host,'--gpu',str(gpu),'--queue',name,'--slot',f'fullid30_{lane}_{slot}']
      launches.append((host,args))
  def launch(item):
   host,args=item;command=ssh(host)+[shlex.join(args)] if host=='3090-qi' else args
   try:
    r=subprocess.run(command,text=True,capture_output=True,timeout=25)
    return dict(host=host,returncode=r.returncode,output=r.stdout.strip(),error=r.stderr[-1000:])
   except subprocess.TimeoutExpired:return dict(host=host,error='launch timeout; existing tasks retained')
  with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:result=list(pool.map(launch,launches))
  write(A/'status.json',dict(time=time.time(),registered_jobs=len(jobs),result_files_present=len(jobs)-len(pending),pending_jobs=len(pending),failures=failures,launches=result,note='Result presence is dispatch status, not full scientific acceptance; canonical metric table and raw provenance remain authoritative. Shared GPU/host RAM admission applies to every child.'))
  print(json.dumps(dict(pending=len(pending),failed=len(failures),worker_checks=len(result))))
if __name__=='__main__':main()
