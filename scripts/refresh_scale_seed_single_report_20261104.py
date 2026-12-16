#!/usr/bin/env python3
"""Refresh result evidence without transferring weights, data, or feature caches."""
import argparse,concurrent.futures,datetime,fcntl,gzip,json,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/02_eval_runs/scale_seed_fmid_single_20261104'
REPORT=ROOT/'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/scale_seed_fmid_single_20261104'
SOURCES={
 'main':(None,'/mnt/liyixin22/20tb_splus_b_fmid_20261102/repo/outputs/02_eval_runs/unified_paper'),
 'h100':('suxin-8H100-1','/data_2/suxin/runs/scale_seed_fmid_single_20261104/repo/outputs/02_eval_runs/unified_paper'),
 'lyx':('5090-lyx-xr','/data/xuzijing/scale_seed_fmid_single_20261104/repo/outputs/02_eval_runs/unified_paper')}
def write(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,ensure_ascii=False)+'\n');q.replace(p)
def collect(name):
 host,base=SOURCES[name]
 source=(ROOT/'scripts/audit_scale_seed_fmid_20261104.py').read_text().split("if __name__")[0]
 selected=json.loads((REPORT/'selection.json').read_text())['selected']
 tail="\nHOST="+repr(host or 'main-shared')+"\ncollect_unified("+repr(base)+",lambda m:m in "+repr(selected)+")\nfor f in FITS:f['priority']+=100\nprint(json.dumps(dict(host=HOST,collected_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),models=MODELS,fits=FITS,documents=DOCS,errors=ERRORS)))\n"
 cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',host,'python3','-'] if host else [sys.executable,'-']
 result=subprocess.run(cmd,input=source+tail,text=True,capture_output=True,timeout=150)
 if result.returncode:raise RuntimeError(result.stderr[-2000:])
 data=json.loads(result.stdout);write(OUT/'sources'/f'{name}_supplement.json',data)
 evidence=REPORT/'evidence';evidence.mkdir(exist_ok=True)
 target=evidence/f'{name}_results.json.gz';temporary=target.with_suffix('.tmp')
 with gzip.open(temporary,'wt',encoding='utf-8') as stream:json.dump(data,stream,ensure_ascii=False)
 temporary.replace(target)
 return dict(host=host or 'main-shared',fits=len(data['fits']),errors=data['errors'])
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--loop',action='store_true');a=ap.parse_args()
 with (OUT/'report_refresh.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return
  while True:
   status={}
   with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    pending={pool.submit(collect,n):n for n in SOURCES}
    for task in concurrent.futures.as_completed(pending):
     n=pending[task]
     try:status[n]=task.result()
     except Exception as e:status[n]=dict(error=repr(e))
   subprocess.run([sys.executable,str(ROOT/'scripts/report_scale_seed_fmid_single_20261104.py')],check=True)
   for name in ['h100_global_resident_comparison.json','h100_segmentation_comparison.json','h100_retrieval_inputs_verified.json','h100_dense_invocation_comparison.json','h100_remaining_code_review.json','h100_remaining_code.diff','h100_scientific_code_comparison.json','manifest_stratum_normalization.json']:
    source=OUT/'validation'/name
    if source.exists():shutil.copy2(source,REPORT/'evidence'/name)
   plot=ROOT/'scripts/plot_scale_seed_single_20261104.py'
   if plot.exists():subprocess.run([sys.executable,str(plot)],check=True)
   no_ctc_plot=ROOT/'scripts/plot_scale_seed_no_ctc_20261105.py'
   if no_ctc_plot.exists():subprocess.run([sys.executable,str(no_ctc_plot)],check=True)
   write(OUT/'report_refresh_status.json',dict(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),sources=status))
   print(json.dumps(status),flush=True)
   if not a.loop:return
   time.sleep(120)
if __name__=='__main__':main()
