"""Run byte-identical GitHub CLI on shards of original well images."""
import os,sys,subprocess,concurrent.futures,json,time
from pathlib import Path
p=Path.cwd()
t=sys.argv[1]
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',OPENCV_FOR_THREADS_NUM='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH=f"{p}/limit:{p}/upstream/Train_Eval:{p.parent}/deps_cuda12")
D=Path('release/medaka_test_data')
cmd=['/data_2/suxin/envs/dinov3/bin/python','upstream/Train_Eval/tools/Run/run_model.py','-c','../Models/Medaka/DefaultConfigGPU.json','-p','LO','-t',t,'-b','8','-d','cpu']
def launch(job):
 d,j,files=job
 dest=Path('runs')/t/d.parent.relative_to(D)/str(j)
 inp=dest/'images'
 inp.mkdir(exist_ok=True,parents=True)
 for f in files:
  g=inp/f.name
  if not g.exists():g.symlink_to(f.resolve())
 assert len(list(inp.glob('*.jpg')))==len(files)
 out=dest/'python_result_onnx_8_json'
 log=dest/'run.log'
 if log.exists():raise RuntimeError(str(log))
 with log.open('w') as h:
  args=cmd+['-i',str(inp),'-o',str(dest)]
  print(args,file=h,flush=True)
  rc=subprocess.call(args,env=env,stdout=h,stderr=h)
 print(dest,rc,len(list(out.glob('*.json'))),len(files),flush=True)
jobs=[]
for d in sorted(D.glob('*/*/*/images')):
 files=sorted(d.glob('*.jpg'))
 assert len(files)==450
 for j in range(2):jobs.append((d,j,files[j::2]))
assert len(jobs)==28
with concurrent.futures.ThreadPoolExecutor(28) as ex:list(ex.map(launch,jobs))
