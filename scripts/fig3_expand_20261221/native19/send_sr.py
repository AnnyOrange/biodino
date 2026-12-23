import subprocess as sp,sys,concurrent.futures,os
from pathlib import Path
v=Path('outputs/02_eval_runs/fig3_expand_20261221/native19/data')
def send(host,root):
 p=v/(key+'.npz')
 dst=root+'/fig3_expand_20261221/native19/data'
 def chunk(i):
  with p.open('rb') as f:
   f.seek(i*step); b=f.read(step)
   sp.run(['ssh',host,f'cd {dst} && cat > {key}.part{i:02}'],input=b,check=True)
 step=6000000
 with concurrent.futures.ThreadPoolExecutor(6) as pool:list(pool.map(chunk,range((p.stat().st_size+step-1)//step)))
 sha=p.with_suffix('.sha').read_text()
 sp.run(['ssh',host,f'cd {dst} && cat {key}.part?? > {key}.new && echo "{sha}  {key}.new" | sha256sum -c && mv {key}.new {key}.npz && echo -n {sha} > {key}.sha && rm {key}.part??'],check=True)
import time
for key in ['sr_CCPs','sr_ER','sr_F-actin','sr_F-actin_Nonlinear','sr_Microtubules']:
 for trial in range(300):
  if (v/(key+'.sha')).is_file() and len((v/(key+'.sha')).read_text())==64:break
  time.sleep(2)
 else:raise RuntimeError(key)
 print(key,flush=True)
 with concurrent.futures.ThreadPoolExecutor(2) as pool:
  list(pool.map(send,['5090-hxw-xzj','5090-lyx-xr'],['/data/xzj','/data/xuzijing']))
