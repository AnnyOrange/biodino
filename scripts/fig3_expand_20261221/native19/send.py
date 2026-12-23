import subprocess as sp,sys,concurrent.futures,os
from pathlib import Path
v=Path('outputs/02_eval_runs/fig3_expand_20261221/native19/data')
def send(host,root):
 p=v/'fmd.npz'
 dst=root+'/fig3_expand_20261221/native19/data'
 def chunk(i):
  with p.open('rb') as f:
   f.seek(i*step); b=f.read(step)
   sp.run(['ssh',host,f'cd {dst} && cat > fmd.part{i:02}'],input=b,check=True)
 step=20000000
 with concurrent.futures.ThreadPoolExecutor(5) as pool:list(pool.map(chunk,range((p.stat().st_size+step-1)//step)))
 sha=p.with_suffix('.sha').read_text()
 sp.run(['ssh',host,f'cd {dst} && cat fmd.part?? > fmd.new && echo "{sha}  fmd.new" | sha256sum -c && mv fmd.new fmd.npz && echo -n {sha} > fmd.sha && rm fmd.part??'],check=True)
with concurrent.futures.ThreadPoolExecutor(2) as pool:
 list(pool.map(send,['5090-hxw-xzj','5090-lyx-xr'],['/data/xzj','/data/xuzijing']))
