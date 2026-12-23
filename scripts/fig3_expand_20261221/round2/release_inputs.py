"""Run inside a remote fig3_expand_20261221/round2 replica after deliver.py."""
from pathlib import Path
import json,hashlib
assert str(Path.cwd()) in ['/data/xzj/fig3_expand_20261221/round2','/data/xuzijing/fig3_expand_20261221/round2']
checked=json.loads(Path('verified_inputs.json').read_text())
assert len(checked)==31
cache=Path('data')
assert not cache.is_symlink()
tasks=[]
for p in cache.glob('*.npz'):
 if p.name not in checked:continue
 assert p.is_file() and not p.is_symlink() and p.stat().st_nlink==1
 assert hashlib.sha256(p.read_bytes()).hexdigest()==checked[p.name]
 tasks.append(p)
total=0
with Path('logs/reclaimed.jsonl').open('a') as out:
 for p in tasks:
  s=p.stat().st_size
  p.unlink()
  out.write(json.dumps(dict(file=str(p),bytes=s,sha256=checked[p.name]))+'\n')
  total+=s
print(len(tasks),total)
