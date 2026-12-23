"""Run from fig3_expand_20261221 only. Completed frozen-feature files, never model weights."""
import sys,json
from pathlib import Path
assert Path.cwd().name=='fig3_expand_20261221'
log=Path('round2/logs/reclaimed.jsonl')
total=0
for f in Path('results').glob('*/*/features.npz'):
 if f.is_symlink() or f.parent.is_symlink():continue
 d=f.parent;task=d.name;k=d.parent.name
 if task=='glas' and not (d/'grade5.npz').is_file():continue
 if task=='dermamnist' and not (d/'test_train.npz').is_file():continue
 if task in ['chammi','chammi_task3','hpa_gene']:
  check=d/'scores.json'
  if not (d/(k+'.npz')).exists():continue
 else:check=d/'result.json'
 if not check.is_file():continue
 a=json.loads(check.read_text())
 if a.get('model',a.get('results',[{}])[0].get('model'))!=k:continue
 if f.name!='features.npz' or f.stat().st_nlink!=1:continue
 sz=f.stat().st_size
 with log.open('a') as out:out.write(json.dumps(dict(file=str(f),bytes=sz))+'\n')
 f.unlink();total+=sz
print('bytes reclaimed',total)
