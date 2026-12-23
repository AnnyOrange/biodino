from pathlib import Path
import json,tarfile,zipfile,collections,sys,hashlib
sys.path.insert(0,str(Path.cwd().parent))
from archives import Archive
with Archive(34) as a,tarfile.open(fileobj=a) as t:
 m=next(i for i in t if i.isfile() and i.name.endswith('.zip'))
 with zipfile.ZipFile(t.extractfile(m)) as z:
  counts=collections.Counter()
  for i in z.infolist():
   p=Path(i.filename)
   if '__MACOSX' in p.parts or i.is_dir() or '..' in p.parts or p.is_absolute():continue
   if p.suffix.lower() not in ('.json','.jpg','.txt','.csv','.xml','.xlsx','.md'):continue
   if p.parent.name=='images' and p.suffix.lower()=='.jpg' or p.suffix.lower()!='.jpg':
    counts[str(p.parent)]+=1
    z.extract(i,'release')
  Path('inventory.json').write_text(json.dumps(counts,indent=2))
  print([(k,v) for k,v in counts.items() if k.endswith('images')])
