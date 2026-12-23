"""7B offline probe. Place alongside probe.py, subset.csv and the manifest-aligned 7B.npz."""
import csv, json, hashlib, subprocess, sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
sub=root/'subset.csv'
assert hashlib.sha256(sub.read_bytes()).hexdigest()=='45ed00192879ac40629a33e80222fd41776cbd214cecaabdec7af5ddab2215b9'
rows=list(csv.DictReader(sub.open()))
for r in rows:
    for k in ('frame','label'):
        r[k]=int(r[k])
z=np.load(root/'7B.npz')
assert z['ids'].tolist()==[r['sample_id'] for r in rows]
assert z['x'].shape==(2987,8192) and np.isfinite(z['x']).all()
assert (np.linalg.norm(z['x'].astype(float),axis=1)>0).all()
(root/'sample.json').write_text(json.dumps(rows))
subprocess.run([sys.executable,str(root/'probe.py'),'7B'],check=True)
