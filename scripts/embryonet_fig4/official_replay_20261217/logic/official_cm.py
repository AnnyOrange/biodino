"""Run upstream evaluator on unedited release labels with labels attached to released boxes."""
from pathlib import Path
import csv,json,sys,subprocess,collections
import numpy as np
base=Path('release/medaka_test_data')
src=Path('logic')
expected=list(csv.DictReader(open(src/'all_protocols.csv')))
tags=[]
for t in ['450','9000']:
 groups=collections.defaultdict(list)
 for x in csv.DictReader(open(src/(t+'_tracks.csv'))):groups[x['well'],x['filename']].append(x)
 for f in base.glob('*/*/*/matvey_relabel_json/*.json'):
  groups.setdefault((str(f.parent.parent.relative_to(base)),f.name),[])
 assert len(groups)==5850 and sum(map(len,groups.values()))==43002
 for field in ['raw','cpp']:
  tag='release_'+field+t
  tags.append(tag)
  for (well,f),values in groups.items():
   ann=base/well/'matvey_relabel_json'
   out=Path('score_input')/tag/well
   (out/tag).mkdir(parents=True,exist_ok=True)
   if not (out/ann.name).exists():(out/ann.name).symlink_to(ann.resolve())
   labels=json.load(open(ann/f))['detection_list']
   pred={int(v['embryo']):v for v in values}
   assert len(pred)==len(labels)
   det=[]
   for item in labels:
    row=pred[int(item['id'])]
    assert row['released']==item['className'] and str(item['confidence'])==row['confidence']
    det.append(dict(tlx=item['tlx'],tly=item['tly'],brx=item['brx'],bry=item['bry'],id=item['id'],className=row[field],severe=100))
   (out/tag/f).write_text(json.dumps(dict(detection_list=det)))
subprocess.run([sys.executable,'plot_official.py',*tags],check=True)
for row in expected:
 if row['include_low_conf']=='True' and row['truth']=='released':
  tag='release_'+row['stage']+row['t']
  out=Path('results')
  with (out/(tag+'_cm.csv')).open() as f:
   a=list(csv.reader(f)); cm=np.array([l[1:] for l in a[1:]],float)
  assert np.array_equal(cm,json.loads(row['matrix'])),(cm,row)
  assert abs(float((out/(tag+'_accuracy.txt')).read_text())-float(row['acc']))<1e-8
  print(tag,cm.tolist(),flush=True)
