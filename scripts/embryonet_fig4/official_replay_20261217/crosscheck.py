"""Validate paired-label counts with unmodified GitHub scoring code.

Adapter is post-matching. Rows use synthetic coordinates to encode row numbers
only, so official tools do not attempt a second spatial alignment.
"""
from pathlib import Path
import json,sys,csv,subprocess,collections
import numpy as np
base=Path('results')
def metrics(y,p):
 c=np.bincount(y*3+p,minlength=9).reshape(3,3)
 return np.mean(y==p),np.mean(2*c.diagonal()/np.maximum(1,c.sum(0)+c.sum(1)))
def compare(t):
 rows=list(csv.DictReader((base/(t+'_paired.csv')).open()))
 name='paired'+t
 d=Path('score_input')/name/'Run'/'Panel'/'A001'
 for tag,field in [('matvey_relabel_json','released'),(name,'p0.5')]:
  a=[dict(tlx=i,tly=0,className=r[field]) for i,r in enumerate(rows) if r['confidence']=='True' and r['p0.5']]
  (d/tag).mkdir(exist_ok=True,parents=True)
  (d/tag/'matched.json').write_text(json.dumps(dict(detection_list=a)))
 subprocess.run([sys.executable,'plot_official.py','raw'+t,name],check=True)
 tab=next(csv.DictReader((base/(t+'_metrics.csv')).open()))
 assert (base/(name+'_cm.csv')).exists()
 assert abs(float((base/(name+'_accuracy.txt')).read_text())-float(tab['accuracy']))<1e-8
 assert abs(np.mean([float(x) for x in (base/(name+'_f1_score.csv')).read_text().splitlines()[1].split(',')])-float(tab['macro_f1']))<1e-8
 # Compare official CLI with the actual previous crop-level predictions on shared samples.
 classes=['NORMAL','NODAL','BOOM']
 legacy=json.loads(Path('../v2_paper/medaka_test.json').read_text())['rows']
 ref={(Path(x['annotation']).name,str(x['embryo'])):x for x in legacy}
 assert len(ref)==42678
 z=np.load('../v2_paper/results/medaka/official/predictions_'+('native' if t=='450' else 'selected')+'.npz')
 old=dict(zip(z['sample_id'].tolist(),z['tta'].argmax(1)))
 assert set(old)=={x['sample_id'] for x in legacy}
 pairs=[]
 for r in rows:
  if r['confidence']!='True':continue
  x=ref[r['filename'],r['embryo']]
  assert x['released_class']==r['released'] and x['label_name']==r['assigned']
  if r['p0.5']:
   pairs.append((x['sample_id'],x['label'],old[x['sample_id']],classes.index(r['p0.5']),r['released']!='UNKNOWN'))
 with (base/(t+'_comparison.csv')).open('w') as f:
  w=csv.writer(f)
  w.writerow(['protocol','n','agreement','crop_accuracy','crop_macro_f1','cli_accuracy','cli_macro_f1'])
  for mode in ['released','assigned']:
   a=np.array([x[1:4] for x in pairs if mode=='assigned' or x[4]])
   y,prev,new=a.T
   w.writerow([mode,len(a),np.mean(prev==new),*metrics(y,prev),*metrics(y,new)])
 with (base/(t+'_matched_ids.csv')).open('w') as f:
  w=csv.writer(f);w.writerow(['sample_id','assigned_truth','crop_prediction','cli_prediction','published_nonunknown']);w.writerows(pairs)
for t in sys.argv[1:]:compare(t)
