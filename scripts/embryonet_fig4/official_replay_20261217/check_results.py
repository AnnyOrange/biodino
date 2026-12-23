import json,csv
from pathlib import Path
p=Path(__file__).resolve().parents[3]/'outputs/00_reports/fig4/embryonet/official_replay_20261217'
def read(name):return list(csv.DictReader((p/name).open()))
for t in ('450','9000'):
 assert len([s for s in (p/('status'+t+'.log')).read_text().splitlines() if s.endswith(' 0 225 225')])==28
 m=json.loads((p/(t+'_audit.json')).read_text())
 assert m['cli_files']==6300 and m['files']==5850
 a=read(t+'_metrics.csv')
 for r in a:
  assert sum(map(sum,json.loads(r['matrix'])))==int(r['n'])
 for r in read(t+'_comparison.csv'):
  s=next(x for x in a if x['iou']=='0.5' and x['protocol']==r['protocol'])
  assert r['n']==s['n']
  for k in ('macro_f1','accuracy'):assert abs(float(r['cli_'+k])-float(s[k]))<1e-8
 assert any(err in (p/('raw'+t+'.log')).read_text() for err in ('not compatible','IndexError: list index out of range'))
 assert abs(float((p/('paired'+t+'_accuracy.txt')).read_text())-float(a[0]['accuracy']))<1e-8
assert {i['sample_id'] for i in read('450_matched_ids.csv')}=={i['sample_id'] for i in read('9000_matched_ids.csv')}
print('Complete files, matched IDs, published scoring code and paired metrics verified.')
