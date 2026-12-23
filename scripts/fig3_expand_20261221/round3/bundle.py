from pathlib import Path
import numpy as np, pandas as pd, openpyxl,json,zipfile,hashlib
o=Path('plot/fig3/expansion_20261221/round3')
x=Path('outputs/02_eval_runs/fig3_expand_20261221/round3')
s=Path('scripts/fig3_expand_20261221/round3')
a=pd.read_csv(o/'all.csv').set_index('dataset')
b=pd.read_csv(o/'shortlist10.csv').set_index('dataset')
pd.testing.assert_frame_equal(a.loc[b.index],b,rtol=1e-13,atol=1e-13)
w=openpyxl.load_workbook(o/'screening.xlsx',read_only=True,data_only=True)
assert [i.max_row for i in w.worksheets[:3]]==[11,21,21]
assert np.allclose([r[5] for r in list(w.worksheets[0].values)[1:]], b.ck24575)
w.close()
prior=pd.read_csv(o.parent/'round2/shortlist9.csv')
full=pd.concat([prior.assign(round=2),b.reset_index().assign(round=3)],ignore_index=True)
assert len(full)==full.dataset.nunique()==19 and 'qpi' not in set(full.dataset)
full.to_csv(o/'fig3_screened_19.csv',index=False)
assert len(list(x.glob('results/*/*.npz')))==260
assert len(pd.read_csv(o/'sample_manifest.csv'))==6994
for k in ['eval_r2.py','encoder.py','retrieval.py']:
 assert (s/k).read_bytes()==(x/'code'/k).read_bytes()
for f in s.glob('*.py'):compile(f.read_text(),str(f),'exec')
with zipfile.ZipFile(o/'screening_20261222.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for p in sorted(o.iterdir()):
  if p.suffix in ('.xlsx','.md','.csv','.json'):z.write(p,p.name)
 for p in sorted(s.iterdir()):
  if p.suffix in ('.sh','.py'):z.write(p,'code/'+p.name)
 for p in sorted((o/'pretrain_audit').glob('*')):
  if p.name!='verified_members.jsonl':z.write(p,'pretrain_audit/'+p.name)
 z.write(x/'verified_inputs.json','verified_inputs.json')
 z.write('plot/fig3/retrieval_candidates_20261221/fm11.txt','fm11.txt')
with zipfile.ZipFile(o/'screening_20261222.zip') as z:
 assert z.testzip() is None and len(z.read('README.md'))>7000
 print(len(z.namelist()),b.decision.value_counts().to_dict(), b.task.value_counts().to_dict(),a.task.value_counts().to_dict())
print('reclaimed',sum(json.loads(v)['bytes'] for f in (x/'logs').glob('*reclaimed.jsonl') for v in f.read_text().splitlines()))
