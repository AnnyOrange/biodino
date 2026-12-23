"""Follow up the fixed-input screen with training-source and pixel checks."""
from prepare import *
from collections import Counter
import pandas as pd,json
O=Path('plot/fig3/expansion_20261221/round3')
U=O/'pretrain_audit'
raw=Path('outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/sft_curation_inventory_20261113/raw_meta')
matches=[json.loads(l) for l in (U/'verified_all.jsonl').read_text().splitlines()]
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
pixels=[]
for key,d in zip(['fmd','biosr'],matches[-2:]):
 f=key=='fmd'
 y=read(D/'Generation/FMD/extracted/WideField_BPAE_B/gt/18/avg50.png') if f else np.frombuffer((D/'Generation/BioSR/extracted/Microtubules/Cell_027/SIM_gt.mrc').read_bytes()[1024:],'<u2').reshape(1004,1004)
 sample='Generation/FMD/extracted/WideField_BPAE_B/gt/18/avg50.png' if f else 'Microtubules_Cell_027'
 with np.load(X/'data'/(key+'.npz')) as data:
  k=list(data['ids']).index(sample)
  assert np.array_equal(data['x'][k],scale(y)[...,0])
  fold=int(data['fold'][k])
 b=read(d['source'])
 i,j,h,w=d['crop']
 assert digest(b[i:h,j:w])==d['sha256_pixels']
 recon=np.rint(b.astype(float)/65535*np.ptp(y)+y.min()).astype(y.dtype) if f else b[::-1]
 assert np.array_equal(recon,y)
 pixels.append(dict(dataset=key,eval_id=sample,fold=fold,shard=Path(d['shard']).name,member=d['member'],transform='restore original 8-bit range [12,252], round' if f else 'vertical flip to original row order',region=str(d['crop']),pixel_count=(h-i)*(w-j),mismatches=0))
pd.DataFrame(pixels).to_csv(U/'pixel_matches.csv',index=False)
sources=Counter()
field=Counter()
ids={n:set(np.load(X/'data'/(n+'.npz'))['ids']) for n in ('fmd','biosr')}
seen={'fmd':set(),'biosr':set()}
for line in (X/'logs/overlap_candidates.jsonl').open():
 row=json.loads(line);p=row.get('source_path',row.get('original_path',''))
 for name in ['idr0017','idr0072','idr0009','idr0093','idr0034','bbbc022','17-BioSR','2-FMD']:
  if name in p:sources[name]+=1
 if '/2-FMD/' in p:
  a=p.split('/');k='Generation/FMD/extracted/'+a[-4]+'/gt/'+a[-2]+'/avg50.png'
  if k in ids['fmd']:seen['fmd'].add(k)
 if '/17-BioSR/' in p:
  a=p.split('/')[-1].split('#');k=a[1]+'_'+a[2] if len(a)>3 else ''
  if k in ids['biosr']:seen['biosr'].add(k)
print(sources,{k:len(v) for k,v in seen.items()})
table=pd.read_csv(O/'all.csv')
keep=set(pd.read_csv(O/'shortlist10.csv').dataset)
table['top10']=table.dataset.isin(keep)
records={
 'fmd':('同图已核验','2-FMD','训练池含评测整图，灰度还原后匹配'),
 'biosr':('同图裁块已核验','17-BioSR','训练池含评测图中心 512 × 512 裁块'),
 'idr0017':('同研究已核验','idr0017','实际训练分片直接命中，未证明同图'),
 'idr0072':('同研究已核验','idr0072','实际训练分片直接命中，未证明同图'),
 'idr0037':('收录关系风险','idr0034','训练池有 IDR0034，IDR0037 收录了该研究，子集是否交叠未知'),
 'idr0080':('上游来源池命中','','5TB 整理路径表含同研究，未确认最终分片'),
 'idr0009':('抽样同研究','idr0009','历史分片抽样命中'),
 'idr0093':('抽样同研究','idr0093','历史分片抽样命中'),
 'bbbc022':('同研究已核验','bbbc022','通过 IDR0036 核验，IDR0016 也有 BBBC022 路径')}
def check(n):return records.get(n,('待核实','','抽样未发现明确同源证据，不能认定独立'))
table['source_status']=[check(n)[0] for n in table.dataset]
table['sampled_records']=[sources.get(check(n)[1],None) for n in table.dataset]
table['evidence']=[check(n)[2] for n in table.dataset]
table[['dataset','top10','decision','source_status','sampled_records','evidence','metric','ck24575','top','gap']].to_csv(U/'source_audit.csv',index=False)
print(table[table.top10].source_status.value_counts())
