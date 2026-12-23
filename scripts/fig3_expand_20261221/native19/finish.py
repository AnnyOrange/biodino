from score import v,o,models,check,sha,np,pd,json,Path
def run():
 rows=[];manifest=[];hashes={};mapping={}
 for m in models:
  for job in ['main','dense','restore','sr','super']:
   assert (v/'logs'/f'{job}_{m}.exit').read_text().strip()=='0'
 for p in sorted((v/'data').glob('*.npz')):
  k=p.stem;hashes[k]=sha(p)
  assert hashes[k]==p.with_suffix('.sha').read_text()
  with np.load(p) as d:
   ids,te=d['ids'],d['te'].astype(int)
   assert len(ids)==len(set(ids))
   splits=['train','test'] if k in ['bb','sph'] else (['train','test','test_mix'] if k=='fmd' else ['train','validation','test'])
   for i,t in zip(ids,te):
    manifest.append([k,i,splits[t]])
    if k in ['bb','sph']:assert splits[t] in i.split('/')
    if k=='fmd' and t!=2:
     ty,_,f,_=i.split('/')
     assert (int(f)==19)==(t==1)
     mapping['FMD',ty,f]=splits[t]
   if not k.startswith('sr_'):continue
   g=d['groups']
   for t,l,h in [(0,6,35),(1,1,5),(2,36,50)]:
    assert set(g[te==t])==set(range(l,h+1))
   for i,a,t in zip(ids,g,te):
    ty,cell=i.split('/')[:2]
    assert cell==f'Cell_{a:03d}' and k=='sr_'+ty
    mapping['BioSR',ty,cell]=splits[t]
   expected=np.repeat(ids[te==2],10)
  for m in models:
   r=check(m,k)
   a=pd.DataFrame(r['rows'],columns=r['columns'])
   assert np.array_equal(expected,a.id) and np.isfinite(a.iloc[:,1:]).all().all()
   assert np.allclose(a[list(r['metrics'])].mean(),list(r['metrics'].values()))
   if m==models[0]:ref=a.copy()
   else:
    assert a.iloc[:,:4].equals(ref.iloc[:,:4])
    assert np.allclose(a.iloc[:,7:],ref.iloc[:,7:],atol=1e-5,rtol=1e-5)
   a.insert(0,'specimen',k[3:]);a.insert(0,'model',m);rows.append(a)
 assert len(hashes)==8
 (o/'input_hashes.json').write_text(json.dumps(hashes,indent=2))
 pd.DataFrame(manifest,columns=['task','id','split']).to_csv(o/'splits.csv',index=False)
 b=pd.concat(rows,ignore_index=True)
 assert len(b)==6750*12
 b.to_csv(o/'BioSR_test.csv.gz',index=False)
 metrics=b.columns[6:].tolist()
 a=b.groupby(['model','specimen'])[metrics].mean()
 a.to_csv(o/'BioSR_structures.csv')
 print(a.loc['ck24575'])
 x=pd.read_csv(o/'three.csv',index_col=0)
 x.columns=[('BBBC050_' if i<3 else 'Spheroid_' if i<6 else 'FMD_')+c for i,c in enumerate(x.columns)]
 x=x.join(a.groupby('model').mean().add_prefix('BioSR_'))
 assert list(x.index)==models and np.isfinite(x).all().all()
 x.to_csv(o/'all_models.csv')
 summary=[]
 for c in x:
  if 'input' in c or 'bicubic' in c:continue
  z=x[c];f=z.drop('ck24575');s=z['ck24575']
  summary.append([c,s,f.idxmax(),f.max(),s-f.max(),1+int((f>s).sum())])
 t=pd.DataFrame(summary,columns=['指标','BioPano ck24575','FM11 最强模型','FM11 最高分','差值','名次'])
 t.to_csv(o/'summary.csv',index=False,encoding='utf-8-sig')
 print(t.round(5).to_string(index=False))
 print(x[['BioSR_PSNR','BioSR_SSIM','BioSR_bicubic_PSNR','BioSR_bicubic_SSIM']].round(5))
 hits=[]
 for line in (v.parent/'round3/logs/overlap_candidates.jsonl').open():
  d=json.loads(line);p=d.get('original_path','')
  if '/2-FMD/' in p:key=('FMD',Path(p).parts[-4],Path(p).parts[-2])
  elif '/17-BioSR/' in p:key=('BioSR',*Path(p).name.split('#')[1:3])
  else:continue
  hits.append([*key,mapping.get(key,'unknown'),Path(p).name,d['_shard'],d['_key']])
 h=pd.DataFrame(hits,columns=['dataset','type','group','split','file','shard','record'])
 h.to_csv(o/'source_matches.csv',index=False)
 print(h.drop_duplicates(['dataset','type','group']).groupby(['dataset','split']).size())
 print(h[h.split=='test'].file.to_list())
if __name__=='__main__':run()
