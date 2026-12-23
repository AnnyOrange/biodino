"""Update exploratory scores. A blank means an unfinished or unsupported cell."""
import numpy as np,pandas as pd, json,zipfile,io,datetime
from pathlib import Path
from sklearn.metrics import average_precision_score
W=Path('outputs/02_eval_runs/fig3_expand_20261221')
O=Path('plot/fig3/expansion_20261221')
O.mkdir(exist_ok=True)
old=Path('plot/fig3/retrieval_candidates_20261221')
models=(old/'fm11.txt').read_text().split()
models[-1]='official'
marks=['ck22527','ck24575','ck26383']
rows={}
def put(task,name,v):
    assert name in models+marks and np.isfinite(v)
    rows.setdefault(task,{})[name]=float(v)
for r in pd.read_csv(old/'pilot.csv').itertuples():
    put('HPA T1 mAP' if r.task=='chammi' else 'HPA gene mAP',r.model.replace('dinov3_official_7b_fp8off_ck0','official'),r.macro_mAP)
    put('HPA T1 Hit@1' if r.task=='chammi' else 'HPA gene Hit@1',r.model.replace('dinov3_official_7b_fp8off_ck0','official'),r.macro_hit1)
z=zipfile.ZipFile(next(Path('/mnt/huawei_deepcad/benchmark/segmentation/GlaS_MICCAI2015').glob('*.zip')))
meta=pd.read_csv(io.BytesIO(z.read('Warwick_QU_Dataset/Grade.csv')),skipinitialspace=True).set_index('name')
sha={}
for p in sorted((W/'results').glob('*/*/*.json')):
    name=p.parent.parent.name
    d=json.loads(p.read_text())
    if p.name=='scores.json':
        r=d['results'][0]
        assert name==r['model']
        prefix={'chammi':'HPA T1','chammi_task3':'HPA T3','hpa_gene':'HPA gene'}[p.parent.name]
        put(prefix+' mAP',name,r['macro_map'])
        put(prefix+' Hit@1',name,r['macro_hit1'])
        continue
    if p.name!='result.json':continue
    t=d['task']
    assert name==d['model'] and t==p.parent.name.removesuffix('_dense')
    assert sha.setdefault(t,d['source_sha256'])==d['source_sha256']
    if p.parent.name.endswith('_dense'):
        put(t+' foreground Dice',name,d['segmentation']['mean_fg_dice'])
        continue
    if 'classification' in d:put(t+' balanced accuracy',name,d['classification']['balanced_accuracy'])
    if 'segmentation' in d:put(t+' foreground Dice',name,d['segmentation']['mean_fg_dice'])
    if 'regression' in d:put('CellFMCount R2',name,d['regression']['r2'])
    for k in ['moa_nsc','moa_no_shared_week','cross_patient_grade']:
        if k in d:
            put(k+' mAP',name,d[k]['macro_mAP'])
            put(k+' Hit@1',name,d[k]['macro_hit1'])
    if t=='dermamnist' and (p.parent/'test_train.npz').exists():
        with np.load(p.parent/'test_train.npz') as a:
            for k,m in [('ap','mAP'),('hit','Hit@1')]:
                put('dermamnist '+m,name,pd.Series(a[k]).groupby(a['label']).mean().mean()*100)
    if t=='glas':
        fp=p.parent/'features.npz'
        if not fp.exists():
            cached=p.parent/'grade5.npz'
            if cached.exists():
                with np.load(cached) as a:
                    for k,m in [('ap','mAP'),('hit','Hit@1')]:
                        put('GlaS 5 grades '+m,name,pd.Series(a[k]).groupby(a['labels']).mean().mean()*100)
            continue
        with np.load(fp) as a:
            f=a['features'].astype('float32')
            ids=a['ids']
        f/=np.linalg.norm(f,axis=1,keepdims=True)
        labels=meta.loc[ids].iloc[:,2].str.strip().to_numpy(str)
        groups=meta.loc[ids].iloc[:,0].to_numpy()
        valid=groups[:,None]!=groups
        y=labels[:,None]==labels
        assert np.all((y&valid).any(1))
        s=f@f.T
        ap=np.array([average_precision_score(a[m],b[m]) for a,b,m in zip(y,s,valid)])
        n=valid.sum(1);r=(y&valid).sum(1)
        h=np.cumsum(1/np.arange(1,len(ids)+1))[n-1]
        base=(h+(r-1)/(n-1)*(n-h))/n
        ties=valid & (s==np.where(valid,s,-np.inf).max(1,keepdims=True))
        hit=(y&ties).sum(1)/ties.sum(1)
        np.savez(p.parent/'grade5.npz',ap=ap,hit=hit,ids=ids,labels=labels,group=groups,random=base)
        put('GlaS 5 grades Hit@1',name,pd.Series(hit).groupby(labels).mean().mean()*100)
        put('GlaS 5 grades mAP',name,pd.Series(ap).groupby(labels).mean().mean()*100)
        print('grade5 random mAP',pd.Series(base).groupby(labels).mean().mean()*100)
df=pd.DataFrame(rows).T.reindex(columns=models+marks)
df['n_fm']=df[models].count(axis=1)
df['best_fm']=df[models].max(axis=1)
df['leader']=df[models].apply(lambda r:r.idxmax() if r.notna().any() else '',axis=1)
for k in marks:df[k+'_gap']=df[k]-df.best_fm
current=next(k for k in reversed(marks) if df[k].notna().all())
df=df.sort_values(current+'_gap',ascending=False)
df.index.name='task'
df.to_csv(O/'scores.tmp')
(O/'scores.tmp').replace(O/'scores.csv')
lines=['# Fig. 3 扩展筛查','',datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),'',
f'探索性事后筛选。按已测全的最新自训点 {current} 相对最强对照的差值降序。分数乘 100，差值为百分点。空格表示待测或缺失。official 为 DINOv3-7B。对照不足 11 个时仅作阶段性比较。自训 ck26383 与合作方同编号分开。检索主指标 mAP，辅助指标宏平均 Hit@1。各行独立比较，同一数据集不重复计权。','',
f'| Task | ck22527 | ck24575 | ck26383 | 最强对照 | 分数 | 已测对照 | Δ{current[2:]} |',
'|---|---:|---:|---:|---|---:|---:|---:|']
def fmt(v):return '' if pd.isna(v) else f'{v:.2f}'
for t,r in df.iterrows():
    lines.append('| '+' | '.join([t]+[fmt(r[k]) for k in marks]+[r.leader,fmt(r.best_fm),str(int(r.n_fm)),fmt(r[current+'_gap'])])+' |')
(O/'stage.tmp').write_text('\n'.join(lines)+'\n')
(O/'stage.tmp').replace(O/'STATUS.md')
print('\n'.join(lines[-len(df):]))
import subprocess,sys
subprocess.run([sys.executable,str(Path(__file__).with_name("paired.py"))],check=True)
if df.loc['HPA T3 Hit@1','n_fm']==11:
    subprocess.run([sys.executable,str(Path(__file__).with_name("hpa_audit.py"))],check=True)
