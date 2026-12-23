"""Only score complete paired sets. Keep tracking separate from identity retrieval."""
import csv,datetime as dt,json,statistics as st
from design import work,sets,models,sha,Path
import numpy as np

out=Path('plot/fig3/tracking_20261221')
rem=work/'remote'
plan=json.loads((rem/'jobs.json').read_text())
status=json.loads((rem/'progress.json').read_text())
locked=plan['locked']
assert len(plan['todo'])==8*8*12
assert {a for d,a,s in plan['todo']}==set(models)
proto=sha(work/'code/PROTOCOL.md')
assert proto==locked['code/PROTOCOL.md']
name={'none':'Trackastra without FM','centroid':'Centroid only','pixels':'Raw pixels'}
with (Path('plot/fig3/fig3_20261215/data/models.csv')).open(encoding='utf-8-sig') as f:
    for m,row in zip(models,csv.DictReader(f),strict=True):
        assert row['model']=={'ck26383':'e4880ld094_26383','official':'dinov3_official_7b_fp8off_ck0'}.get(m,m)
        name[m]=row['name'] if m!='ck26383' else 'E4880 ck26383 (self-trained)'
def save(filename,rows):
    p=out/'data'/filename
    with p.with_suffix('.tmp').open('w',newline='',encoding='utf-8-sig') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    p.with_suffix('.tmp').replace(p)
hits={}
for root in (work,rem):
    for p in (root/'scores').glob('*/*.json'):
        info=json.loads(p.read_text())
        m,d=info['model'],info['dataset']
        assert (m,d) not in hits and d in sets and m in name
        assert info['protocol']==proto and info['scoring_sha']==sha(work/'code/match.py')
        assert info['sequence']=='01' and 0<=info['top1']<=1
        hits[m,d]=info
for d in sets:
    pool=[r for (a,j),r in hits.items() if j==d]
    for k in ['pixel_sha','query_sha','chance','n','n_available']:
        assert len({v[k] for v in pool})==1
save('cell_identity.csv',list(hits.values()))
metrics={}
for p in sorted((rem/'pilot').glob('*/*/*/result.json')):
    if not p.with_name('audit.ok').exists():continue
    r=json.loads(p.read_text())
    d,m,s=r['dataset'],r['arm'],r['seed']
    assert d in sets and m in models+['none'] and s in range(8)
    assert r['train']=='02' and r['evaluate']=='01' and r['batch']==8 and r['updates']==1024
    assert r['pilot_sha']==next(v for k,v in locked.items() if k.endswith('/pilot.py'))
    if m!='none':
        assert r['wrapper_sha']==locked['code/trajectory.py']
        assert r['metadata']['protocol']==proto
    assert all(0<=r[k]<=1 for k in ['LNK','CT','TF'])
    metrics[m,d,s]={k:r[k] for k in ['dataset','arm','seed','LNK','CT','TF','ED','EA','EC','n_ref_edges','n_pred_edges','n_objects','n_ref_tracks','n_pred_tracks','paired_draws']}
for d in sets:
    for s in range(8):
        rows=[r for (a,j,k),r in metrics.items() if j==d and k==s]
        for k in ('paired_draws','n_ref_edges','n_objects'):
            assert len({r[k] for r in rows})<=1
if metrics:save('cell_linking.csv',list(metrics.values()))
def avg(xs):return st.mean(list(xs))
control=avg(hits['centroid',d]['top1'] for d in sets)
chance=avg(hits['centroid',d]['chance'] for d in sets)
pix=avg(hits['pixels',d]['top1'] for d in sets)
n=sum(hits['centroid',d]['n'] for d in sets)
bio='ck26383'
covered=[m for m in models if all((m,d) in hits for d in sets)]
complete=[m for m in ['none']+models if all((m,d,s) in metrics for d in sets for s in range(8))]
issues=[p.stem for base in (work,rem) for p in (base/'logs').glob('*.failure')]
held=status['paused'] or status['failed'] or issues
lines=['# Fig. 3f 追踪进度','',
       '更新时间为 '+dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')+'。','',
       f"已完成跨帧身份匹配的 FM 为 {len(covered)}/12。已复核的 Trackastra 训练结果为 {sum(m!='none' for m,d,s in metrics)}/768 项，另有 {sum(m=='none' for m,d,s in metrics)}/64 项无 FM 对照。",'']
if held:lines+=['**有中断，正在保留现场。** '+str(held),'']
if bio not in covered:
    lines+=['自训 E4880 ck26383 尚无完整模型结果。原图为合作方版本，权重一致性待核实。此处不做跨模型排名。','']
lines+=['## 八个数据集的等权结果','',
'Top-1 在 01 序列上按每个数据集的有效查询取均值。LNK、CT、TF 在每个种子内对八集等权，再对八个种子取均值。均乘以 100。每项结果只在完整时显示，空位表示尚未出齐。','',
'| 模型 | Top-1 | 关联进度 | LNK | CT | TF |','|---|---:|---:|---:|---:|---:|']
for m in ['none']+models:
    ident=f"{100*avg(hits[m,d]['top1'] for d in sets):.2f}" if m in covered else '—'
    rows=[v for (a,d,s),v in metrics.items() if m==a]
    vals=[f'{100*avg(r[k] for r in rows):.2f}' if m in complete else '—' for k in ('LNK','CT','TF')]
    lines.append('| '+' | '.join([name[m],ident,str(len(rows))+'/64']+vals)+' |')
lines+=['','## 跨帧匹配对照','',
        f'{n:,} 次有效查询。均匀随机选择的期望为 {100*chance:.2f}%，最近质心为 {100*control:.2f}%，原始像素余弦为 {100*pix:.2f}%。候选对象由标注给出。匹配正确率不计入追踪排名。','',
        '| 评测集 | 有效查询 | 随机期望 (%) | 最近质心 (%) | 原始像素 (%) |','|---|---:|---:|---:|---:|']
for d in sets:
    r=hits['centroid',d]
    lines.append(f"| {d} | {r['n']} | {100*r['chance']:.2f} | {100*r['top1']:.2f} | {100*hits['pixels',d]['top1']:.2f} |")
lines+=['','[逐集匹配数据](data/cell_identity.csv) · [逐种子关联数据](data/cell_linking.csv) · [实验说明](README.md)']
(out/'STATUS.tmp').write_text('\n'.join(lines)+'\n')
(out/'STATUS.tmp').replace(out/'STATUS.md')
print(lines[2],lines[4],flush=True)
if held:(work/'HALTED').touch()
if len(covered)==12 and (not (work/'PLOT_WITH_FINAL').exists() or len(complete)==13):
    import subprocess,sys
    subprocess.run([sys.executable,str(Path(__file__).with_name('diagnostic.py'))],check=True)
    (work/'PLOT_WITH_FINAL').touch()
if len(complete)==13 and len(covered)==12:
    paired=[]
    for baseline in ['none','official']+[n for n in models if n not in ('ck26383','official')]:
        for k in ['LNK','CT','TF']:
            delta=[100*avg(metrics[bio,d,s][k]-metrics[baseline,d,s][k] for s in range(8)) for d in sets]
            for d,v in zip(sets,delta):
                paired.append(dict(comparator=baseline,metric=k,dataset=d,diff_pp=v))
            paired.append(dict(comparator=baseline,metric=k,dataset='macro',diff_pp=avg(delta)))
    save('paired_linking.csv',paired)
    (work/'COMPLETE').touch()
