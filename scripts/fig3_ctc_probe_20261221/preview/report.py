"""Audit interim measurements against each reference run. Does not write any primary figures or scores."""
import csv
import json
import os
import sys
from pathlib import Path
from statistics import mean,stdev

import numpy as np

work=Path(os.environ['WORK'])
sys.path.insert(0,str(work/'code'))
from design import sets,models,sha

cache=work/'preview'
out=Path('plot/fig3/tracking_20261221/preview_20261222')
out.mkdir(parents=True,exist_ok=True)
external=models[:-1]
assert len(external)==11 and models[-1]=='ck26383'
steps=['ck24575','ck25599']
latest=steps[-1]
expected={'ck24575':'72bba79a2099813d2651d912d4da38bec3207790765735fc5ed73ad0daf0ded3',
          'ck25599':'37c0a43d769e1fa9e93a7a1243fdd43751bdb82b1d5e208507eaa439f73a1171'}
names={'centroid':'最近质心','pixels':'像素余弦','none':'不加 FM',**{k:f'E4880 {k}' for k in steps}}
with open('plot/fig3/fig3_20261215/data/models.csv',encoding='utf-8-sig') as f:
    for k,r in zip(external,list(csv.DictReader(f))[:-1],strict=True):
        assert r['model']==('dinov3_official_7b_fp8off_ck0' if k=='official' else k)
        names[k]=r['name']

def read(p):
    return json.loads(p.read_text())

def save(fn,rows):
    p=out/fn
    with p.with_suffix('.tmp').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    p.with_suffix('.tmp').replace(p)

def text(fn,body):
    p=out/fn
    p.with_suffix('.tmp').write_text(body+'\n')
    p.with_suffix('.tmp').replace(p)

def source(m):
    if m in steps:
        return cache/m
    return work if (work/'scores'/m).exists() else work/'remote'

def verify_snapshot(m):
    root=source(m)
    info=read(root/'manifest.json')
    r=info['receipt']
    assert info['model']==m and info['bs']==16 and not info['formal']
    assert r['sha256']==expected[m] and r['tensor_roundtrip_exact'] and not r['optimizer_included']
    assert r['source_iteration']=='training_'+m[2:] and '/e4880/eval/' in r['source']
    assert info['preview_sha']==sha(root/'preview.py')
    assert info['config']=='530a08f5fc84a3e2ec12536eb5d72cef164d2eefe6ec423c48093d67fa26b6ee'
    for key,val in info['code'].items():
        assert val==sha(root/'code'/key)
        if key not in ('embed_cells.py','design.py','preview_dispatch.py','preview_track.sh'):
            assert sha(work/'code'/key)==val,key
    expected_code=(work/'code/embed_cells.py').read_text().replace("'ck26383'",repr(m))
    if m=='ck24575':
        expected_code=expected_code.replace("for seq in ('01','02'):","for seq in ('01',):")
    assert expected_code==(root/'code/embed_cells.py').read_text()
    assert (root/'code/design.py').read_text()==(work/'code/design.py').read_text()+f"\nmodels = ['{m}']\n"
    return info

manifests={m:verify_snapshot(m) for m in steps if (source(m)/'manifest.json').exists()}
controls=['pixels','centroid']
hits={}
for d in sets:
    for m in ['official']+[i for i in external if i!='official']+controls+steps:
        p=source(m)/'scores'/m/(d+'.json')
        if not p.exists() and m in steps:
            continue
        r=read(p)
        assert r['dataset']==d and r['model']==m and r['sequence']=='01'
        assert r['protocol']==sha(work/'code/PROTOCOL.md') and r['scoring_sha']==sha(work/'code/match.py')
        with np.load(p.with_suffix('.npz')) as t:
            q,h=t['query'],t['hit']
        assert len(q)==len(h)==r['n'] and abs(float(h.mean())-r['top1'])<1e-12
        assert np.all((0<=h)&(h<=1)) and len(set(q))==len(q)
        if m=='official':
            ref,indices=r,q
        assert np.array_equal(q,indices)
        for key in ['query_sha','pixel_sha','n','n_available','tracks','chance']:
            assert r[key]==ref[key],(d,m,key)
        if m in steps:
            md=manifests[m]['files'][d+'_01.npz']
            assert md['digest']==r['pixel_sha'] and md['limits'][0]==0
            assert all(v%16==0 for v in md['limits'][:-1])
            assert all(a<b for a,b in zip(md['limits'],md['limits'][1:]))
            with np.load(work/'inputs'/(d+'_01.npz')) as t:
                assert t['ptr'][-1]==md['limits'][-1] and str(t['digest'])==md['digest']
        hits[m,d]=r
n=sum(hits['official',d]['n'] for d in sets)
assert n==95559
eligible=[m for m in steps if all((m,d) in hits for d in sets)]
if not eligible:
    print('Incomplete',[(m,sum((m,d) in hits for d in sets)) for m in steps])
    sys.exit()
values={m:[100*hits[m,d]['top1'] for d in sets] for m in eligible+external+controls}
macro={m:mean(v) for m,v in values.items()}
leader=max(external,key=macro.get)
reference=sorted(external,key=macro.get,reverse=True)
diffs=[]
for m in eligible:
    for k in external+controls+([steps[0]] if m==latest and steps[0] in eligible else []):
        delta=np.subtract(values[m],values[k])
        loo=[(sum(delta)-v)/7 for v in delta]
        diffs.append(dict(model=m,reference=k,delta_pp=mean(delta),wins=sum(delta>0),ties=sum(delta==0),
                          losses=sum(delta<0),min_drop_one_pp=min(loo),max_drop_one_pp=max(loo)))
save('identity_differences.csv',diffs)
save('identity_by_dataset.csv',[dict(dataset=d,n=hits['official',d]['n'],chance=100*hits['official',d]['chance'],
        **{m:v[i] for m,v in values.items()}) for i,d in enumerate(sets)])
save('identity_macro.csv',[dict(model=m,name=names[m],top1_percent=macro[m]) for m in eligible+reference+controls])
text('provenance.json',json.dumps({m:manifests[m] for m in eligible},indent=2))
lines=['# BioPano E4880 在 CTC 上的中途评测','',
       '本页只用于查看蒸馏进度。两个中途权重分别来自第 3,072 和 4,096 个蒸馏更新。Fig. 3 正式评测仍使用预先指定的自训 ck26383。','',
       '## 跨帧身份匹配','',
       '8 个真实二维 CTC 数据集各占 1/8。使用序列 01 中的标注定位细胞，冻结编码器，在下一帧的全部候选中按裁剪图像特征的余弦相似度匹配。仅评价身份持续且至少有两个候选的查询，平分并列第一的得分。所有模型的 95,559 条查询、输入图像摘要和评分代码一致。','',
       '| 模型 | 八集 Top-1 (%) | 高于官方 7B 的数据集 | 高于 '+names[leader]+' 的数据集 |',
       '|---|---:|---:|---:|']
for m in eligible+reference+controls:
    wins=lambda k: str(sum(x>y for x,y in zip(values[m],values[k])))+'/8' if m!=k else '—'
    lines.append(f'| {names[m]} | {macro[m]:.2f} | {wins("official")} | {wins(leader)} |')
focus=eligible+['official',leader,'pixels','centroid']
lines+=['','| 数据集 | 查询数 | '+' | '.join(names[m] for m in focus)+' |','|---|---:|'+'---:|'*len(focus)]
for i,d in enumerate(sets):
    lines.append(f"| {d} | {hits['official',d]['n']:,} | "+' | '.join(f'{values[m][i]:.2f}' for m in focus)+' |')
lines+=['',f"随机期望为 {100*mean(hits['official',d]['chance'] for d in sets):.2f}%。最近质心使用位置，FM 相似度只用图像特征，裁剪中仍可能有背景线索。Top-1 不评价完整轨迹、分裂和检测。",'',
        '[逐集 Top-1](identity_by_dataset.csv) · [模型均值](identity_macro.csv) · [逐一移除一个数据集的敏感性](identity_differences.csv) · [权重与输入核验](provenance.json)']
if all((source(m)/'replay.json').exists() for m in eligible):
    for m in eligible:
        repeat=read(source(m)/'replay.json')
        assert len(repeat)==8 and sum(t['queries'] for t in repeat.values())==n
        assert not any(t['tied_queries'] for t in repeat.values())
    lines+=['','独立复核时反转每一帧的候选顺序，用原始身份编号重新构造有效匹配。两个检查点各 95,559 条查询的得分都与首次计算逐条一致，没有并列第一。']
if latest in eligible:
    best=[max(external,key=lambda m:values[m][i]) for i in range(8)]
    margins=[v-values[m][i] for i,(m,v) in enumerate(zip(best,values[latest]))]
    idx=int(np.argmin(margins))
    lines+=['',f'ck25599 在 {sum(x>0 for x in margins)}/8 个数据集高于各自表现最好的外部 FM。最小差距出现在 {sets[idx]}，比 {names[best[idx]]} 高 {margins[idx]:.3f} 个百分点。逐一去掉任意一个数据集后，相对 {names[leader]} 的七集平均优势最小为 {min((sum(np.subtract(values[latest],values[leader]))-x)/7 for x in np.subtract(values[latest],values[leader])):.2f} 个百分点。']
print({m:round(macro[m],4) for m in focus})

# Validate each audited result before calculating a paired, complete-only trajectory readout.
metrics=['LNK','CT','TF']
seeds=range(8)
P=source(latest)
verified=list((P/'pilot').glob('*/ck25599/*/audit.ok'))
count=sum(p.with_name('result.json').is_file() for p in verified)
lines+=['','## 统一 Trackastra 的细胞关联','']
print(f'ck25599 paired linking {count}/64')
if count!=64:
    lines.append(f'ck25599 已收到 {count}/64 份独立复核结果。齐备前不计算均值。ck24575 仅测跨帧身份匹配。')
else:
    assert latest in eligible and (P/'DONE').exists()
    plan=read(P/'jobs.json')
    assert sorted(plan['todo'])==sorted([[d,latest,str(s)] for d in sets for s in seeds])
    locks=read(work/'remote/jobs.json')['locked']
    for fn,val in locks.items():
        if fn not in ('code/design.py','code/embed_cells.py'):
            assert plan['locked'][fn]==val,fn
    for fn in ['design.py','embed_cells.py']:
        assert plan['locked']['code/'+fn]==manifests[latest]['code'][fn]
    sha_pilot=next(v for k,v in locks.items() if k.endswith('/pilot.py'))
    arms=['none']+external+[latest]
    raw={}
    for d in sets:
        for s in seeds:
            for m in arms:
                root=P if m==latest else work/'remote'
                path=root/'pilot'/d/m/str(s)
                assert (path/'audit.ok').read_text().strip()=='recomputed with py-ctcmetrics'
                rec=read(path/'result.json')
                assert (rec['dataset'],rec['arm'],rec['seed'])==(d,m,s)
                assert rec['train']=='02' and rec['evaluate']=='01'
                assert rec['updates']==1024 and rec['batch']==8 and rec['pilot_sha']==sha_pilot
                assert all(0<=rec[k]<=1 for k in metrics)
                if m=='none':
                    control=rec
                else:
                    assert rec['wrapper_sha']==locks['code/trajectory.py']
                    assert rec['metadata']['protocol']==locks['code/PROTOCOL.md']
                    assert rec['metadata']['loader']==locks['code/encoder.py']
                    assert rec['metadata']['extract']==(plan['locked'] if m==latest else locks)['code/embed_cells.py']
                    assert rec['metadata']['data_sha']==control['metadata']['data_sha']
                    for key in ('n_ref_edges','n_ref_tracks','n_objects','paired_draws','model'):
                        assert rec[key]==control[key],(m,d,s,key)
                raw[m,d,s]=rec
    keys=['dataset','arm','seed',*metrics,'ED','EA','EC','n_ref_edges','n_pred_edges','n_ref_tracks','n_pred_tracks','n_objects','paired_draws']
    save('linking_seeds.csv',[{k:r[k] for k in keys} for r in raw.values()])
    avg={(m,d,k):100*mean(raw[m,d,s][k] for s in seeds) for m in arms for d in sets for k in metrics}
    def by_seed(m,k):
        return [100*mean(raw[m,d,s][k] for d in sets) for s in seeds]
    score={(m,k):mean(by_seed(m,k)) for m in arms for k in metrics}
    link_order=sorted(external,key=lambda m:score[m,'LNK'],reverse=True)
    save('linking_by_dataset.csv',[dict(model=m,dataset=d,**{k:avg[m,d,k] for k in metrics}) for m in arms for d in sets])
    save('linking_macro.csv',[dict(model=m,name=names[m],**{k:score[m,k] for k in metrics},
                                   **{k+'_seed_sd':stdev(by_seed(m,k)) for k in metrics}) for m in [latest,'none']+link_order])
    deltas=[]
    for m in ['none']+external:
        for k in metrics:
            delta=[avg[latest,d,k]-avg[m,d,k] for d in sets]
            loo=[(sum(delta)-v)/7 for v in delta]
            seed_delta=[a-b for a,b in zip(by_seed(latest,k),by_seed(m,k))]
            deltas.append(dict(comparator=m,metric=k,delta_pp=mean(delta),positive_datasets=sum(x>0 for x in delta),
                                positive_seeds=sum(x>0 for x in seed_delta),paired_seed_sd=stdev(seed_delta),
                                min_drop_one_pp=min(loo),max_drop_one_pp=max(loo)))
    save('linking_differences.csv',deltas)
    lines+=['固定标注候选，在各数据集序列 02 训练，在 01 评估。各 FM 使用同一 Trackastra 架构，将冻结表征线性投影为七维后加到原有特征上。每个模型配对 8 个种子，每个种子训练 1,024 步，采用末步。无 FM 对照沿用候选的位置和形态。LNK 衡量连接，CT 衡量完整轨迹，TF 衡量轨迹中正确追踪的片段。三项均乘以 100。','',
            '| 特征 | LNK | CT | TF |','|---|---:|---:|---:|']
    for m in [latest,'none']+link_order:
        lines.append(f'| {names[m]} | '+' | '.join(f'{score[m,k]:.3f}' for k in metrics)+' |')
    lines+=['','| 数据集 | ck25599 LNK | 不加 FM | 官方 7B | 较不加 FM 变化（百分点） |','|---|---:|---:|---:|---:|']
    for d in sets:
        vals=[avg[m,d,'LNK'] for m in (latest,'none','official')]
        lines.append(f'| {d} | '+' | '.join(f'{x:.3f}' for x in vals)+f' | {vals[0]-vals[1]:+.3f} |')
    lines+=['','所有轨迹均由独立评分代码从预测边重建并核对。各集只有一个评估视频，种子间波动只反映优化过程。两个读出不合并为一个追踪分数。','',
            '[逐种子数据](linking_seeds.csv) · [逐集均值](linking_by_dataset.csv) · [总体均值与种子标准差](linking_macro.csv) · [配对差值](linking_differences.csv)']
    ranks={k:1+sum(score[m,k]>score[latest,k] for m in external) for k in metrics}
    nofm=next(r for r in deltas if r['metric']=='LNK' and r['comparator']=='none')
    lines[4:4]=['## 如何解读','',
                f"ck25599 的身份匹配 Top-1 为 {macro[latest]:.2f}%，高于 11 个外部 FM。用同一跟踪器比较时，LNK、CT 和 TF 在 12 个 FM 中分别排第 {ranks['LNK']}、{ranks['CT']} 和 {ranks['TF']}。不把 ck24575 或无 FM 对照计入 12 个模型。",
                '',f"相对不加 FM，ck25599 的平均 LNK 变化为 {nofm['delta_pp']:+.2f} 个百分点。8 个配对种子中有 {nofm['positive_seeds']} 个种子提升，8 个数据集中有 {nofm['positive_datasets']} 个数据集提升。逐一排除单个数据集后，变化范围为 {nofm['min_drop_one_pp']:+.2f} 至 {nofm['max_drop_one_pp']:+.2f} 个百分点。",'',
                '图中可以将跨帧细胞身份匹配作为冻结表征的评估，并列出最近质心对照。当前结果不支持完整追踪领先的结论。','']
    print('LNK CT TF',[(m,[round(score[m,k],4) for k in metrics]) for m in [latest,'none','official',link_order[0]]])
lines+=['','[预览图 PDF](interim.pdf) · [预览图 PNG](interim.png)']
text('README.md','\n'.join(lines))
