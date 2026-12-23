"""Summarize the six held-out datasets using equal weights and complete pairs."""
from pathlib import Path
import csv, json, statistics as st, hashlib
root=Path('outputs/02_eval_runs/fig3_trackastra_20261221/results')
out=Path('outputs/00_reports/biopano_ctc_scope_20261221')
design=json.loads((root/'extended/plan.json').read_text())
assert design['pilot_plan_sha']==hashlib.sha256((root/'pilot_plan.json').read_bytes()).hexdigest()
pilot=json.loads((root/'pilot_plan.json').read_text())
idx={tuple(row) for row in design['jobs']}
ds=list(dict.fromkeys(d for d,a,s in design['jobs']))
arms=list(dict.fromkeys(a for d,a,s in design['jobs']))
assert len(idx)==144 and len(ds)==6 and arms==['none','official','ck26383']
scores={}
stats=json.loads((root/'extended/status.json').read_text())
for p in (root/'extended/pilot').glob('*/*/*/result.json'):
    r=json.loads(p.read_text())
    key=(r['dataset'],r['arm'],str(r['seed']))
    assert key in idx and tuple(p.parts[-4:-1])==key
    assert r['pilot_sha']==pilot['sources']['code/pilot.py'] and r['train']=='02' and r['evaluate']=='01'
    assert all(0<=r[k]<=1 for k in ('LNK','CT','TF'))
    r['audited']=p.with_name('audit.ok').exists()
    scores[key]=r
for d in ds:
    for s in map(str,range(8)):
        group=[scores[d,a,s] for a in arms if (d,a,s) in scores]
        assert len({r['paired_draws'] for r in group})<=1
        assert len({r['metadata']['data_sha'] for r in group})<=1
with (out/'trackastra_extension_seeds.csv').open('w',encoding='utf-8-sig',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=['dataset','arm','seed','LNK','CT','TF','ED','EA','EC','n_ref_edges','n_pred_edges',
        'n_objects','n_ref_tracks','n_pred_tracks','paired_draws','pilot_sha','audited'],extrasaction='ignore')
    w.writeheader()
    w.writerows(scores[k] for k in sorted(scores))
stage={'waiting for ck26383':'等待 E4880 终点权重和 HeLa 复核','waiting for data':'等待特征校验','waiting for HeLa':'等待 HeLa 首轮复核','running':'提取特征或训练中','auditing':'图重建复核中',
       'held':'已暂停，请核对日志','halted':'已停止，请核对日志','complete':'已完成'}[stats['stage']]
lines=['# 固定 Trackastra 的六数据集扩展','',
f"已出 {len(scores)}/144 项，已复核 {sum(x['audited'] for x in scores.values())} 项。{stage}。队列更新时间为 {stats['updated'][:19].replace('T',' ')} UTC。",'',
'扩展沿用 [HeLa 方案](TRACKASTRA.md)，每个数据集 02 训练，01 评估。主指标 LNK，补充 CT、TF。每个数据集做 3 组 × 8 个配对种子。各行只计三组均完成的种子，总分要求同一个种子覆盖全部六个数据集。每个数据集等权，分数乘以 100。','',
'| 数据集 | 完整种子数 | 无 FM | DINOv3-7B | E4880 ck26383 |',
'|---|---:|---:|---:|---:|']
for group in [[d] for d in ds]+[ds]:
    seeds=[s for s in map(str,range(8)) if all((d,a,s) in scores for d in group for a in arms)]
    values=[f"{100*st.mean(scores[d,a,s]['LNK'] for d in group for s in seeds):.3f}" if seeds else '—' for a in arms]
    lines.append('| '+' | '.join([group[0] if len(group)==1 else '全部六集',str(len(seeds))]+values)+' |')
lines+=['','[逐种子 LNK、CT、TF 及错误数](trackastra_extension_seeds.csv) · [原始端到端 CTC](CTC_folds_seed0.pdf)','',
        '这六个数据集是对 HeLa 的扩展。统一 Trackastra 的结果只比较这里列出的模型，不能作为 Fig. 3 全部 12 个模型的排名。']
tmp=out/'TRACKASTRA_EXTENSION.tmp'
tmp.write_text('\n'.join(lines)+'\n')
tmp.replace(out/'TRACKASTRA_EXTENSION.md')
print(lines[2])
