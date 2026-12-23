"""Summarize only balanced complete seeds. No model or training-step selection."""
import csv, hashlib, json, statistics as st
from pathlib import Path
root=Path('outputs/02_eval_runs/fig3_trackastra_20261221/results')
report=Path('outputs/00_reports/biopano_ctc_scope_20261221')
src=Path(__file__).resolve().parent
sets=['DIC-C2DH-HeLa','Fluo-N2DL-HeLa']
names={'none':'Trackastra','official':'DINOv3-7B','ck26383':'E4880 ck26383（自训）'}
plan=json.loads((root/'pilot_plan.json').read_text())
for k,v in plan['sources'].items():
    if k.startswith('code/'):
        assert hashlib.sha256((src/Path(k).name).read_bytes()).hexdigest()==v
scores={}
for p in sorted((root/'pilot').glob('*/*/*/result.json')):
    if p.parent.parent.name not in names:
        continue
    r=json.loads(p.read_text())
    d,a,s=r['dataset'],r['arm'],r['seed']
    assert p.parent==root/'pilot'/d/a/str(s) and d in sets and a in names
    assert r['train']=='02' and r['evaluate']=='01' and r['updates']==1024 and r['batch']==8
    assert r['pilot_sha']==plan['sources']['code/pilot.py']
    assert all(0<=r[k]<=1 for k in ('LNK','CT','TF'))
    assert r['n_ref_edges']=={'DIC-C2DH-HeLa':1100,'Fluo-N2DL-HeLa':8562}[d]
    r['audited']=p.with_name('audit.ok').exists()
    scores[d,a,s]=r
for d in sets:
    for seed in range(8):
        group=[x for (ds,_,s),x in scores.items() if ds==d and s==seed]
        for k in ('paired_draws','model','upstream','n_objects'):
            assert len({str(x[k]) for x in group})<=1,k
        assert len({x['metadata']['data_sha'] for x in group})<=1
for a in names:
    assert len({str(x['metadata']) for (d,arm,s),x in scores.items() if a==arm and d==sets[0]})<=1
arms=list(names)
seeds=[s for s in range(8) if all((d,a,s) in scores and scores[d,a,s]['audited'] for a in arms for d in sets)]
with (report/'trackastra_seeds.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=['dataset','arm','seed','LNK','CT','TF','ED','EA','EC','n_ref_edges','n_pred_edges',
        'n_objects','n_ref_tracks','n_pred_tracks','paired_draws','pilot_sha','audited'],extrasaction='ignore')
    w.writeheader()
    w.writerows(scores.values())

def show(xs):
    v=st.mean(xs)
    return f'{v:.3f} ± {st.stdev(xs):.3f}' if len(xs)>1 else f'{v:.3f}'

def vals(ds,a,k):
    return [100*st.mean(scores[d,a,s][k] for d in ds) for s in seeds]
def delta(ds,a,b,k='LNK'):
    return [x-y for x,y in zip(vals(ds,a,k),vals(ds,b,k))]
initial=sum(a!='ck26383' for d,a,s in scores)
audit=sum(x['audited'] for x in scores.values())
status=json.loads((root/'pilot_status.json').read_text())
items=['# 固定 Trackastra 的细胞关联实验','',
       f"两组对照已出 {initial}/32 项。自训蒸馏终点 E4880 ck26383 已出 {len(scores)-initial}/16 项。共 {audit}/{len(scores)} 项通过复核，已完成 {len(seeds)}/8 个完整配对种子。",
       '', '本地先导实验采用固定标注对象，按数据集分别用序列 02 训练、01 评估。8 个种子共用同一对视频，误差条只反映训练随机性。汇总表各指标均乘以 100，报告均值 ± 样本标准差。差值按未舍入的配对分数计算，单位为百分点。','']
if status['failed']:
    items.append('队列有异常，结果暂不完整。')
if not seeds:
    items+=['**暂不报告最终模型排名。** 仅统计无 FM、官方 DINOv3-7B 和自训 E4880 蒸馏终点的完整配对。正式结论等待所有种子复核。','']
if seeds:
    for ds in (sets,sets[:1],sets[1:]):
        items+=['## '+('两个数据集等权' if len(ds)>1 else ds[0]),'',
               '| 冻结特征 | LNK ↑ | CT ↑ | TF ↑ | ΔLNK 对无 FM | ΔLNK 对官方 7B |',
               '|---|---:|---:|---:|---:|---:|']
        for a in arms:
            cols=[names[a] if a!='none' else '无 FM']+[show(vals(ds,a,k)) for k in ('LNK','CT','TF')]+[
                show(delta(ds,a,b)) if b!=a else '—' for b in ('none','official')]
            items+=['| '+' | '.join(cols)+' |']
        items+=['']
    items+=['## 各种子对官方 7B 的差值','',
            '| 特征 | LNK 胜 / 平 / 负 | ΔLNK | ΔCT | ΔTF |',
            '|---|---:|---:|---:|---:|']
    for a in arms[2:]:
        x=delta(sets,a,'official')
        n=sum(t>1e-10 for t in x)
        m=sum(t< -1e-10 for t in x)
        items.append(f'| {names[a]} | {n} / {len(x)-m-n} / {m} | '+' | '.join(show(delta(sets,a,'official',k)) for k in ('LNK','CT','TF'))+' |')
items+=['','## 实验解释','',
'主要问题是在候选细胞完全一致时，加入冻结的模型特征能否提高跨帧连接质量。LNK 衡量边和分裂语义，CT 衡量完整轨迹，TF 衡量真值轨迹中最长的连续正确片段。LNK 很高时仍可能有多条轨迹中断。原版端到端 CTC 的 TRA 单列。','',
'沿用 [Dalinghaus 等的两组 HeLa 设置](https://openreview.net/attachment?id=4OLrHi9ROr&name=pdf) 与[作者代码](https://github.com/MIDL26-Short-Tracking/trackastra_y/tree/counterfactual)。逐帧按扫描顺序重编号，只在训练构造监督、按掩码对齐特征及评分时使用原始编号。所有组用同一 Trackastra，7 个基础特征和坐标。FM 组取冻结末层特征的掩码均值，经可训练线性层从 4096 维映射至 7 维，与基础特征相加。','',
'本项目固定每个种子 1,024 步，批量 8。仅评估末步。短预算、ViT 的原分辨率特征及双线性重采样均为本项目设置。推断只连相邻帧，DIC 的两条跨间隔母子边仍纳入分母。每个种子检查三组训练坐标序列指纹，并以 py-ctcmetrics 复核预测图。','',
'原图使用合作方 E4880 ck26383。此处等待自训 E4880 ck26383，二者来源不同。需核对权重身份后再考虑并入主图。','',
'[逐种子原始分数](trackastra_seeds.csv) · [原版 CTC 各折](CTC_folds_seed0.pdf) · [完整 Fig. 3 范围核对](FIG3_SCOPE_AUDIT.md) · [CTC 指标定义](https://celltrackingchallenge.net/evaluation-methodology/)']
dest=report/'TRACKASTRA.md'
dest.with_suffix('.tmp').write_text('\n'.join(items)+'\n')
dest.with_suffix('.tmp').replace(dest)
print(items[2])
