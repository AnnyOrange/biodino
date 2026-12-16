#!/usr/bin/env python3
"""Pull instseg_official_20261201 results (JSON only) from both suxin mirrors and build the table.
Output: outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/fm18_idtongji/instseg_official_20261201/"""
import json,subprocess,statistics as st
from collections import defaultdict
from pathlib import Path
ROOT=Path('/mnt/huawei_deepcad/dinov3')
RES=ROOT/'outputs/02_eval_runs/unified_paper/results'
OUT=ROOT/'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/fm18_idtongji/instseg_official_20261201'
SOURCES=[f'suxin-8H100-1:/data_2/suxin/runs/{m}/hd/dinov3/outputs/02_eval_runs/unified_paper/results/' for m in ['fm_uni_layerscale_rerun_20261106','hplus_fmid_20261109']]+\
        ['5090-lyx-xr:/data/xuzijing/instseg_fm_lyx_20261201/hd/dinov3/outputs/02_eval_runs/unified_paper/results/']  # lyx: MUSK/Virchow/CHIEF/GPFM/DeepCellMorpho share
NAMES={'gigapath':'GigaPath','chief':'CHIEF','musk':'MUSK','uni':'UNI','virchow':'Virchow','cytoself':'Cytoself',
       'deepcellmorpho':'DeepCellMorpho','gpfm':'GPFM','dinov3_official_7b_fp8off_ck0':'DINOv3-7B','hoptimus0':'H-optimus-0',
       'genbio_pathfm':'GenBio-PathFM','biodino_20tb_lw5_best':'BioDINO-20TB-L','biodino_hplus_zxr_E4880_mt3_lw5weights_ck21471':'BioDINO-H+ E4880'}
# dataset -> (cells, headline metric, extra official metrics)
HEAD={'cellpose':(['cellpose'],'CellposeStyleAP50',['CellposeStyleAP']),
      'tissuenet':(['tissuenet'],'F1@0.5',[]),
      'livecell':(['livecell'],'COCO_mask_AP',['COCO_mask_AP50']),
      'monuseg':(['monuseg'],'AJI',['bPQ']),
      'pannuke':(['pannuke_f1','pannuke_f2','pannuke_f3'],'mPQ_pannuke_official',['bPQ']),
      'conic':(['conic'],'mPQ+',['R2_counts_multiclass']),
      'multimodal_cellseg':(['multimodal_cellseg'],'F1@0.5',['F1@0.5_median'])}

def pull():
    for src in SOURCES:
        subprocess.run(['rsync','-a','--timeout=120','--exclude=*_smoke/','--include=*/','--include=instseg_official/**/component_result.json',
                        '--include=instseg_official/**/invocation.json','--exclude=*','--prune-empty-dirs',src,str(RES)+'/'],check=False)

def main():
    pull();OUT.mkdir(parents=True,exist_ok=True)
    rows=[];val=defaultdict(dict)  # (model,cell,metric)->{seed:v}
    for m in NAMES:
        for f in sorted((RES/m/'instseg_official').glob('*/seed[0-4]/component_result.json')):
            d=json.loads(f.read_text());cell=d['cell'];s=d['seed']
            for k,v in d['metrics'].items():
                if isinstance(v,(int,float)):
                    rows.append(dict(model=m,cell=cell,seed=s,metric=k,value=v));val[(m,cell,k)][s]=v
    import csv
    with open(OUT/'instseg_official_long.csv','w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=['model','cell','seed','metric','value']);w.writeheader();w.writerows(rows)
    def agg(m,ds,metric):
        cells,_,_=HEAD[ds];seeds=None;per=[]
        for c in cells:
            d=val.get((m,c,metric),{})
            if not d:return None
            per.append(d);seeds=set(d) if seeds is None else seeds&set(d)
        if not seeds:return None
        vals=[st.mean(p[s] for p in per)*100 for s in sorted(seeds)]  # PanNuke: mean of 3 rotations per seed
        return st.mean(vals),(st.stdev(vals) if len(vals)>1 else 0.0),len(vals)
    L=['# 7 个分割数据集的官方实例分割（2026-12-01，suxin）','',
       '冻结骨干 + DINOHoVerNet 实例头（与 BBBC038 官方任务相同），每个模型固定训练 4150 步、取最后一步，不用验证集或测试集做选择。'
       '各数据集在官方训练集上训练、官方测试集上测试；PanNuke 三个官方轮换取均值。数值 ×100；均值 ± SD 取自所列 seed 数（n）。','',
       '与官方挑战的差异：①所有模型同一冻结头、固定预算，不是参赛方的完整训练管线，绝对分数低于排行榜；②CoNIC 挑战测试集标签不公开，测试用官方 baseline fold-0 开发留出集（1018）；'
       '③Multimodal CellSeg 用作者公开的 52 张测试图，不是隐藏的最终榜；④TissueNet 为细胞核目标（与 FM-ID 一致），F1 用 IoU≥0.5 一对一匹配，不是 deepcell-toolbox 的分裂/合并判别；'
       '⑤LIVECell 的 COCO 评分用由官方多边形栅格化的真值（重叠被压平），预测得分取实例内平均前景概率；⑥Cellpose 只用官方 cyto 训练 540 / 测试 68。','']
    table={}
    for ds,(cells,head,extra) in HEAD.items():
        L+=[f'## {ds}（主指标 {head}）','','| 排名 | 模型 | '+head+' | n | '+' | '.join(extra)+' |','|---|---|---|---|'+'---|'*len(extra)]
        r=[(m,agg(m,ds,head)) for m in NAMES];r=[x for x in r if x[1]];r.sort(key=lambda x:-x[1][0])
        for i,(m,(mu,sd,n)) in enumerate(r,1):
            ex=[agg(m,ds,e) for e in extra];table[(m,ds)]=mu
            L.append(f'| {i} | {NAMES[m]} | {mu:.2f} ± {sd:.2f} | {n} | '+' | '.join(f'{e[0]:.2f}' if e else '—' for e in ex)+' |')
        L.append('')
    # average rank over datasets complete for all models
    dss=[ds for ds in HEAD if all((m,ds) in table for m in NAMES)]
    if dss:
        rank=defaultdict(list)
        for ds in dss:
            for i,m in enumerate(sorted(NAMES,key=lambda m:-table[(m,ds)]),1):rank[m].append(i)
        L+=[f'## 平均排名（{len(dss)} 个全部模型都有结果的数据集：{", ".join(dss)}）','','| 模型 | 平均排名 | 主指标均值 |','|---|---|---|']
        for m in sorted(NAMES,key=lambda m:st.mean(rank[m])):
            L.append(f'| {NAMES[m]} | {st.mean(rank[m]):.2f} | {st.mean(table[(m,ds)] for ds in dss):.2f} |')
    (OUT/'INSTSEG_OFFICIAL.md').write_text('\n'.join(L)+'\n')
    print('\n'.join(L))
if __name__=='__main__':main()
