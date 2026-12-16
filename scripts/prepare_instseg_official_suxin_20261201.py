#!/usr/bin/env python3
"""Build the suxin campaign instseg_official_20261201 (user 2026-12-01: official instance segmentation
for the 7 FM-ID segmentation datasets, 13 models). Run on suxin (outside bwrap); writes jobs into both mirrors.
Seed0 for every model/cell first, then seeds 1-4 (FM-ID 5-seed scope)."""
import json,time
from pathlib import Path
CELLS=['multimodal_cellseg','livecell','tissuenet','conic','pannuke_f1','pannuke_f2','pannuke_f3','cellpose','monuseg']
MIRRORS={
 'fm_uni_layerscale_rerun_20261106':['hoptimus0','genbio_pathfm','gigapath','uni','virchow','musk','gpfm','chief','cytoself','deepcellmorpho','biodino_20tb_lw5_best'],
 'hplus_fmid_20261109':['dinov3_official_7b_fp8off_ck0','biodino_hplus_zxr_E4880_mt3_lw5weights_ck21471'],
}
PEAK={'dinov3_official_7b_fp8off_ck0':34000,'biodino_hplus_zxr_E4880_mt3_lw5weights_ck21471':16000,'genbio_pathfm':14000,
      'virchow':12000,'musk':12000,'gpfm':12000,'gigapath':12000,'hoptimus0':12000}
for mirror,models in MIRRORS.items():
    hd=Path('/data_2/suxin/runs')/mirror/'hd/dinov3'
    cfg={m['model'] for m in json.loads((hd/'outputs/02_eval_runs/unified_paper/config.json').read_text())['models']}
    missing=[m for m in models if m not in cfg];assert not missing,(mirror,missing)
    camp=hd/'outputs/02_eval_runs/instseg_official_20261201';camp.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for seed in range(5):
        for ci,cell in enumerate(CELLS):
            for mi,m in enumerate(models):
                jobs.append(dict(key=f'{m}__instseg_official__{cell}__seed{seed}',family='instseg_official',task='instance_segmentation',
                    dataset=cell,seed=seed,model=m,entrypoint='run_unified_paper_instseg_official.py',
                    args=['--model',m,'--cell',cell,'--seed',str(seed)],requires=[],
                    result=f'/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/unified_paper/results/{m}/instseg_official/{cell}/seed{seed}/component_result.json',
                    expected_peak_mib=PEAK.get(m,9000),sort=[seed,ci,mi]))
    (camp/'jobs.json').write_text(json.dumps(dict(created=time.strftime('%F %T'),reason='official instance segmentation, 7 FM-ID datasets (user 2026-12-01)',jobs=jobs),indent=1)+'\n')
    caps=camp/'caps.json'
    if not caps.exists():
        caps.write_text(json.dumps({'_slots':10,'_max_jobs':70,'_max_load_frac':0.85,'_max_cpu_util':0.9,'_threads':2,'_nice':15,'ctc':0},indent=1)+'\n')
    print(mirror,len(jobs))
