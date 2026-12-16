#!/usr/bin/env python3
"""Pull global_extra results (JSON only) from suxin mirrors + hxw and build the MHIST/BreakHis/SICAPv2 table
(FM26 + BioDINO-L + BioDINO-H+). Output: fm18_idtongji/extra_pathology_cls_20261202/."""
import csv, json, subprocess
from pathlib import Path
ROOT = Path('/mnt/huawei_deepcad/dinov3')
RES = ROOT / 'outputs/02_eval_runs/unified_paper/results'
OUT = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/fm18_idtongji/extra_pathology_cls_20261202'
SOURCES = ['suxin-8H100-1:/data_2/suxin/runs/fm_uni_layerscale_rerun_20261106/hd/dinov3/outputs/02_eval_runs/unified_paper/results/',
           'suxin-8H100-1:/data_2/suxin/runs/hplus_fmid_20261109/hd/dinov3/outputs/02_eval_runs/unified_paper/results/',
           '5090-hxw-xzj:/data/xzj/extra_cls_20261201/hd/dinov3/outputs/02_eval_runs/unified_paper/results/']
FM26 = json.loads((ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/fm18_idtongji/fm18_nature6_dinov3_20261126/fm26_models.json').read_text())['models']
MODELS = FM26 + ['biodino_20tb_lw5_best', 'biodino_hplus_zxr_E4880_mt3_lw5weights_ck21471']
NAME = {'biodino_20tb_lw5_best': 'BioDINO-20TB-L', 'biodino_hplus_zxr_E4880_mt3_lw5weights_ck21471': 'BioDINO-H+ E4880',
        'dinov3_official_7b_fp8off_ck0': 'DINOv3-7B（官方）'}
DS = {'mhist': ('MHIST（结直肠息肉 HP/SSA，官方划分 2175/977）', ['balanced_accuracy', 'auc', 'macro_f1']),
      'breakhis': ('BreakHis（乳腺 8 亚型；无官方划分，自定患者互斥 5441/2468，非官方）', ['balanced_accuracy', 'macro_f1', 'accuracy']),
      'sicapv2': ('SICAPv2（前列腺 NC/G3/G4/G5，官方划分 9959/2122）', ['balanced_accuracy', 'kappa_quadratic', 'macro_f1'])}


def main():
    for s in SOURCES:
        subprocess.run(['rsync', '-a', '--timeout=120', '--include=*/', '--include=global_extra/*/component_result.json',
                        '--exclude=*', '--prune-empty-dirs', s, str(RES) + '/'], check=False)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, md = [], ['# 新增病理分类数据集：MHIST / BreakHis / SICAPv2（2026-12-02）', '',
                    'FM-ID 全局分类同一协议：冻结特征（224，CLS + patch 均值）+ 类别平衡逻辑回归，一次拟合（确定性，无 seed）。数值 ×100。'
                    '每张图按清单 SHA256 核对；suxin 与 hxw 用同一份清单。', '']
    for ds, (title, metrics) in DS.items():
        table = []
        for m in MODELS:
            f = RES / m / 'global_extra' / ds / 'component_result.json'
            if not f.exists():
                table.append((m, None)); continue
            d = json.loads(f.read_text())
            table.append((m, d['metrics']))
            rows.append(dict(model=m, display=NAME.get(m, m), dataset=ds, host=d.get('host', ''), **{k: d['metrics'].get(k) for k in ('balanced_accuracy', 'accuracy', 'macro_f1', 'auc', 'kappa_quadratic')}))
        done = sorted([t for t in table if t[1]], key=lambda t: -t[1][metrics[0]])
        md += [f'## {title}', '', '| 名次 | 模型 | ' + ' | '.join(metrics) + ' |', '|---|---|' + '---|' * len(metrics)]
        for i, (m, mt) in enumerate(done, 1):
            name = NAME.get(m, m)
            if m.startswith('biodino'):
                name = f'**{name}**'
            md.append(f'| {i} | {name} | ' + ' | '.join(f'{100 * mt[k]:.2f}' if mt.get(k) is not None else '—' for k in metrics) + ' |')
        cancelled = {('breakhis', 'dinov3_official_7b_fp8off_ck0')}  # user 2026-12-02: cancelled, not run
        if any((ds, m) in cancelled for m, mt in table if mt is None):
            md.append('\nDINOv3-7B（官方）：按用户 2026-12-02 要求取消，未跑。')
        missing = [NAME.get(m, m) for m, mt in table if mt is None and (ds, m) not in cancelled]
        if missing:
            md.append(f'\n未出：{", ".join(missing)}')
        md.append('')
    with open(OUT / 'extra_pathology_cls_long.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    (OUT / 'EXTRA_PATHOLOGY_CLS.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
