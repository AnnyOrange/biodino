#!/usr/bin/env python3
"""Fill the 2026-12-04 six-dataset scaling plot values with the 2026-12-04 collaborator delivery (ld094 pure-SSL E20).

Only cells that are empty in scaling_six_datasets_plot_values_20261204.csv are filled (asserted), so no existing value
changes.  The curve's 7B point stays `ld098 ck13311` as chosen in the 2026-12-04 report; this script only adds the
missing ld094 cells and recomputes the six-dataset means of every 7B column for the comparison table.
Writes scaling_six_datasets_plot_values_20261207.csv and SCALING_SIX_DATASETS_20261207.md (addendum).
"""
import csv
from pathlib import Path

R = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924')
T = R / 'target_orderings_20261112'
SRC = T / 'scaling_six_datasets_plot_values_20261204.csv'
NEW = R / 'collab_7b_fig2_ridge_20261204/collab_fig2_long.csv'
COLS = {'20TB 7B ld094 ck21503': 'ld094 ck21503', '20TB 7B ld094 ck31743': 'ld094 ck31743'}
SEG = {'cellpose': 'formal-static-v1', 'pannuke': 'three rotations mean'}

rows = list(csv.DictReader(open(SRC)))
fields = list(rows[0].keys())
new = {(r['point'], r['dataset'], r['split_or_fold']): float(r['value']) * 100
       for r in csv.DictReader(open(NEW)) if r['task'] == 'segmentation' and r['budget'] == '20'}
filled = []
for r in rows:
    if r['dataset'] in SEG:
        for col, point in COLS.items():
            assert r[col] == '', f'{r["dataset"]} {col} already has {r[col]!r}; refusing to overwrite'
            r[col] = f"{new[(point, r['dataset'], SEG[r['dataset']])]:.6f}"
            filled.append((r['dataset'], col, r[col]))
with open(T / 'scaling_six_datasets_plot_values_20261207.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)

seven = [c for c in fields if c.startswith('20TB 7B')]
H = '20TB H+ ck17567'
def mean(col):
    vals = [float(r[col]) for r in rows if r[col] != '']
    return sum(vals) / len(vals) if len(vals) == len(rows) else None
names = {r['dataset']: r['dataset'] for r in rows}
lines = ['# 六个数据集的规模与尺寸曲线：补入合作方 12-04 回传（2026-12-07）', '',
         '在 [12-04 版](SCALING_SIX_DATASETS_20261204.md) 的基础上，只把原来空着的 ld094 两个纯 SSL 点的独立 E20 分割补上，'
         '其余数值一个不变（脚本对每个被填的格子先断言为空）。数据来自合作方 2026-12-04 回传的 `component_result.json`，'
         '已与其 SUMMARY.md 逐项核对（[长表](../collab_7b_fig2_ridge_20261204/collab_fig2_long.csv)）。'
         '曲线中的 7B 仍为 12-04 选定的 `ld098 ck13311`，本次不因新数字改选。', '',
         '新填入的格子（×100）：', '']
for ds, col, v in filled:
    lines.append(f'- {ds} E20 · `{col}`：{float(v):.3f}')
lines += ['', '## 纯 SSL 7B Checkpoint 对比（六个数据集，分割为独立 E20）', '',
          '| 数据集 | H+ ck17567 | ' + ' | '.join(c.replace('20TB 7B ', '') for c in seven) + ' |',
          '|---|---:|' + '---:|' * len(seven)]
for r in rows:
    lines.append(f"| {r['dataset']} | {float(r[H]):.3f} | " + ' | '.join(f'{float(r[c]):.3f}' if r[c] else '—' for c in seven) + ' |')
hm = mean(H)
lines.append(f'| **六集均分** | {hm:.3f} | ' + ' | '.join(f'**{mean(c):.3f}**' if mean(c) is not None else '—' for c in seven) + ' |')
lines.append('| 相对 H+（pp） | — | ' + ' | '.join(f'{mean(c) - hm:+.3f}' if mean(c) is not None else '—' for c in seven) + ' |')
lines += ['', '四个纯 SSL 7B 点现在都有完整的六集结果。均分只用于描述；若据此改选曲线上的 7B 点，属于看过测试分数后的事后选择，需要在图注中说明。',
          '', f'[绘图 CSV（12-07）](scaling_six_datasets_plot_values_20261207.csv)', '']
(T / 'SCALING_SIX_DATASETS_20261207.md').write_text('\n'.join(lines))
print('\n'.join(lines))
