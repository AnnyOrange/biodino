#!/usr/bin/env python3
"""Uniform, score-blind informativeness filter: drop a dataset when the FM26 pool cannot separate models
(saturated: FM26 median >= 97; floor: FM26 max <= 10). Decided on the FM26 pool only — BioDINO scores are
never used to decide inclusion."""
import runpy, json, statistics
from pathlib import Path
g = runpy.run_path('/mnt/huawei_deepcad/dinov3/scripts/build_modality_subsets_20261126.py', run_name='lib')
cells, NAME, TABLE, fam_cells, ids, BIO, F = g['cells'], g['NAME'], g['TABLE'], g['fam_cells'], g['ids'], g['BIO'], g['F']
OUT = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/fm18_idtongji/fm18_nature6_dinov3_20261126')
fm26 = json.load(open(OUT / 'fm26_models.json'))['models']
dropped, rows = [], {}
for f in F:
    C = fam_cells(f); keys = sorted({k for m in fm26 for k in C.get(m, {})})
    keep = []
    for k in keys:
        v = [C[m][k] for m in fm26 if k in C.get(m, {})]
        if len(v) < 10: continue
        if statistics.median(v) >= 97: dropped.append((f, k[0], 'saturated', statistics.median(v), max(v))); continue
        if max(v) <= 10: dropped.append((f, k[0], 'floor', statistics.median(v), max(v))); continue
        keep.append(k)
    sc = {}
    for m in ids:
        d = C.get(m, {})
        if f == '实例分割' and m in BIO:
            if m in TABLE['实例分割'][1]: sc[m] = TABLE['实例分割'][1][m]
            continue
        if keep and all(k in d for k in keep): sc[m] = statistics.mean(d[k] for k in keep)
    rows[f] = (len(keep), sc)
md = ['# 统一信息量筛选（只看 FM26 池，不看 BioDINO 分数）', '', '- 规则：FM26 中位数 ≥ 97（饱和）或 FM26 最高分 ≤ 10（地板）的数据集去掉，对所有模型一视同仁。', '',
      '| 去掉的数据集 | 任务族 | 原因 | FM26 中位数 | FM26 最高 |', '|---|---|---|---|---|'] + [f'| {d} | {f} | {r} | {a:.1f} | {b:.1f} |' for f, d, r, a, b in dropped]
md += ['', '| 模型 | ' + ' | '.join(f'{f} ({n})' for f, (n, _) in rows.items()) + ' |', '|---|' + '---|' * len(rows)]
for m in ids:
    md.append(f'| {NAME.get(m, m)} | ' + ' | '.join(f'{s[m]:.1f} ({1 + sum(v > s[m] for v in s.values())})' if m in s else '—' for f, (n, s) in rows.items()) + ' |')
(OUT / 'INFORMATIVE_SUBSET.md').write_text('\n'.join(md) + '\n'); print('\n'.join(md))
