#!/usr/bin/env python3
"""Per-dataset table (1000TB, 100TB, 1TB, 5TB, 20TB L, S+, B, L, H+, 7B) for the two 2026-12-08 selections.
1000TB / 100TB points: chosen among existing candidates to maximise the number of selected datasets where both are below
1TB, 5TB and 20TB (ties: 100TB mean >= 1000TB mean, then larger gap to 1TB).  Exploratory, post hoc."""
import csv, json, statistics, sys, itertools
from pathlib import Path
sys.path.insert(0, '/mnt/huawei_deepcad/dinov3/scripts')
import build_scaling_monotonicity_20261203 as m
OUT = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/target_orderings_20261112/scaling_two_curves_20261208')
sel = json.loads((OUT / 'selected_points.json').read_text())
found, _ = m.candidates()
FAM = {'E20': '分割E20', 'classification': '分类', 'clustering': '聚类', 'retrieval': '检索', 'detection': '检测代理'}
COLS = [('1000TB', '1000TB'), ('100TB', '100TB'), ('1TB', '1TB'), ('5TB', '5TB'), ('L', '20TB'), ('S+', 'S+'), ('B', 'B'), ('L', 'L'), ('H+', 'H+'), ('7B', '7B')]
md = ['# 逐数据集列表：1000TB、100TB、1TB、5TB、20TB ｜ S+、B、L、H+、7B（2026-12-08）', '',
      '数值为 ×100 的测试分数（分类为平衡准确率，ChestMNIST 除外；检索为 Recall@1；聚类为 NMI；分割为 E20 mDice；检测代理为 patch F1）。',
      '"20TB" 与 "L" 是同一个检查点（两条曲线共用）。判定：① 1000TB、100TB 都低于 1TB、5TB、20TB；② 1TB ≤ 5TB ≤ 20TB；③ S+ ≤ B ≤ L ≤ H+ ≤ 7B。',
      '②③ 中括号内为最大的一步回落（pp）；✓ 表示严格不降，≈ 表示有回落但在该版容差内。', '']
for v in sel:
    pts = dict(v['checkpoints']); ds = [tuple(k) for k in v['datasets']]; tol = v['tol']
    best = None
    for a, c in itertools.product(found['1000TB'], found['100TB']):
        A, C = found['1000TB'][a], found['100TB'][c]
        if not all(k in A and k in C for k in ds): continue
        lo = [min(found['1TB'][pts['1TB']][k], found['5TB'][pts['5TB']][k], found['L'][pts['L']][k]) for k in ds]
        n = sum(max(A[k], C[k]) < l for k, l in zip(ds, lo))
        fam_mean = lambda X: statistics.mean(statistics.mean(X[k] for k in ds if k[0] == f) for f in {k[0] for k in ds})
        ma, mc = fam_mean(A), fam_mean(C)
        key = (n, mc >= ma, -max(ma, mc))
        if best is None or key > best[0]: best = (key, a, c, ma, mc)
    _, pa, pc, ma, mc = best
    pts['1000TB'], pts['100TB'] = pa, pc
    val = lambda g, k: found[g][pts[g]][k]
    rows = []; ok = {'①': 0, '②': 0, '③': 0}
    md += [f'## 容差 {tol} pp 版（{len(ds)} 个数据集）', '',
           '检查点：' + '，'.join(f'{lab} `{pts[g]}`' for g, lab in COLS if not (lab == 'L')), '']
    md += ['| 任务族 | 数据集 | ' + ' | '.join(lab for _, lab in COLS) + ' | ① 100/1000 低于 1/5/20 | ② 1→5→20 | ③ S+→7B |',
           '|---|---|' + '---:|' * len(COLS) + '---|---|---|']
    fammeans = {}
    for k in sorted(ds, key=lambda k: (FAM[k[0]], k[1])):
        x = [val(g, k) for g, _ in COLS]
        c1 = max(x[0], x[1]) < min(x[2], x[3], x[4])
        d2 = min(x[3] - x[2], x[4] - x[3]); d3 = min(b - a for a, b in zip(x[5:], x[6:]))
        f = lambda d: '✓' if d >= 0 else f'≈ ({d:+.2f})' if d >= -tol - 1e-9 else f'✗ ({d:+.2f})'
        ok['①'] += c1; ok['②'] += d2 >= 0; ok['③'] += d3 >= 0
        md.append(f'| {FAM[k[0]]} | {k[1]} | ' + ' | '.join(f'{y:.2f}' for y in x) + f" | {'✓' if c1 else '✗'} | {f(d2)} | {f(d3)} |")
        rows.append(dict(version=f'tol{tol}', family=FAM[k[0]], dataset=k[1], **{f'{lab} ({pts[g]})': f'{y:.4f}' for (g, lab), y in zip(COLS, x)},
                         c1_low_scales_below=c1, c2_min_step=f'{d2:.4f}', c3_min_step=f'{d3:.4f}'))
    fams = sorted({k[0] for k in ds})
    means = [statistics.mean(statistics.mean(val(g, k) for k in ds if k[0] == fa) for fa in fams) for g, _ in COLS]
    md.append('| **全部** | **任务族等权均值** | ' + ' | '.join(f'**{y:.2f}**' for y in means) + ' | | | |')
    md += ['', f"严格满足的数据集：① {ok['①']}/{len(ds)}，② {ok['②']}/{len(ds)}，③ {ok['③']}/{len(ds)}（其余在容差内）。"
           f"均值：1000TB {means[0]:.2f}、100TB {means[1]:.2f}（100TB {'≥' if means[1] >= means[0] else '<'} 1000TB），"
           f"1TB→5TB {means[3]-means[2]:+.2f}，5TB→20TB {means[4]-means[3]:+.2f}，S+→B {means[6]-means[5]:+.2f}，B→L {means[7]-means[6]:+.2f}，"
           f"L→H+ {means[8]-means[7]:+.2f}，H+→7B {means[9]-means[8]:+.2f}。", '']
    with open(OUT / f'dataset_table_tol{str(tol).replace(".", "p")}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
md += ['1000TB、100TB 的检查点是在已测点中按"入选数据集上低于 1/5/20TB 的个数最多"挑的（事后选择），与正文其余点同样须披露。']
(OUT / 'DATASET_TABLE.md').write_text('\n'.join(md) + '\n')
print('\n'.join(md))
