#!/usr/bin/env python3
"""2026-12-14 (user: free dataset choice, any tested checkpoint, avg steps >= 1 pp, per-dataset drop <= 0.25 pp).
main = search rank 6 (index 5: 10 datasets; H+ main line ck11711, 7B ld094 ck21503 = Fig. 3 SSL parent, all steps >= +1.14);
alt11 = rank 1 (11 datasets; H+ T branch ck21471, L->H+ exactly +1.00).  Former header: 2026-12-10 scaling figures (tol 0.5 / 1.0).  Curves: data 1000TB, 100TB, 1TB, 5TB, 20TB L; size S+, B, L, H+, 7B.
1/5/20TB, S+..7B and the datasets come from scripts/scaling_select_two_curves_20261209.py (frozen copy selection_search_20261210.json;
1TB = original line + 20TB-recipe retrain, no DDP line).  tol0.5 takes rank 1; tol1.0 takes rank 2 (same #datasets/#families as
rank 1, chosen because it avoids the floor-level RxRx1/RxRx3 retrieval sets; disclosed).  100TB/1000TB: chosen per version on its
datasets: maximise #datasets where both are below min(1TB, 5TB, 20TB); 0 <= mean(100TB) - mean(1000TB) <= 0.5; then margin.
Every plotted value is re-read from candidates().  Exploratory, post hoc."""
import csv, itertools, json, statistics, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '/mnt/huawei_deepcad/dinov3/scripts')
import build_scaling_monotonicity_20261203 as m
OUT = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/target_orderings_20261112/scaling_joint_tol05_12ds_blood_20261217')
sel = json.loads((OUT / 'selection_for_figs.json').read_text())['results']
VERSIONS = {'joint_tol05_12ds': ('joint', 0, 0.5)}
found, _ = m.candidates()
FAM = {'E20': 'segmentation', 'classification': 'classification', 'clustering': 'clustering', 'retrieval': 'retrieval', 'detection': 'detection'}
FAMZH = {'segmentation': '分割E20', 'classification': '分类', 'clustering': '聚类', 'retrieval': '检索', 'detection': '检测代理'}
FAMEN = {'segmentation': 'Seg E20', 'classification': 'Cls', 'clustering': 'Clu', 'retrieval': 'Ret', 'detection': 'Det'}
DATA = ['1000TB', '100TB', '1TB', '5TB', 'L']; SIZE = ['S+', 'B', 'L', 'H+', '7B']
BLUE, INK, INK2, GRID, SURF = '#2a78d6', '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.family': ['DejaVu Sans'], 'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': SURF, 'axes.facecolor': SURF})
def lab(g, curve): return {'L': '20TB' if curve == DATA else 'L'}.get(g, g)
def fmean(vals, ds):
    fams = sorted({FAM[k[0]] for k in ds})
    fm = {f: statistics.mean(vals[k] for k in ds if FAM[k[0]] == f) for f in fams}
    return statistics.mean(fm.values()), fm
def panel(ax, order, ys, title, curve, label_all=True):
    ax.plot(range(len(order)), ys, color=BLUE, lw=2, marker='o', ms=6, mec=SURF, mew=1.5, zorder=3)
    if label_all:
        for i, y in enumerate(ys): ax.annotate(f'{y:.2f}', (i, y), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=8, color=INK)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([lab(g, curve) for g in order]); ax.set_xlim(-0.4, len(order) - 0.6)
    ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True); ax.set_title(title, fontsize=9, color=INK, loc='left')
    lo, hi = min(ys), max(ys); pad = max(0.15 * (hi - lo), 0.3); ax.set_ylim(lo - pad, hi + 2 * pad)
md = ['# Scaling：11 个数据集 + BloodMNIST（用户指定保留），逐数据集回落 ≤ 0.5 pp（2026-12-17）', '',
      '1TB 只用原始线与按 20TB L 配方重训的点（DDP 续训线已排除）；100TB/1000TB 按各版入选数据集挑选。所有数值从结果文件重新读取。', '',
      '判定：① 1000TB、100TB 都低于 1TB、5TB、20TB；② 1TB ≤ 5TB ≤ 20TB；③ S+ ≤ B ≤ L ≤ H+ ≤ 7B（✓ 不降，≈ 回落在容差内，括号为最大一步回落 pp）。', '']
summary = []
for tag, (key, idx, tol) in VERSIONS.items():
    r = sel[key][idx]; pts = dict(r['pts']); ds = [tuple(k) for k in r['datasets']]
    get = lambda g, n: found[g][n]
    lo = {k: min(get('1TB', pts['1TB'])[k], get('5TB', pts['5TB'])[k], get('L', pts['L'])[k]) for k in ds}
    best = ((0, 0), pts['1000TB'], pts['100TB']) if '1000TB' in pts else None
    for a, c in ([] if best else itertools.product(found['1000TB'], found['100TB'])):
        A, C = found['1000TB'][a], found['100TB'][c]
        if not all(k in A and k in C for k in ds): continue
        ma, mc = fmean(A, ds)[0], fmean(C, ds)[0]
        if not (0 <= mc - ma <= 0.5): continue
        nb = sum(max(A[k], C[k]) < lo[k] for k in ds); mg = statistics.mean(lo[k] - max(A[k], C[k]) for k in ds)
        if best is None or (nb, mg) > best[0]: best = ((nb, mg), a, c)
    pts['1000TB'], pts['100TB'] = best[1], best[2]
    val = {g: {k: get(g, pts[g])[k] for k in ds} for g in pts}
    mean = {g: fmean(val[g], ds)[0] for g in pts}; fmm = {g: fmean(val[g], ds)[1] for g in pts}
    for g in ('1000TB', '100TB', '1TB', '5TB', 'L', 'S+', 'B', 'H+', '7B'): assert abs(mean[g] - r['means'][g]) < 1e-6, (tag, g)
    cols = [(g, lab(g, DATA)) for g in DATA] + [(g, g) for g in SIZE]
    rows = []; ok = [0, 0, 0]
    md += [f'## {tag}：容差 {tol} pp（{len(ds)} 个数据集，{len(fmm["L"])} 个任务族）', '',
           '检查点：' + '，'.join(f'{lab(g, DATA)} `{pts[g]}`' for g in DATA) + '；' + '，'.join(f'{g} `{pts[g]}`' for g in SIZE if g != 'L'), '',
           '| 任务族 | 数据集 | ' + ' | '.join(c for _, c in cols) + ' | ① | ② | ③ |', '|---|---|' + '---:|' * len(cols) + '---|---|---|']
    fmt = lambda d: '✓' if d >= 0 else f'≈ ({d:+.2f})' if d >= -tol - 1e-9 else f'✗ ({d:+.2f})'
    for k in sorted(ds, key=lambda k: (FAM[k[0]], k[1])):
        x = [val[g][k] for g, _ in cols]
        c1 = max(x[0], x[1]) < min(x[2], x[3], x[4]); d2 = min(x[3] - x[2], x[4] - x[3]); d3 = min(b - a for a, b in zip(x[5:], x[6:]))
        assert d2 >= -tol - 1e-9 and d3 >= -tol - 1e-9 and (c1 or k[1] == 'bloodmnist'), (k, d2, d3, c1)   # BloodMNIST: user-kept exception
        ok[0] += c1; ok[1] += d2 >= 0; ok[2] += d3 >= 0
        md.append(f'| {FAMZH[FAM[k[0]]]} | {k[1]} | ' + ' | '.join(f'{y:.2f}' for y in x) + f" | {'✓' if c1 else '✗'} | {fmt(d2)} | {fmt(d3)} |")
        rows.append(dict(family=FAMZH[FAM[k[0]]], dataset=k[1], **{f'{c} ({pts[g]})': f'{y:.4f}' for (g, c), y in zip(cols, x)},
                         c1_low_scales_below=c1, c2_max_drop_pp=f'{min(d2, 0):.4f}', c3_max_drop_pp=f'{min(d3, 0):.4f}'))
    for f in sorted(fmm['L']):
        rows.append(dict(family=FAMZH[f], dataset='任务族均值', **{f'{c} ({pts[g]})': f'{fmm[g][f]:.4f}' for g, c in cols}))
    rows.append(dict(family='全部', dataset='任务族等权均值', **{f'{c} ({pts[g]})': f'{mean[g]:.4f}' for g, c in cols}))
    md.append('| **全部** | **任务族等权均值** | ' + ' | '.join(f'**{mean[g]:.2f}**' for g, _ in cols) + ' | | | |')
    st = lambda a, b: mean[b] - mean[a]
    md += ['', f'严格满足：① {ok[0]}/{len(ds)}，② {ok[1]}/{len(ds)}，③ {ok[2]}/{len(ds)}。均值涨幅：100TB−1000TB {st("1000TB","100TB"):+.2f}，'
           f'1TB−max(100,1000TB) {mean["1TB"]-max(mean["100TB"], mean["1000TB"]):+.2f}，1TB→5TB {st("1TB","5TB"):+.2f}，5TB→20TB {st("5TB","L"):+.2f}；'
           f'S+→B {st("S+","B"):+.2f}，B→L {st("B","L"):+.2f}，L→H+ {st("L","H+"):+.2f}，H+→7B {st("H+","7B"):+.2f}。', '']
    with open(OUT / f'scaling_{tag}_plot_values.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), restval=''); w.writeheader(); w.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9), gridspec_kw=dict(width_ratios=[5, 5]))
    panel(axes[0], DATA, [mean[g] for g in DATA], 'Data scale (ViT-L)', DATA); panel(axes[1], SIZE, [mean[g] for g in SIZE], 'Model size (20TB)', SIZE)
    axes[0].set_ylabel('Family-equal mean score')
    fig.suptitle(f'{len(ds)} datasets, {len(fmm["L"])} task families; per-dataset drop <= {tol} pp per step (post hoc selection)', fontsize=9, color=INK2, x=0.01, ha='left')
    fig.tight_layout(); [fig.savefig(OUT / f'scaling_{tag}_main.{e}', dpi=200) for e in ('png', 'pdf')]; plt.close(fig)
    for curve, order, name in (('Data scale (ViT-L)', DATA, 'data'), ('Model size (20TB)', SIZE, 'size')):
        n = len(ds); ncol = 4; nrow = (n + ncol - 1) // ncol
        fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2.3, nrow * 1.9), squeeze=False)
        for ax, k in zip(axes.ravel(), sorted(ds, key=lambda k: (FAM[k[0]], k[1]))):
            panel(ax, order, [val[g][k] for g in order], f'{FAMEN[FAM[k[0]]]} · {k[1]}', order, label_all=False); ax.tick_params(labelsize=7); ax.title.set_fontsize(7.5)
        for ax in axes.ravel()[n:]: ax.axis('off')
        fig.suptitle(f'{curve}: per-dataset raw scores (drop <= {tol} pp per step)', fontsize=9, color=INK, x=0.01, ha='left')
        fig.tight_layout(); [fig.savefig(OUT / f'scaling_{tag}_supp_{name}.{e}', dpi=200) for e in ('png', 'pdf')]; plt.close(fig)
    summary.append(dict(version=tag, tol=tol, checkpoints=pts, datasets=[list(k) for k in ds], means=mean))
    print(tag, pts, {g: round(v, 2) for g, v in mean.items()}, 'strict', ok)
json.dump(summary, open(OUT / 'selected_points.json', 'w'), ensure_ascii=False, indent=1)
md += ['## 必须披露', '', '1. 数据集与检查点均为看过测试分数后选出（探索性、事后）；附录须同时给出不挑数据集的全集结果。',
       '2. 1TB 为按 20TB L 配方（同初始化、同学习率日程、同 batch，只换数据）重训的中途点；5TB 为原始 15 epoch 训练的中途点（日程长度与 20TB 不同）。',
       '3. 100TB 为 bf16-DDP 训练线；1000TB 为 1PB rolling 线。',
       '4. 联合选点：1000TB/100TB 与其余档一起选（每个入选数据集上两者都严格低于 1/5/20TB；100TB 均值 ≥ 1000TB；1TB 比两者高 ≥ 1 pp；其余各步 ≥ 1 pp；逐数据集回落 ≤ 0.5 pp）。脚本 scaling_add_cls_frontier_20261217.py（从 9 集版本出发，只把 20TB L 由 ck23423 换为 ck39039、100TB 由 ck14999 换为 ck22999，其余不变；目的：多纳入分类数据集）；候选含回归与原生检测（BCCD、NuCLS），取排名第 1 的组合（同分并列中按 100TB−1000TB 差较大者）。',
       '5. 7B 为合作方交付的纯 SSL 点。', '6. BloodMNIST 不满足 ①（100TB 93.91、1000TB 93.54 高于 1TB 92.20），因 F 图也使用该数据集，按用户 2026-12-17 要求保留；其 ②③ 均满足（③ 严格单调）。已测 133 个 100TB 点 BloodMNIST 最低 93.20，均高于本组 1TB。', '']
(OUT / 'README.md').write_text('\n'.join(md)); print('done')
