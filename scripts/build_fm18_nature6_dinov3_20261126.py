#!/usr/bin/env python3
"""FM18 + 6 Nature-family FMs + official DINOv3 (L/H+/7B fp8-off) + BioDINO references: family comparison.
Sources: fm18_id_mean_std_long.csv (FM18 + 20TB L, 5 downstream seeds), nature6_20261126/nature6_id_long.csv
(6 new FMs, 5 seeds), hplus_fork_experiments_20261112/cells_long.csv (official DINOv3 + BioDINO H+, seed0 only).
Families/rules as FM18_VS_20TB_L_FAMILY_SUMMARY; classification on the 24 datasets every model has (no LC25000).
"""
import csv, json, statistics, collections
from pathlib import Path
M = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924')
OUT = M / 'fm18_idtongji/fm18_nature6_dinov3_20261126'
ROT = {'pannuke-fold1-train-fold2-val-fold3-test', 'pannuke-fold2-train-fold1-val-fold3-test', 'pannuke-fold3-train-fold2-val-fold1-test'}
FAM = {'classification': '分类', 'regression': '回归', 'retrieval': '检索', 'clustering': '聚类', 'detection_proxy': '检测代理',
       'detection': '检测代理', 'instance_segmentation': '实例分割', 'box_detection': '框检测', 'cell_tracking': '跟踪(CTC)'}
PRIMARY = {'classification': {'balanced_accuracy', 'macro_auc'}, 'regression': {'r2'}, 'retrieval': {'recall_at_1'}, 'clustering': {'nmi'},
           'segmentation': {'mDice'}, 'detection_proxy': {'test_patch_f1'}, 'detection': {'test_patch_f1'},
           'instance_segmentation': {'dsb_mean_precision'}, 'box_detection': {'bbox_ap_50_95'}, 'cell_tracking': {'TRA'}}
NEW = ['musk', 'mstar', 'virchow', 'chief', 'deepcellmorpho', 'deepcellmorpho_xb', 'gpfm']
DINO = {'dinov3_official_l_ck0': 'DINOv3-L (官方)', 'dinov3_official_hplus_ck0': 'DINOv3-H+ (官方)', 'dinov3_official_7b_fp8off_ck0': 'DINOv3-7B (官方)',
        'biodino_hplus_zxr_E4880_mt3_lw5weights_ck21471': 'BioDINO-H+ E4880 21471'}
REF = 'biodino_20tb_lw5_best'
NAME = {REF: 'BioDINO-20TB-L', 'deepcellmorpho_xb': 'deepcellmorpho (cross-batch)', **DINO}
cells = collections.defaultdict(dict)  # (family) -> model -> {cellkey: value(0-100)}
seeds = {}
def put(model, task, ds, budget, fold, metric, v, nseed):
    if metric not in PRIMARY.get(task, ()) or fold in ROT: return
    if ds == 'chestmnist' and metric != 'macro_auc': return
    if task == 'classification' and ds == 'lc25000': return
    if (model, ds) == ('openpath', 'pcam'): return
    fam = f'语义分割 E{budget}' if task == 'segmentation' else FAM[task]
    key = (ds, fold if task in ('cell_tracking', 'instance_segmentation') else '')
    cells[fam].setdefault(model, {})[key] = v; seeds[model] = nseed
for r in csv.DictReader(open(M / 'fm18_idtongji/fm18_id_mean_std_long.csv')):
    if r['value'] == '': continue
    v = float(r['value']); v = v if r['task'] == 'detection_proxy' else 100 * v
    if r['task'] == 'cell_tracking': v = float(r['value']) * (1 if float(r['value']) > 1.5 else 100)
    put(r['model'], r['task'], r['dataset'], r['budget'], r['fold'], r['metric'], v, '5')
for r in csv.DictReader(open(M / 'fm18_idtongji/nature6_20261126/nature6_id_long.csv')):
    v = float(r['value']); v = v if r['task'] == 'detection_proxy' else 100 * v
    put(r['model'], r['task'], r['dataset'], r['budget'], r['fold'], r['metric'], v, '5')
ctc_new = M / 'fm18_idtongji/nature6_20261126/nature6_ctc_long.csv'
if ctc_new.exists():
    for r in csv.DictReader(open(ctc_new)): put(r['model'], 'cell_tracking', 'ctc', '', r['fold'], 'TRA', 100 * float(r['value']), '5')
for r in csv.DictReader(open(M / 'hplus_fork_experiments_20261112/cells_long.csv')):
    if r['model'] in DINO and r['value_percent'] != '':
        put(r['model'], r['task'], r['dataset'], r['budget'], r['fold'], r['metric'], float(r['value_percent']), '1 (seed0)')
# Official DINOv3-7B: downstream seeds 0-4 for every seed-dependent cell (overrides the seed0 values above)
F7 = M / 'fm18_idtongji/fm18_nature6_dinov3_20261126/dinov3_7b_5seed_long.csv'
if F7.exists():
    for r in csv.DictReader(open(F7)):
        v = float(r['value']) * (1 if r['unit'] == 'percent' else 100)
        task = 'detection_proxy' if r['task'] == 'detection_proxy' else r['task']
        fold = r['fold'] if task in ('cell_tracking', 'instance_segmentation') else ''
        put('dinov3_official_7b_fp8off_ck0', task, r['dataset'], r['budget'], fold, r['metric'], v, '5 (seed0-4; 全局探针为单次)')
order = ['分类', '回归', '检索', '聚类', '语义分割 E20', '语义分割 E50', '语义分割 均值', '检测代理', '实例分割', '框检测', '跟踪(CTC)']
table = {}
for f in order:
    if f == '语义分割 均值': continue
    n = max(len(d) for d in cells[f].values())
    table[f] = (n, {m: statistics.mean(d.values()) for m, d in cells[f].items() if len(d) == n})
e20, e50 = table['语义分割 E20'][1], table['语义分割 E50'][1]
table['语义分割 均值'] = (table['语义分割 E20'][0], {m: (e20[m] + e50[m]) / 2 for m in e20 if m in e50})
# Collaborator BioDINO-7B E4880 endpoints (same FM-ID protocol, downstream seed0; transcribed + log-verified long table)
COLLAB = {'e4880ld094_26383': 'BioDINO-7B ld094 E4880 26383', 'E4880_26383': 'BioDINO-7B ld098 E4880 26383'}
NAME.update(COLLAB)
crow = list(csv.DictReader(open(M / '7b_collab_unified_20261125/collaborator_results_long.csv')))
# 2026-11-26 delivery: ld098 E4880 now has separate E20/E50 and measured R2 (ld094's were already in the logs and match exactly)
for r in csv.DictReader(open(M / 'collab_7b_fig3_fig4_e4880_20261126/collab_fig3_new_long.csv')):
    if r['point'] == 'E4880_26383' and (r['task'] == 'segmentation' or (r['task'] == 'regression' and r['metric'] == 'r2')):
        crow.append(dict(point=r['point'], task=r['task'], dataset=r['dataset'], metric=r['metric'], budget=r['budget'], fold=r['fold'],
                         value=r['value'], unit='fraction', aggregation='single_fit'))
for pt in COLLAB:
    rep = [r for r in crow if r['point'] == pt and r['aggregation'] in ('reported_result', 'reported_budget_mean', 'stage_mean', 'five_fold_mean')]
    pct = lambda r: float(r['value']) * (1 if r['unit'] == 'percent' else 100)
    fam = collections.defaultdict(dict)
    for r in rep:
        t, ds = r['task'], r['dataset']
        if t == 'classification' and ds != 'lc25000' and (r['metric'] == ('macro_auc' if ds == 'chestmnist' else 'balanced_accuracy')): fam['分类'][ds] = pct(r)
        elif t == 'retrieval' and r['metric'] == 'recall_at_1': fam['检索'][ds] = pct(r)
        elif t == 'clustering' and r['metric'] == 'nmi': fam['聚类'][ds] = pct(r)
        elif t == 'segmentation': fam['语义分割 均值'][ds] = pct(r)
        elif t == 'detection_proxy': fam['检测代理'][ds] = pct(r)
        elif t == 'instance_segmentation' and r['metric'] == 'dsb_mean_precision': fam['实例分割']['stage_mean'] = pct(r)
        elif t == 'box_detection': fam['框检测'][ds] = pct(r)
        elif t == 'cell_tracking' and r['metric'] == 'TRA': fam['跟踪(CTC)']['fold_mean'] = pct(r)
    seg = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in crow:
        if r['point'] == pt and r['task'] == 'segmentation' and r['aggregation'] == 'single_fit' and r['metric'] == 'mDice':
            seg[r['budget']][r['dataset']].append(100 * float(r['value']))
    for b in ('20', '50'):
        if len(seg[b]) == 7: fam[f'语义分割 E{b}'] = {d: statistics.mean(v) for d, v in seg[b].items()}
    r2 = {r['dataset']: 100 * float(r['value']) for r in crow if r['point'] == pt and r['metric'] == 'r2' and r['task'] == 'regression'}
    if len(r2) == 5: fam['回归'] = r2
    need = {f: table[f][0] for f in table}; need['实例分割'] = need['跟踪(CTC)'] = 1
    for f, d in fam.items():
        if len(d) == need[f]: table[f][1][pt] = statistics.mean(d.values())
        if f not in ('实例分割', '跟踪(CTC)'): cells[f][pt] = dict(((ds, ''), v) for ds, v in d.items())
    seeds[pt] = '1 (seed0)'
fms = sorted(({m for f in order for m in table[f][1]} | set(json.loads((M / 'fm18_idtongji/summary.json').read_text())['models'])) - {REF} - set(NEW) - set(DINO) - set(COLLAB))
models = [REF, *COLLAB, *DINO, *NEW, *fms]
rows = []
for m in models:
    row = {'model': NAME.get(m, m), 'group': 'BioDINO' if m == REF or m.startswith('biodino') or m in COLLAB else '官方 DINOv3' if m in DINO else '新增 FM（Nature 系）' if m in NEW else 'FM18', 'downstream_seeds': seeds.get(m, '')}
    for f in order:
        s = table[f][1]
        row[f] = f'{s[m]:.1f}' if m in s else ''
        row[f + ' 名次'] = f'{1 + sum(x > s[m] for x in s.values())}/{len(s)}' if m in s else ''
    rows.append(row)
with open(OUT / 'family_comparison.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
md = ['# FM18 + 6 个 Nature 系 FM + 官方 DINOv3 + BioDINO：ID 任务族对比', '',
      '- 每族内数据集等权（×100），回归取 R²，PanNuke 先平均三个轮换，E20/E50 分列；只在该族全部数据集都有分数的模型间排名（括号内为名次）。',
      '- **分类用全部模型共有的 24 个数据集（去掉 LC25000：官方 DINOv3-L/H+ 与 BioDINO-H+ 未测）**，因此 FM18 模型的分类分与原 25 数据集表略有差别。',
      '- 外部 FM、7 个新 FM、BioDINO-20TB-L 与官方 DINOv3-7B 为 5 个下游 seed 的均值（全局线性探针各模型都是单次拟合）；官方 DINOv3-L/H+ 与 BioDINO-H+ 为下游 seed0 单次（描述性比较）。20TB L 与 H+ E4880 都是按测试结果选出的代表点。',
      '- BioDINO-7B 两个 E4880 终点取自合作方交付（同一 FM-ID 协议，下游 seed0；`7b_collab_unified_20261125/collaborator_results_long.csv`，已与日志逐项对账）。ld098 的分割 E20/E50 分开值与实测 R² 来自 2026-11-26 交付（`collab_7b_fig3_fig4_e4880_20261126/`）；“语义分割 均值”列为 E20 与 E50 的平均。实例分割与 CTC 用合作方给的两阶段均值与五折均值。', '- 跟踪(CTC)：每折 4 个留出域的 TRA 均值，再对 5 个下游 seed 取均值（与 FM18 相同）；7 个新 FM 与官方 7B 已补齐 5 折 × 5 seed。', '',
      '| 模型 | 组 | 下游 seed | ' + ' | '.join(f'{f} ({table[f][0]})' for f in order) + ' |', '|---|---|---|' + '---|' * len(order)]
for r in rows:
    md.append(f"| {r['model']} | {r['group']} | {r['downstream_seeds']} | " + ' | '.join(f"{r[f]} ({r[f + ' 名次']})" if r[f] else '—' for f in order) + ' |')
(OUT / 'FM18_NATURE6_DINOV3_COMPARISON.md').write_text('\n'.join(md) + '\n')
json.dump({f: {'n_datasets': n, 'scores': s} for f, (n, s) in table.items()}, open(OUT / 'family_scores.json', 'w'), indent=1, ensure_ascii=False)
print('\n'.join(md[7:]))

# ---- FM26 view (user 2026-11-26): FM18 + 7 Nature-family FMs (incl. GPFM) + DINOv3-7B as the DINOv3 benchmark representative ----
FM26 = sorted(set(fms) | set(NEW) | {'dinov3_official_7b_fp8off_ck0'})  # variable name kept; this is FM26
assert len(FM26) == 26, len(FM26)
BIO = [REF, 'e4880ld094_26383', 'E4880_26383', 'biodino_hplus_zxr_E4880_mt3_lw5weights_ck21471']
F25 = ['分类', '回归', '检索', '聚类', '语义分割 E20', '语义分割 E50', '语义分割 均值', '检测代理', '实例分割', '框检测', '跟踪(CTC)']
md = ['# BioDINO 与 FM26 对比（FM26 = FM18 + 6 个 Nature 系 FM + DINOv3-7B）', '',
      '- FM26：FM18 的 18 个模型；MUSK、mSTAR、Virchow v1、CHIEF、DeepCellMorpho（标准版与 cross-batch 版）、GPFM；官方 DINOv3-7B（fp8 关闭，作为 DINOv3 的 benchmark 代表）。官方 DINOv3-L/H+ 不计入 FM26（见总表）。',
      '- 名次在 FM26 + 4 个 BioDINO 点之间计算，只纳入该族数据集齐全的模型；“胜过 FM26”= 该族分数高于的 FM26 模型数 / 该族齐全的 FM26 模型数。其余规则同总表 `FM18_NATURE6_DINOV3_COMPARISON.md`。',
      '- 下游 seed：FM18、7 个新模型、BioDINO-20TB-L 与官方 DINOv3-7B 为 5 seed 均值；两个 BioDINO-7B 与 BioDINO-H+ 为 seed0 单次。', '',
      '## FM26 每族最好与中位数', '', '| 任务族 | 数据集数 | FM26 齐全数 | FM26 最好 | FM26 中位数 |', '|---|---:|---:|---|---:|']
for f in F25:
    s = {m: v for m, v in table[f][1].items() if m in FM26}
    if not s: continue
    best = max(s, key=s.get)
    md.append(f"| {f} | {table[f][0]} | {len(s)} | {NAME.get(best, best)} {s[best]:.1f} | {statistics.median(s.values()):.1f} |")
md += ['', '## BioDINO 各点', '', '| 模型 | 下游 seed | ' + ' | '.join(F25) + ' |', '|---|---|' + '---|' * len(F25)]
for m in BIO:
    cells_ = []
    for f in F25:
        s = table[f][1]; pool = {k: v for k, v in s.items() if k in FM26 or k in BIO}
        if m not in s: cells_.append('—'); continue
        fm = [v for k, v in s.items() if k in FM26]
        cells_.append(f"{s[m]:.1f} · {1 + sum(v > s[m] for v in pool.values())}/{len(pool)} · 胜 {sum(s[m] > v for v in fm)}/{len(fm)}")
    md.append(f"| {NAME.get(m, m)} | {seeds.get(m, '')} | " + ' | '.join(cells_) + ' |')
md += ['', '格式：分数 · 在 FM26+BioDINO 中的名次 · 胜过的 FM26 模型数。', '',
       '## 逐数据集对比（每个数据集取 FM26 中该格最好的模型）', '',
       '- “FM26 逐格最好均值”= 每个数据集先取 FM26 里分数最高的那个模型（不同数据集可以是不同模型），再在族内等权平均，是比任何单个 FM 都高的上限。',
       '- “胜最好”= BioDINO 高于该数据集 FM26 最好值的数据集个数；“胜中位数”= 高于 FM26 中位数的数据集个数。只统计 BioDINO 有分数、且至少 10 个 FM26 模型有分数的数据集。实例分割的两个阶段与 CTC 的五折按数据集计（ld098 只有合并值，不参与这两族）。', '',
       '| 任务族 | FM26 逐格最好均值 | ' + ' | '.join(NAME.get(m, m) + '（族均值 / 胜最好 / 胜中位数）' for m in BIO) + ' |', '|---|---|' + '---|' * len(BIO)]
for f in F25:
    if f == '语义分割 均值': continue
    keys = sorted({k for m in FM26 for k in cells[f].get(m, {})})
    keys = [k for k in keys if sum(k in cells[f].get(m, {}) for m in FM26) >= 10]
    best = {k: max(cells[f][m][k] for m in FM26 if k in cells[f].get(m, {})) for k in keys}
    med = {k: statistics.median([cells[f][m][k] for m in FM26 if k in cells[f].get(m, {})]) for k in keys}
    row = [f, f'{statistics.mean(best.values()):.1f}']
    for m in BIO:
        mine = cells[f].get(m, {}); ks = [k for k in keys if k in mine]
        if not ks: row.append('—'); continue
        fam_ = f"{table[f][1][m]:.1f}" if m in table[f][1] else '部分'
        row.append(f"{fam_} / {sum(mine[k] > best[k] for k in ks)}/{len(ks)} / {sum(mine[k] > med[k] for k in ks)}/{len(ks)}")
    md.append('| ' + ' | '.join(row) + ' |')
md += ['', '## 逐数据集明细', '', '见 `fm26_per_dataset.csv`（每个数据集：FM26 最好模型与分数、FM26 中位数、各 BioDINO 点分数）。']
with open(OUT / 'fm26_per_dataset.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['family', 'dataset', 'fold', 'fm25_n', 'fm25_best_model', 'fm25_best', 'fm25_median'] + [NAME.get(m, m) for m in BIO])
    for f in F25:
        if f == '语义分割 均值': continue
        for k in sorted({k for m in FM26 for k in cells[f].get(m, {})}):
            vals = {m: cells[f][m][k] for m in FM26 if k in cells[f].get(m, {})}
            bm = max(vals, key=vals.get)
            w.writerow([f, k[0], k[1], len(vals), NAME.get(bm, bm), f'{vals[bm]:.2f}', f'{statistics.median(vals.values()):.2f}'] + [f"{cells[f][m][k]:.2f}" if k in cells[f].get(m, {}) else '' for m in BIO])
md += ['', '格式：分数 · 在 FM26+BioDINO 中的名次 · 胜过的 FM26 模型数（族均值层面）。', '', '## FM26 各模型', '',
       '| 模型 | 组 | 下游 seed | ' + ' | '.join(F25) + ' |', '|---|---|---|' + '---|' * len(F25)]
for m in sorted(FM26, key=lambda k: -table['分类'][1].get(k, 0)):
    grp = '官方 DINOv3' if m in DINO else '新增 FM（Nature 系）' if m in NEW else 'FM18'
    md.append(f"| {NAME.get(m, m)} | {grp} | {seeds.get(m, '')} | " + ' | '.join(f"{table[f][1][m]:.1f}" if m in table[f][1] else '—' for f in F25) + ' |')
(OUT / 'BIODINO_VS_FM26.md').write_text('\n'.join(md) + '\n')
with open(OUT / 'fm26_models.json', 'w') as fh:
    json.dump({'definition': 'FM26 = FM18 + MUSK, mSTAR, Virchow v1, CHIEF, DeepCellMorpho (standard, cross-batch), GPFM + official DINOv3-7B fp8-off (user 2026-11-26)',
               'models': FM26, 'biodino': BIO}, fh, indent=1, ensure_ascii=False)
print('\n'.join(md[6:22 + len(BIO)]))
