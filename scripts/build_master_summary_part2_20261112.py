#!/usr/bin/env python3
"""Part 2 of the master list: 7B (collaborator protocol).
 * Bridge to our protocol on the five comparable families (classification, retrieval, clustering, segmentation = mean(E20,E50), detection proxy).
 * Regression is compared DIRECTLY on MAE (lower is better): the collaborator gave MAE only, our result files also store MAE. No R^2 estimation.
"""
import csv, importlib.util, statistics
from pathlib import Path
REP = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924'); OUT = REP / 'master_summary_20261112'
spec = importlib.util.spec_from_file_location('so', '/mnt/huawei_deepcad/dinov3/scripts/scale_order_analysis_20261110.py')
so = importlib.util.module_from_spec(spec); spec.loader.exec_module(so)
M, Q, S = so.MAIN, so.QI, so.SUX
POINTS = ['21503', 'dinov3_22527', 'dinov3_23551', 'history13311_22527', 'history13311_23551', 'dinov3_hoptimus0_22527', 'dinov3_hoptimus0_23551',
          'dinov3_pathfm_22527', 'dinov3_pathfm_23551', 'ctrl_22527', 'ctrl_23551',
          'ssl_ld094_21503', 'ssl_ld094_31743', 'E4880_26383', 'e4880ld094_26383']          # last 4: 11-20 delivery (merged 2026-11-24)
NEWPTS = POINTS[11:]
FAMEN = {'分类': 'classification', '检索': 'retrieval', '聚类': 'clustering', '分割': 'segmentation', '检测': 'detection'}
RD = ['bbbc005', 'bbbc013', 'conic-cell-count', 'livecell-cell-count', 'allen-cell-volume']
D7 = REP / 'collab_7b_21503_cls_distill_20261112'
D8 = REP / 'collab_7b_e4880_ld094_20261124'      # 15-point table; its 11 old columns == 11-12 delivery (MERGE_CHECK.md, 649/649 cells)
new, mae_new = {}, {}
for r in csv.DictReader((D8 / 'collab_15pts_long.csv').open()):
    if r['family'] in FAMEN and r['in_49_only'] == 'False':
        new.setdefault((FAMEN[r['family']], r['dataset']), {})[r['point']] = float(r['value'])
    if r['family'] == '回归' and r['dataset'] in RD:
        mae_new.setdefault(r['dataset'], {})[r['point']] = float(r['value'])
old, mae_old = {}, {}
for r in csv.DictReader((REP / 'dino_vae_7b_20tb_fm_eval_id_results.csv').open()):
    vals = {st: float(r[f'step_{st}']) for st in ('13311', '21503', '29695', '37887', '46079') if r.get(f'step_{st}')}
    if r['task_class'] in FAMEN.values():
        old[(r['task_class'], r['dataset'])] = vals
    if r['task_class'] == 'regression' and r['dataset'] in RD:
        mae_old[r['dataset']] = vals


def pct(fam, v):                 # collaborator fractions -> percent; detection patch F1 is already percent
    return v if fam == 'detection' else v * 100.0


OURS = {'S+ ck22935': Q/'biodino_20tb_splus_main_ck22935', 'B ck22935': Q/'biodino_20tb_b_main_ck22935', 'L ck74663 纯SSL': M/'biodino_20tb_l',
        'L lw5 ck79543': M/'biodino_20tb_lw5_best', 'H+ ck19519 纯SSL': S/'biodino_20tb_hplus_ck19519',
        'H+ C ck20687': S/'biodino_hplus_hxw_C_cls_official_hplus_hoptimus0_ck20687', 'H+ E ck18639': Q/'biodino_hplus_zxr_E_mt3_lw5weights_ck18639',
        'H+ E4880 ck21471': Q/'biodino_hplus_zxr_E4880_mt3_lw5weights_ck21471',
        '官方 7B (原始权重, fp8关)': S/'dinov3_official_7b_fp8off_ck0', '官方 H+': S/'dinov3_official_hplus_ck0', '官方 L': S/'dinov3_official_l_ck0'}
oc = {}
for k, p in OURS.items():            # segmentation = mean(E20, E50), as the collaborator does
    a, b = so.cells(p, 20), so.cells(p, 50); d = {}
    for (fam, ds), v in a.items():
        if fam in FAMEN.values():
            d[fam, ds] = (v + b[fam, ds]) / 2 if fam == 'segmentation' and (fam, ds) in b else v
    oc[k] = d
inter = {f: sorted({d for (ff, d) in new if ff == f} & set.intersection(*[{x for (ff, x) in oc[k] if ff == f} for k in OURS if '官方 7B' not in k]))
         for f in FAMEN.values()}


def fam_means(get):
    out = {}
    for f in FAMEN.values():
        vals = [get(f, d) for d in inter[f]]
        out[f] = statistics.mean(vals) if all(v is not None for v in vals) else None
    return out


L = ['\n## 四、7B（合作方协议）与桥接（五类，不含回归）\n',
     '本节保留 11 月 24 日的五类桥接口径。[11 月 25 日合作方统一报告](../7b_collab_unified_20261125/README.md) 已按 E20 重算分割，并并入 11-12 CLS 各点和 ld094 E4880 的实测 R²。'
     '分割他们是 E20/E50 平均；纯 SSL 旧交付（11-06）是**多 seed 均值**，新报告（11-12）是**下游 seed0**。',
     '共同数据集（桥接用）：' + '；'.join(f'{f[:4]} {len(inter[f])}个' for f in FAMEN.values()) + '。五类 = 分类、检索、聚类、分割、检测代理，等权，分数×100。\n',
     '| 来源 | 模型/点 | 方法 | 协议 | 分类 | 检索 | 聚类 | 分割 | 检测 | 五类均分 |', '|---|---|---|---|---:|---:|---:|---:|---:|---:|']
rowsout = []


def addrow(src, lab, method, proto, fm, scale=True):
    sc = [fm[f] for f in FAMEN.values()]
    cv = (lambda f, v: pct(f, v)) if scale else (lambda f, v: v)     # our so.cells values are already percent
    five = f'{statistics.mean(cv(f, v) for f, v in zip(FAMEN.values(), sc)):.2f}' if all(v is not None for v in sc) else '—'
    cells = [f'{cv(f, v):.1f}' if v is not None else '—' for f, v in zip(FAMEN.values(), sc)]
    L.append(f'| {src} | {lab} | {method} | {proto} | ' + ' | '.join(cells) + f' | {five} |')
    rowsout.append([src, lab, method, proto] + cells + [five])


for st in ('13311', '21503', '29695', '37887', '46079'):
    addrow('合作方 11-06', f'7B 纯SSL ck{st}', '纯SSL(EMA)', '多seed均值(种子任务)', fam_means(lambda f, d, st=st: old.get((f, d), {}).get(st)))
LAB = {'21503': ('7B ck21503 (起点)', '纯SSL'), 'ctrl_22527': ('7B 对照 22527', '纯SSL续训2048,无教师'), 'ctrl_23551': ('7B 对照 23551', '纯SSL续训2048,无教师'),
       'dinov3_22527': ('7B A 22527', 'CLS蒸馏(官方7B)'), 'dinov3_23551': ('7B A 23551', 'CLS蒸馏(官方7B)'),
       'history13311_22527': ('7B B 22527', 'CLS蒸馏(历史13311)'), 'history13311_23551': ('7B B 23551', 'CLS蒸馏(历史13311)'),
       'dinov3_hoptimus0_22527': ('7B C 22527', 'CLS蒸馏(官方7B + H-optimus-0)'), 'dinov3_hoptimus0_23551': ('7B C 23551', 'CLS蒸馏(官方7B + H-optimus-0)'),
       'dinov3_pathfm_22527': ('7B D 22527', 'CLS蒸馏(官方7B + PathFM)'), 'dinov3_pathfm_23551': ('7B D 23551', 'CLS蒸馏(官方7B + PathFM)'),
       'ssl_ld094_21503': ('7B SSL ld094 21503', '纯SSL(layerwise_decay 0.94)'), 'ssl_ld094_31743': ('7B SSL ld094 31743', '纯SSL(layerwise_decay 0.94)'),
       'E4880_26383': ('7B E4880 26383 (起点原21503)', '三教师CLS+patch蒸馏+cooldown 4880'),
       'e4880ld094_26383': ('7B E4880 26383 (起点ld094 21503)', '三教师CLS+patch蒸馏+cooldown 4880')}
SRC = {p: ('合作方 11-20' if p in NEWPTS else '合作方 11-12') for p in POINTS}
for p in POINTS:
    addrow(SRC[p], LAB[p][0], LAB[p][1], 'seed0', fam_means(lambda f, d, p=p: new.get((f, d), {}).get(p)))
L.append('| | | | | | | | | | |')
METH = {'S+ ck22935': '纯SSL', 'B ck22935': '纯SSL', 'L ck74663 纯SSL': '纯SSL', 'L lw5 ck79543': 'lw5 蒸馏+cooldown', 'H+ ck19519 纯SSL': '纯SSL',
        'H+ C ck20687': 'CLS蒸馏(官方H+ + H-optimus-0)', 'H+ E ck18639': '三教师+cooldown 2048', 'H+ E4880 ck21471': '三教师+cooldown 4880'}
for k in OURS:
    addrow('我们(FM-ID seed0)', k, METH.get(k, '官方原始权重'), '我们的协议', fam_means(lambda f, d, k=k: oc[k].get((f, d))), scale=False)
L.append('\n注：官方 7B 行是 fp8 关闭后的重测（`dinov3_official_7b_fp8off_ck0`）；11-11 的 fp8 开启结果作废，不再进表。'
         '合作方 11-20 的 4 个点（ld094 SSL 两个点、两次 E4880 终点）只有下游 seed0、单 checkpoint；E4880 的教师含 H-optimus-0 和 PathFM，H&E 数据集有重叠风险。')
L.append('\n**读法**：同一协议内的比较才可靠。7B 纯 SSL 的 11-06 行（多 seed 均值）与 11-12 行（seed0）不要并排比；五类均分不含回归。')


def our_mae(k):
    return {d: (so.read(OURS[k] / 'global' / d / 'component_result.json') or {}).get('mae') for d in RD}


ref = our_mae('L ck74663 纯SSL')
L.append('\n## 五、回归（直接按 MAE 比，越低越好；没有估计、没有换算）\n')
L.append('本节沿用逐数据集 MAE 比较。合作方和我们的结果文件均记录 MAE。实测 R² 与评测一致性核对见统一报告。最后一列是各数据集 MAE 与 L ck74663 的比值的均值（5 个数据集，<1 表示比该 L 好）。\n')
L.append('| 来源 | 模型/点 | ' + ' | '.join(RD) + ' | 相对 L74663 的 MAE 比 |'); L.append('|---|---|' + '---:|' * 6)
maerows = []


def maerow(src, lab, vals):
    ratio = statistics.mean(vals[d] / ref[d] for d in RD if vals.get(d) is not None and ref.get(d))
    L.append(f'| {src} | {lab} | ' + ' | '.join('—' if vals.get(d) is None else f'{vals[d]:.4g}' for d in RD) + f' | {ratio:.3f} |')
    maerows.append([src, lab] + ['' if vals.get(d) is None else vals[d] for d in RD] + [f'{ratio:.4f}'])


for st in ('13311', '21503', '29695', '37887', '46079'):
    maerow('合作方 11-06', f'7B 纯SSL ck{st}', {d: mae_old.get(d, {}).get(st) for d in RD})
for p in POINTS:
    maerow(SRC[p], LAB[p][0], {d: mae_new[d][p] for d in RD})
L.append('| | | | | | | | |')
for k in OURS:
    maerow('我们(FM-ID seed0)', k, our_mae(k))
L.append('\n回归是确定性的任务（没有多 seed 之分），新旧交付的 21503 一致（见合并核对）。')

L.append('\n## 六、回归 R²：合作方 E4880（ld094 21503）26383 与我们的点（R² 取自该点的作业日志；合作方其它点没有日志，只有 MAE）\n')
L.append('| 来源 | 模型/点 | ' + ' | '.join(RD) + ' | 均值 |'); L.append('|---|---|' + '---:|' * 6)
r2c = {r['dataset']: float(r['r2']) * 100 for r in csv.DictReader((D8 / 'e4880ld094_regression_from_logs.csv').open())}
L.append('| 合作方 11-20 | 7B E4880 26383 (起点ld094 21503) | ' + ' | '.join(f'{r2c[d]:.1f}' for d in RD) + f' | {statistics.mean(r2c.values()):.2f} |')
for k in OURS:
    rr = {d: (so.read(OURS[k] / 'global' / d / 'component_result.json') or {}).get('r2') for d in RD}
    ok = all(v is not None for v in rr.values())
    L.append(f'| 我们(FM-ID seed0) | {k} | ' + ' | '.join('—' if rr[d] is None else f'{rr[d]*100:.1f}' for d in RD) + f" | {statistics.mean(v*100 for v in rr.values()):.2f} |" if ok else f'| 我们(FM-ID seed0) | {k} | ' + ' | '.join('—' if rr[d] is None else f'{rr[d]*100:.1f}' for d in RD) + ' | — |')
(OUT / 'MASTER_SUMMARY_part2.md').write_text('\n'.join(L) + '\n')
(OUT / 'MASTER_SUMMARY.md').write_text((OUT / 'MASTER_SUMMARY_part1.md').read_text() + '\n'.join(L) + '\n')
with (OUT / 'master_scores_7b_bridge.csv').open('w', newline='') as f:
    w = csv.writer(f); w.writerow(['source', 'label', 'method', 'protocol', 'classification', 'retrieval', 'clustering', 'segmentation', 'detection', 'five_family']); w.writerows(rowsout)
with (OUT / 'regression_mae_comparison.csv').open('w', newline='') as f:
    w = csv.writer(f); w.writerow(['source', 'label'] + RD + ['mae_ratio_vs_L74663']); w.writerows(maerows)
print('\n'.join(L[L.index('\n## 五、回归（直接按 MAE 比，越低越好；没有估计、没有换算）\n'):]))
