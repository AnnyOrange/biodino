#!/usr/bin/env python3
"""H+ (20TB, hxw continuation) FM-ID seed0 results versus training step, next to 20TB L and the 18 FMs.

Inputs : suxin's hplus_metrics_summary.json (made by collect_hplus_results_20261109.py) and the FM18 long table.
Output : outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/hplus_step_table_20261109/
Rules  : a family score is the dataset-equal mean over the datasets H+ has for that family; a step enters a family only
         when it has ALL datasets of the family's common set (no partial means). Comparators (20TB L, FM best/median)
         are recomputed on exactly the same datasets. H+ is single seed0 and its clustering is 1 seed, while the FM18
         seeded tasks are 5-seed means: descriptive comparison, no significance claim.
"""
import csv, json, statistics, subprocess
from pathlib import Path

ROOT = Path('/mnt/huawei_deepcad/dinov3')
REPORT = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924'
OUT = REPORT / 'hplus_step_table_20261109'
LONG = REPORT / 'fm18_idtongji/fm18_id_mean_std_long.csv'
REMOTE = 'suxin-8H100-1:/data_2/suxin/runs/hplus_fmid_20261109/hd/dinov3/outputs/02_eval_runs/hplus_fmid_20261109/hplus_metrics_summary.json'
REF = 'biodino_20tb_lw5_best'
FAMILIES = ['分类', '回归', '检索', '聚类', '语义分割 E20', '语义分割 E50', '检测代理', '实例分割', '框检测', '跟踪(CTC)']


def family_of(key):
    task, dataset, budget, fold, metric = key.split('|')
    if task == 'classification': return '分类'
    if task == 'regression': return '回归'
    if task == 'retrieval': return '检索'
    if task == 'clustering': return '聚类' if metric == 'nmi' else None
    if task == 'segmentation': return f'语义分割 E{budget}'
    if task == 'detection_proxy': return '检测代理'
    if task == 'instance_segmentation': return '实例分割'
    if task == 'box_detection': return '框检测'
    if task == 'cell_tracking': return '跟踪(CTC)'
    return None


def scale(metric, v):
    return v if metric == 'test_patch_f1' else v * 100.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    local = OUT / 'hplus_metrics_summary.json'
    subprocess.run(['scp', '-q', REMOTE, str(local)], check=True)
    points = json.loads(local.read_text())['points']
    # user decision 2026-11-09: one point per 3904 steps (7807, 11711, ..., 27327, 31231, ...); other finished points are not shown
    steps = sorted((x for x in points if (int(x) >= 7807 and (int(x) - 7807) % 3904 == 0) or int(x) in (16591, 17567, 21471)), key=int)

    # FM18 + 20TB L values keyed like the H+ cells ("task|dataset|budget|fold|metric")
    fm = {}  # model -> key -> value
    for r in csv.DictReader(LONG.open()):
        if r['value'] == '' or r['metric'] == 'mae' or r['family'] == '':
            continue
        fold = 'fixed' if (r['dataset'] == 'pannuke' and r['fold'] == 'mean_of_3_rotations') else r['fold']
        if r['task'] == 'segmentation' and r['dataset'] != 'pannuke':
            fold = 'fixed'
        if r['dataset'] == 'pannuke' and r['fold'] not in ('mean_of_3_rotations',):
            continue
        key = f"{r['task']}|{r['dataset']}|{r['budget']}|{fold}|{r['metric']}"
        fm.setdefault(r['model'], {})[key] = scale(r['metric'], float(r['value']))
    models = [m for m in fm if m != REF]

    # common dataset set per family = union of the keys any H+ point has (a step must cover all of them to count)
    fam_keys = {f: set() for f in FAMILIES}
    for s in steps:
        for k in points[s]['cells']:
            f = family_of(k)
            if f and not k.endswith('|n_seeds'):
                fam_keys[f].add(k)
    # expected sizes (what the protocol defines) cap the common set
    expected = {'分类': 24, '回归': 5, '检索': 7, '聚类': 7, '语义分割 E20': 7, '语义分割 E50': 7, '检测代理': 3, '实例分割': 2, '框检测': 1, '跟踪(CTC)': 5}
    for f in FAMILIES:
        assert len(fam_keys[f]) <= expected[f] or f == '分类', (f, len(fam_keys[f]))

    def fam_mean(values, f):
        ks = sorted(fam_keys[f])
        if len(ks) < expected[f] or any(k not in values for k in ks):
            return None
        return sum(values[k] for k in ks) / len(ks)

    rows = []
    for s in steps:
        vals = {k: scale(k.split('|')[4], v) for k, v in points[s]['cells'].items() if not k.endswith('|n_seeds')}
        rows.append((int(s), {f: fam_mean(vals, f) for f in FAMILIES}, points[s]['found']))
    ref_row = {f: fam_mean(fm.get(REF, {}), f) for f in FAMILIES}
    best, median = {}, {}
    for f in FAMILIES:
        scores = {m: fam_mean(fm[m], f) for m in models}
        scores = {m: v for m, v in scores.items() if v is not None}
        if scores:
            bm = max(scores, key=scores.get); best[f] = (bm, scores[bm]); median[f] = statistics.median(scores.values())

    fmt = lambda v: '—' if v is None else f'{v:.1f}'
    lines = ['# H+（20TB 续训）随训练步数的 FM-ID 结果', '',
             '- 每格：该任务族内各数据集等权平均（×100；检测代理 F1 本身是百分数）。**某个点要在该族的全部数据集上都有分数才计入，缺的显示 `—`，不做部分平均。**',
             '- H+ 只跑了下游 seed0，聚类只有 1 个 seed、没有 SD；对照的 20TB L 与 18 个 FM 在分割/检测/聚类上是 5 个 seed 的均值。**只是描述性比较，不是显著性结论。**',
             '- H+ 的分类是 24 个数据集（比 FM18 少 LC25000），对照值已在同样的数据集上重算。',
             '- 每个导出点都跑，不是按测试成绩挑出来的；20TB L 是历史上按测试选出的代表点（晚期 lw5 @79,543）。', '',
             '| 步数 | ' + ' | '.join(FAMILIES) + ' |', '|---:|' + '---:|' * len(FAMILIES)]
    for step, fam, found in rows:
        lines.append(f'| {step} | ' + ' | '.join(fmt(fam[f]) for f in FAMILIES) + ' |')
    lines += ['| **20TB L (lw5, 79,543)** | ' + ' | '.join(fmt(ref_row[f]) for f in FAMILIES) + ' |',
              '| **FM 最好** | ' + ' | '.join((f'{best[f][1]:.1f} ({best[f][0]})' if f in best else '—') for f in FAMILIES) + ' |',
              '| **FM 中位数** | ' + ' | '.join(fmt(median.get(f)) for f in FAMILIES) + ' |', '',
              '## 各点完成进度（已有分数的数据集数 / 应有）', '',
              '| 步数 | ' + ' | '.join(FAMILIES) + ' |', '|---:|' + '---:|' * len(FAMILIES)]
    for step, fam, found in rows:
        lines.append(f'| {step} | ' + ' | '.join(f'{found[f]}/{expected[f]}' for f in FAMILIES) + ' |')
    (OUT / 'HPLUS_STEP_TABLE.md').write_text('\n'.join(lines) + '\n')

    with (OUT / 'hplus_step_family_scores.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['step'] + FAMILIES)
        for step, fam, _ in rows:
            w.writerow([step] + [fam[x] for x in FAMILIES])
    with (OUT / 'hplus_cells_long.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['step', 'task', 'dataset', 'budget', 'fold', 'metric', 'value_x100'])
        for s in steps:
            for k, v in sorted(points[s]['cells'].items()):
                if k.endswith('|n_seeds'):
                    continue
                t = k.split('|'); w.writerow([s] + t + [scale(t[4], v)])
    print('\n'.join(lines[:24]))


if __name__ == '__main__':
    main()
