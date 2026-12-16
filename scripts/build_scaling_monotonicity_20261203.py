#!/usr/bin/env python3
"""Audit per-dataset monotonicity of two pure SSL checkpoint sequences."""
import csv
import itertools
import json
import re
import statistics
from collections import defaultdict

import scale_order_analysis_20261110 as source


REP = source.MAIN.parents[2] / '00_reports' / 'hs0_hs6_1tb_5tb_fm14_20260924'
OUT = REP / 'target_orderings_20261112'
SCALE = ('1000TB', '100TB', '1TB', '5TB', 'L')
SIZE = ('S+', 'B', 'L', 'H+', '7B')
FAMILIES = {'分类': 'classification', '检索': 'retrieval', '聚类': 'clustering',
            '分割': 'segmentation', '检测': 'detection'}
ARCHIVE_TASKS = {'classification': 'classification', 'retrieval': 'retrieval',
                 'clustering': 'clustering', 'segmentation': 'segmentation', 'detection_proxy': 'detection'}
COLLAB_BASE = {'21503': 'ld098 ck21503 seed0', 'ssl_ld094_21503': 'ld094 ck21503',
               'ssl_ld094_31743': 'ld094 ck31743', 'E4880_26383': 'ld098 E4880 ck26383',
               'e4880ld094_26383': 'ld094 E4880 ck26383'}


def raw_scores(path):
    e20, e50 = (source.cells(path, budget) for budget in (20, 50))
    scores = {key: value for key, value in e20.items() if key[0] not in ('segmentation', 'clustering', 'regression')}
    for family, dataset in e20:
        if family == 'clustering':
            path_seed = path / 'retrieval_clustering' / dataset / 'seed0' / 'clustering_result.json'
            value = source.num(((source.read(path_seed) or {}).get('metrics') or {}).get('nmi'))
            if value is not None:
                scores[family, dataset] = value * 100
    for budget, cells in (('20', e20), ('50', e50)):
        scores.update({(f'E{budget}', dataset): value for (family, dataset), value in cells.items()
                       if family == 'segmentation'})
        # 2026-12-08: source.DROP excludes multimodal_cellseg; read only the corrected author-public52-v2 split
        mm = path / 'segmentation' / 'multimodal_cellseg' / 'neurips22-author-public52-v2' / f'E{budget}' / 'seed0' / 'component_result.json'
        value = source.num(((source.read(mm) or {}).get('test') or {}).get('mDice'))
        if value is not None:
            scores[f'E{budget}', 'multimodal_cellseg'] = value * 100
    # 2026-12-15 (user): regression (R2 x100) and native detection (bbox AP@50:95 x100) for the scaling selection.
    # BBBC005 only with the split every scaling candidate shares (a6d634fb..., the old label parsing; disclosed).
    for ds in ('bbbc005', 'bbbc013', 'conic-cell-count', 'livecell-cell-count'):
        r = source.read(path / 'global' / ds / 'component_result.json') or {}
        if r.get('task') == 'regression' and source.num(r.get('r2')) is not None and \
                (ds != 'bbbc005' or str(r.get('split_sha256', '')).startswith('a6d634fb')):
            scores['regression', ds] = source.num(r['r2']) * 100
    r = source.read(path / 'native_box' / 'bccd' / 'seed0' / 'component_result.json') or {}
    if source.num((r.get('metrics') or {}).get('bbox_ap_50_95')) is not None:
        scores['native_det', 'bccd'] = r['metrics']['bbox_ap_50_95'] * 100
    folds = [source.num(((source.read(path / 'nucls_qc' / f'fold{i}' / 'seed0' / 'component_result.json') or {}).get('metrics') or {}).get('bbox_ap_50_95'))
             for i in (2, 3, 4, 5)]
    if all(v is not None for v in folds):
        scores['native_det', 'nucls_qc'] = statistics.mean(folds) * 100
    return scores


def collab_scores():
    scores = defaultdict(dict)
    locations = defaultdict(list)
    original = REP / '7b_collab' / '1106.md'
    steps = ('13311', '21503', '29695', '37887', '46079')
    budget = None
    for line in original.read_text().splitlines():
        if not line.startswith('|'):
            budget = None
            continue
        cells = [part.strip().strip('*') for part in line.strip('|').split('|')]
        if len(cells) == 7 and cells[0] in ('数据集（E20）', '数据集（E50）'):
            assert tuple(cells[1:6]) == steps
            budget = cells[0][4:7]
        elif len(cells) == 9 and cells[0] in FAMILIES:
            family = FAMILIES[cells[0]]
            if family == 'segmentation' and 'mDice' not in cells[2]:
                continue
            for step, value in zip(steps, cells[3:8]):
                name = f'ld098 ck{step} 1106'
                scores[name][family, cells[1]] = float(value) * (1 if family == 'detection' else 100)
                if original not in locations[name]:
                    locations[name].append(original)
        elif len(cells) == 7 and budget and cells[0] in source.SEG:
            for step, value in zip(steps, cells[1:6]):
                scores[f'ld098 ck{step} 1106'][budget, cells[0]] = float(value) * 100
    aggregate = REP / 'collab_7b_e4880_ld094_20261124' / 'collab_15pts_long.csv'
    with aggregate.open() as stream:
        for row in csv.DictReader(stream):
            name = COLLAB_BASE.get(row['point'])
            if name and row['family'] in FAMILIES and row['in_49_only'] == 'False':
                family = FAMILIES[row['family']]
                scores[name][family, row['dataset']] = float(row['value']) * (1 if family == 'detection' else 100)
                if aggregate not in locations[name]:
                    locations[name].append(aggregate)
    supplement = REP / 'collab_7b_fig3_fig4_e4880_20261126' / 'collab_fig3_new_long.csv'
    with supplement.open() as stream:
        for row in csv.DictReader(stream):
            if row['task'] == 'segmentation' and row['metric'] == 'mDice' and row['seed'] == '0':
                name = COLLAB_BASE[row['point']]
                scores[name][f'E{row["budget"]}', row['dataset']] = float(row['value']) * 100
                if supplement not in locations[name]:
                    locations[name].append(supplement)
    fig2 = REP / 'collab_7b_fig2_ridge_20261204' / 'collab_fig2_long.csv'   # 2026-12-04 delivery: ld094 pure-SSL E20/E50
    with fig2.open() as stream:
        for row in csv.DictReader(stream):
            if row['task'] != 'segmentation' or row['point'] not in ('ld094 ck21503', 'ld094 ck31743'):
                continue
            if row['dataset'] == 'pannuke' and row['split_or_fold'] != 'three rotations mean':
                continue
            key = (f'E{row["budget"]}', row['dataset'])
            if key not in scores[row['point']]:
                scores[row['point']][key] = float(row['value']) * 100
                if fig2 not in locations[row['point']]:
                    locations[row['point']].append(fig2)
    # 2026-12-15: regression R2 (all four sets; BBBC005 split a6d634fb like ours) and BCCD from the same 12-04 delivery
    with fig2.open() as stream:
        for row in csv.DictReader(stream):
            name = row['point'] if row['point'].startswith('ld094') else f"{row['point']} 1106"
            if row['task'] == 'regression' and row['metric'] == 'r2' and row['point'] in ('ld094 ck21503', 'ld094 ck31743',
                    'ld098 ck13311', 'ld098 ck29695', 'ld098 ck37887', 'ld098 ck46079'):
                if row['dataset'] == 'bbbc005' and 'a6d634fb' not in row['label_version']:
                    continue
                if row['dataset'] in ('bbbc005', 'bbbc013', 'conic-cell-count', 'livecell-cell-count'):
                    scores[name]['regression', row['dataset']] = float(row['value']) * 100
                    if fig2 not in locations[name]: locations[name].append(fig2)
            if row['task'] == 'box_detection' and row['dataset'] == 'bccd' and row['metric'] == 'bbox_ap_50_95':
                scores[name]['native_det', 'bccd'] = float(row['value']) * 100
    assert round(scores['ld098 ck21503 1106']['E20', 'cellpose'], 2) == 85.71
    assert round(scores['ld098 ck21503 1106']['E50', 'cellpose'], 2) == 85.86
    return scores, locations


def h100_scores(found, locations):
    archive = REP / 'scale_seed_dataset_audit_20261104' / 'fit_results.csv'
    separate = defaultdict(dict)
    with archive.open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            model = row['model']
            if model.startswith('h100_hs6_l_5tb_nogram_'):
                group, name = '5TB', f'no-GRAM ck{row["checkpoint"]}'
            elif model.startswith('h100_hs6_l_1tb_40000_to80000_'):
                group, name = '1TB', f'DDP ck{row["checkpoint"]}'
            elif re.fullmatch(r'biodino_(?:1tb|5tb)_seed[12]_ck\d+', model):
                group, name = ('1TB' if '_1tb_' in model else '5TB'), model.split('_', 2)[2]
            else:
                continue
            task, dataset = row['task'], row['dataset']
            if (task not in ARCHIVE_TASKS or row['downstream_seed'] not in ('0', 'NA')
                    or row['used_in_dataset_coverage'] != 'True' or row['protocol_check'] == 'MISMATCH'):
                continue
            metric = {'classification': 'macro_auc' if dataset == 'chestmnist' else 'balanced_accuracy',
                      'retrieval': 'recall_at_1', 'clustering': 'nmi', 'segmentation': 'mDice',
                      'detection_proxy': 'test_patch_f1'}[task]
            value = source.num(json.loads(row['metrics']).get(metric))
            if value is None:
                continue
            locations[group, name] = archive
            if task == 'segmentation':
                separate[group, name, f'E{row["budget"]}', dataset][row['fold']] = value * 100
            else:
                found[group][name][ARCHIVE_TASKS[task], dataset] = value * (1 if task == 'detection_proxy' else 100)
    for (group, name, budget, dataset), folds in separate.items():
        if len(folds) == (3 if dataset == 'pannuke' else 1):
            found[group][name][budget, dataset] = statistics.mean(folds.values())


def historical_scores():
    archive = REP / 'scale_seed_dataset_audit_20261104' / 'historical_100tb_1pb_cells.csv'
    found = defaultdict(lambda: defaultdict(dict))
    with archive.open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            model, task, dataset = (row[field] for field in ('model', 'task', 'dataset'))
            group = '1000TB' if model.startswith('rolling1pb_') else '100TB' if '_100tb_' in model else None
            if group is None or task not in ('classification', 'retrieval'):
                continue
            metrics = json.loads(row['metrics'])
            families = (('classification', 'macro_auc' if dataset == 'chestmnist' else 'balanced_accuracy'),) if task == 'classification' else (
                ('retrieval', 'recall_at_1'), ('clustering', 'nmi'))
            for family, metric in families:
                value = source.num(metrics.get(metric))
                if value is not None:
                    found[group][model][family, dataset] = value * 100
    return found, archive


def candidates():
    found = defaultdict(lambda: defaultdict(dict))
    locations = {}
    fixed = {
        ('1000TB', 'ck487'): source.MAIN / 'biodino_1pb_ck487',
        ('100TB', 'ck7999'): source.MAIN / 'biodino_100tb_ck7999',
        ('1TB', 'ck15374'): source.QI / 'biodino_1tb_l_rerun_ck15374',
        ('1TB', 'ck25999'): source.SUX / 'biodino_1tb_cont_full_ck25999',
        ('5TB', 'ck26351'): source.MAIN / 'biodino_5tb_l',
        ('L', 'ck47823'): source.MAIN / 'biodino_20tb_nogram_best',
        ('L', 'ck74663'): source.MAIN / 'biodino_20tb_l',
    }
    patterns = (
        ('1000TB', r'biodino_1pb_(?:late_)?(seed[12]_)?ck(\d+)'),
        ('100TB', r'biodino_100tb_(?:late_)?(seed[13]_)?ck(\d+)'),
        ('1TB', r'biodino_1tb_(?:ddpline_|cont_full_)()ck(\d+)'),
        ('5TB', r'biodino_5tb_cont_()ck(\d+)'),
        ('5TB', r'biodino_5tb_l_orig_()ck(\d+)'),
        ('1TB', r'biodino_1tb_l_orig_()ck(\d+)'),          # 2026-12-08 scaling fill: original 1TB run exports
        ('1TB', r'biodino_1tb_(20tbrecipe_)ck(\d+)'),       # 2026-12-08: 1TB trained with the exact 20TB L recipe (zxr)          # 2026-12-07 scaling fill: original 5TB run exports
        ('L', r'biodino_20tb_l_()ck(\d+)'),
        ('S+', r'biodino_20tb_splus_main_()ck(\d+)'),
        ('B', r'biodino_20tb_b_main_()ck(\d+)'),
        ('H+ T', r'biodino_hplus_zxr_T_ssl_lr5e5_trunk_()ck(\d+)'),
    )
    supplement = source.MAIN.parents[1] / 'seven_family_100tb_1pb_20261029' / 'results'
    for root in (source.MAIN, source.SUX, source.QI):
        for path in sorted(root.glob('biodino_*')):
            for group, pattern in patterns:
                match = re.fullmatch(pattern, path.name)
                if match:
                    seed, step = match.groups()
                    name = f'{seed or ""}ck{step}'
                    if group == 'H+ T':
                        group, name = 'H+', f'T {name}'
                    fixed[group, name] = path
    archive = REP / 'hplus_step_table_20261109' / 'hplus_cells_long.csv'
    segments = defaultdict(dict)
    with archive.open() as stream:
        for row in csv.DictReader(stream):
            hplus_tasks = dict(ARCHIVE_TASKS, regression='regression', box_detection='native_det')   # 2026-12-15
            if row['task'] not in hplus_tasks or (row['task'] == 'box_detection' and row['dataset'] != 'bccd') or \
                    (row['task'] == 'regression' and row['dataset'] == 'allen-cell-volume'):
                continue
            name = f'ck{row["step"]}'
            key = hplus_tasks[row['task']], row['dataset']
            value = float(row['value_x100'])
            if key[0] == 'segmentation':
                segments[name, key][row['budget']] = value
            else:
                found['H+'][name][key] = value
            locations['H+', name] = archive
    for (name, key), budgets in segments.items():
        for budget, value in budgets.items():
            found['H+'][name][f'E{budget}', key[1]] = value
    for (group, name), path in fixed.items():
        if path.is_dir():
            found[group][name] = raw_scores(path)
            locations[group, name] = path
            extra = supplement / path.name
            if extra.is_dir():
                for key, value in raw_scores(extra).items():
                    found[group][name].setdefault(key, value)
                locations[group, name] = path, extra
    # 2026-12-07 scaling fill: H+ pure-SSL points and 7B ld094 points evaluated on lyx/hxw mirrors
    # (results pulled back by 7b_ld094_lyx_20261204/pull_results_lyx.sh, component_result.json only)
    fill = source.MAIN.parents[1] / '7b_ld094_lyx_20261204'
    preexisting = set(locations)
    for sub in ('results', 'results_hxw'):
        for path in sorted((fill / sub).glob('biodino_*')):
            hp = re.fullmatch(r'biodino_20tb_hplus_ssl_ck(\d+)', path.name)
            sv = re.fullmatch(r'biodino_7b_ld094_ssl_ld094_ck(\d+)', path.name)
            if not (hp or sv):
                continue
            group, name = ('H+', f'ck{hp.group(1)}') if hp else ('7B', f'ld094 ck{sv.group(1)} lyx')
            if (group, name) in preexisting:
                raise SystemExit(f'duplicate point {name}: {path} vs {locations[group, name]}')
            for key, value in raw_scores(path).items():
                found[group][name].setdefault(key, value)
            prev = locations.get((group, name), ())
            locations[group, name] = (prev if isinstance(prev, tuple) else (prev,)) + (path,)
    # 2026-12-08 multimodal fill: same weights as canonical entries, registered under biodino_mmfill_* (multimodal E20 only)
    for name_, (group, point) in {'biodino_mmfill_20tb_l_ck47823': ('L', 'ck47823'), 'biodino_mmfill_20tb_l_ck74663': ('L', 'ck74663'),
                                  'biodino_mmfill_5tb_l_ck26351': ('5TB', 'ck26351')}.items():
        path = source.QI / name_
        if path.is_dir() and point in found[group]:
            for key, value in raw_scores(path).items():
                if key == ('E20', 'multimodal_cellseg'):
                    found[group][point].setdefault(key, value)
    h100_scores(found, locations)
    scores, collab_locations = collab_scores()
    found['7B'].update(scores)
    locations.update({('7B', name): tuple(paths) for name, paths in collab_locations.items()})
    local_7b = source.MAIN.parents[1] / '7b_ld094_qi_20261130' / 'results'
    for path in sorted(local_7b.glob('biodino_7b_ld094_ssl_ld094_ck*')):
        name = f'ld094 {path.name.rsplit("_", 1)[1]} qi'
        found['7B'][name] = raw_scores(path)
        locations['7B', name] = path
    for group_scores in found.values():
        for cells in group_scores.values():
            for dataset in source.SEG:
                if ('E20', dataset) in cells and ('E50', dataset) in cells:
                    cells['segmentation', dataset] = statistics.mean((cells['E20', dataset], cells['E50', dataset]))
    return found, locations


def edge_pass(delta, curve, edge_index, profile):
    if curve == '规模' and edge_index == 0 and profile != 'strict':
        return abs(delta) <= 1.0 + 1e-9
    if curve == '规模' and edge_index == 1 and profile != 'strict':
        return delta >= 1.0 - 1e-9
    return delta >= (-0.25 if profile == 'tolerant' else 0.05) - 1e-9


def search(eligible, vectors, profile, variants):
    def count(mask):
        return bin(mask).count('1')

    def edge(group, name, next_group, next_name, curve, edge_index):
        earlier, later = vectors[group, name], vectors[next_group, next_name]
        return sum(1 << index for index, (before, after) in enumerate(zip(earlier, later))
                   if before is not None and after is not None and edge_pass(after - before, curve, edge_index, profile))

    masks = {}
    for curve, chain in (('规模', SCALE), ('尺寸', SIZE)):
        for edge_index, (group, next_group) in enumerate(zip(chain, chain[1:])):
            for name, next_name in itertools.product(eligible[group], eligible[next_group]):
                mask = edge(group, name, next_group, next_name, curve, edge_index)
                masks[group, name, next_group, next_name] = mask, count(mask)

    def sequences(chain, shared, variant):
        choices = [(shared,) if group == 'L' else (variant,) if group == '7B' else eligible[group]
                   for group in chain]
        full = (1 << len(next(iter(vectors.values())))) - 1
        states = {name: {full: (0, (name,))} for name in choices[0]}
        for edge_index, (group, next_group) in enumerate(zip(chain, chain[1:])):
            next_states = {name: {} for name in choices[edge_index + 1]}
            for name, prefixes in states.items():
                for next_name, options in next_states.items():
                    mask, width = masks[group, name, next_group, next_name]
                    for prefix_mask, (prefix_total, prefix) in prefixes.items():
                        combined = prefix_mask & mask
                        total = prefix_total + width
                        if combined not in options or total > options[combined][0]:
                            options[combined] = total, (*prefix, next_name)
            states = next_states
        unique = {}
        for options in states.values():
            for mask, (total, sequence) in options.items():
                if mask not in unique or total > unique[mask][0]:
                    unique[mask] = total, sequence
        return unique

    best = {}
    separate = {}
    for shared in eligible['L']:
        scale = sequences(SCALE, shared, None)
        for variant in variants:
            size = sequences(SIZE, shared, variant)
            for chain_label, options in (('规模', scale), ('尺寸', size)):
                mask, (edge_total, sequence) = max(options.items(), key=lambda item: (count(item[0]), item[1][0]))
                score = count(mask), edge_total
                key = variant, chain_label
                if key not in separate or score > separate[key][0]:
                    separate[key] = score, sequence
            for scale_mask, (scale_edges, scale_seq) in scale.items():
                for size_mask, (size_edges, size_seq) in size.items():
                    joint = count(scale_mask & size_mask)
                    score = (joint, count(scale_mask) + count(size_mask), scale_edges + size_edges)
                    if variant not in best or score > best[variant][0]:
                        best[variant] = score, scale_seq, size_seq
    return best, separate


def passing(curve_values, curve, profile):
    return all(before is not None and after is not None and edge_pass(after - before, curve, index, profile)
               for index, (before, after) in enumerate(zip(curve_values, curve_values[1:])))


def macro(keys, values, curve_index, model_index):
    groups = defaultdict(list)
    for key in keys:
        groups[key[0]].append(values[key][curve_index][model_index])
    return statistics.mean(statistics.mean(group) for group in groups.values())


def run():
    scores, locations = candidates()
    archived, archive_path = historical_scores()
    mixed = {**scores, **{group: {**scores[group], **points} for group, points in archived.items()}}
    locations.update({(group, name): archive_path for group, points in archived.items() for name in points})
    names_by_group = {
        'ld098 SSL': [name for name in scores['7B'] if name.startswith('ld098 ck')],
        'ld094 SSL': [name for name in scores['7B'] if name.startswith('ld094 ck')],
        'ld098 E4880': [COLLAB_BASE['E4880_26383']],
        'ld094 E4880': [COLLAB_BASE['e4880ld094_26383']],
    }
    groups = tuple(dict.fromkeys(SCALE + SIZE))
    shared_families = {'classification', 'retrieval', 'clustering', 'detection'}
    lines = ['# 数据规模与模型尺寸的逐项选点（2026-12-03）', '',
             '每个规模或尺寸档位可从已测 checkpoint 中选一个。两条曲线共用同一个 20TB L。数据集从所有可组成两条完整曲线的任务×数据集条目中选择。', '',
             '按双曲线同时达标的条目数穷举选点。同数时优先两条曲线分别达标的总项数，再比较达标的相邻差总数。所有选点和选集都用已有测试结果，属事后探索。', '',
             '- 目标顺序要求 1000TB 与 100TB 相差 ≤1 pp，100TB → 1TB 至少 +1 pp，其余六档每档至少 +0.05 pp。',
             '- 严格递增要求八档各至少 +0.05 pp。容许小幅波动的敏感性分析将后六档的门槛放宽到 −0.25 pp。',
             '- `7b_collab/1106.md` 给出 ld098 五个纯 SSL 点的独立 E20、E50，各为五下游 seed 均值。ld098 `ck21503` 的 11-12 seed0、ld094 合作方两个纯 SSL 点均使用该次交付的分割合均。第 4 次交付提供两个 E4880 点的独立 seed0 E20、E50。qi 的 ld094 早期点使用本地 seed0。',
             '- 主楼原始结果和 H+、H100 汇总按 seed0 取分割和聚类。H100 归档按原记录剔除冲突单元。历史 1000TB / 100TB 筛选包含未按当前 FM-ID 协议复核的历史分数，列为候选补测线索。', '']
    details = []
    for budget in ('E20', 'E50', 'segmentation'):
        keys = sorted(set.intersection(*(set().union(*(set(cells) for cells in scores[group].values())) for group in groups)))
        keys = [key for key in keys if key[0] in shared_families | {budget}]
        label = 'E20/E50 合均' if budget == 'segmentation' else budget
        counts = '、'.join(f'{group} {sum(bool(set(cells).intersection(keys)) for cells in mixed[group].values())}'
                          for group in groups)
        lines.extend((f'## {label}', '', f'候选评测项 {len(keys)}，分割项 {sum(key[0] == budget for key in keys)}。'
                      f'候选点包含历史档案时各组为 {counts}。', '',
                      '| 数据来源 | 逐项条件 | 7B 分支 | 双达标 | 规模达标 | 尺寸达标 | 双曲线齐全 |',
                      '|---|---|---|---:|---:|---:|---:|'))
        sections = []
        for source_label, pool in (('已整理评测', scores), ('加历史 1000TB / 100TB', mixed)):
            if pool is mixed and budget != 'E20':
                continue
            vectors = {(group, name): tuple(cells.get(key) for key in keys)
                       for group in groups for name, cells in pool[group].items() if any(key in cells for key in keys)}
            eligible = {group: [name for name in pool[group] if (group, name) in vectors] for group in groups}
            profiles = [('目标顺序', 'target', eligible), ('严格递增', 'strict', eligible),
                        ('允许 0.25 pp 波动', 'tolerant', eligible)]
            if pool is scores and budget == 'E20':
                without_ddp = {**eligible, '1TB': [name for name in eligible['1TB']
                                                  if name != 'ck25999' and not name.startswith('DDP ')]}
                profiles.append(('目标顺序，排除 1TB DDP 续训', 'target', without_ddp))
                profiles.append(('目标顺序，固定晚期 1000TB / 100TB', 'target',
                                 {**eligible, '1000TB': ['ck19519'], '100TB': ['ck19499']}))
            for criterion, profile, choices in profiles:
                winners, _ = search(choices, vectors, profile, choices['7B'])
                for variant, names in names_by_group.items():
                    quality, scale_seq, size_seq = max((winners[name] for name in names if name in winners),
                                                       key=lambda result: result[0])
                    sequences = scale_seq, size_seq
                    chains = SCALE, SIZE
                    values = {key: tuple(tuple(pool[group][name].get(key) for group, name in zip(chain, sequence))
                                         for chain, sequence in zip(chains, sequences)) for key in keys}
                    passes = {key: tuple(passing(value, curve, profile) for value, curve in zip(values[key], ('规模', '尺寸')))
                              for key in keys}
                    selected = [key for key in keys if all(passes[key])]
                    count_scale = sum(result[0] for result in passes.values())
                    count_size = sum(result[1] for result in passes.values())
                    assert quality[:2] == (len(selected), count_scale + count_size)
                    complete = [key for key in keys if all(value is not None for curve in values[key] for value in curve)]
                    lines.append(f'| {source_label} | {criterion} | {variant} | **{len(selected)}** | {count_scale} | {count_size} | {len(complete)}/{len(keys)} |')
                    sections.extend(('', f'### {source_label} · {criterion} · {variant}', '',
                                     '- 规模 ' + ' → '.join(scale_seq), '- 尺寸 ' + ' → '.join(size_seq)))
                    if selected:
                        for index, curve in enumerate(('规模', '尺寸')):
                            averages = [macro(selected, values, index, model_index) for model_index in range(5)]
                            gains = [after - before for before, after in zip(averages, averages[1:])]
                            sections.append(f'- {curve}的入选子集家族等权均分 ' + ' → '.join(f'{value:.3f}' for value in averages)
                                            + '（pp ' + ' / '.join(f'{value:+.3f}' for value in gains) + '）')
                        sections.extend(('', '| 任务族 | 数据集 | 规模各档差（pp） | 尺寸各档差（pp） |', '|---|---|---|---|'))
                        for key in selected:
                            gains = [' / '.join(f'{after - before:+.3f}' for before, after in zip(curve, curve[1:]))
                                     for curve in values[key]]
                            sections.append(f'| {key[0]} | {key[1]} | {gains[0]} | {gains[1]} |')
                    for key in keys:
                        details.append((label, source_label, criterion, variant, *key, *passes[key], all(passes[key]),
                                        ' / '.join(scale_seq), ' / '.join(size_seq), *values[key][0], *values[key][1]))
        lines.extend(sections)
        lines.append('')
    lines.extend(('## Checkpoint 清单', '', '| 组 | checkpoint | 来源 |', '|---|---|---|'))
    for group in groups:
        for name, cells in mixed[group].items():
            if not cells:
                continue
            path = locations[group, name]
            references = path if isinstance(path, tuple) else (path,)
            lines.append(f'| {group} | {name} | ' + '、'.join(f'`{reference}`' for reference in references) + ' |')
    (OUT / 'SCALING_MONOTONICITY_20261203.md').write_text('\n'.join(lines) + '\n')
    with (OUT / 'scaling_monotonicity_per_dataset_20261203.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('view', 'source_group', 'criterion', '7b_branch', 'family', 'dataset', 'scale_pass', 'size_pass',
                         'joint_pass', 'scale_checkpoints', 'size_checkpoints', '1000TB', '100TB', '1TB', '5TB', '20TB', *SIZE))
        writer.writerows(details)


if __name__ == '__main__':
    run()
