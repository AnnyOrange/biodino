#!/usr/bin/env python3
"""Find the largest common seven-family ID subset meeting the stated margins."""

import collections
import csv
import hashlib
import itertools
import json
import statistics
from pathlib import Path

from plot_scale_seed_no_ctc_20261105 import ACCEPTED, INVALID_TRAINING, load, scalar


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/scale_seed_fmid_single_20261104'
FAMILIES = ('classification', 'regression', 'retrieval', 'clustering',
            'segmentation', 'native_detection', 'detection_proxy')
TASK_FAMILY = {
    'classification': 'classification',
    'regression': 'regression',
    'retrieval': 'retrieval',
    'clustering': 'clustering',
    'segmentation': 'segmentation',
    'instance_segmentation': 'segmentation',
    'box_detection': 'native_detection',
    'detection_proxy': 'detection_proxy',
}
BUDGETS = ('20', '50')


def save_csv(path, rows):
    with (REPORT / path).open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    specs = [s for s in load('selected_checkpoints.csv') if s['model'] not in INVALID_TRAINING]
    by_model = {s['model']: s for s in specs}
    assert len(specs) == 12
    rows = load('selected_datasets.csv')
    values = {}
    keys_by_budget = {}
    for budget in BUDGETS:
        grouped = collections.defaultdict(list)
        for row in rows:
            if row['model'] not in by_model or row['task'] not in TASK_FAMILY:
                continue
            if row['task'] == 'segmentation' and row['budget'] != budget:
                continue
            family = TASK_FAMILY[row['task']]
            _, _, value = scalar(row)
            assert row['status'] == 'RESULT_FOUND' and row['protocol_check'] in ACCEPTED
            assert value is not None, (row['model'], family, row['dataset'])
            grouped[row['model'], family, row['dataset']].append(value)
        values[budget] = {key: statistics.mean(cell_values) for key, cell_values in grouped.items()}
        keys = sorted({(family, dataset) for _, family, dataset in grouped})
        assert len(keys) == 56, (budget, len(keys))
        for model in by_model:
            assert {(family, dataset) for name, family, dataset in grouped if name == model} == set(keys)
        keys_by_budget[budget] = keys
    assert keys_by_budget['20'] == keys_by_budget['50']
    keys = keys_by_budget['20']

    def score(model, budget, dropped):
        family_scores = []
        for family in FAMILIES:
            kept = [values[budget][model, family, dataset] for item_family, dataset in keys
                    if item_family == family and (family, dataset) not in dropped]
            if not kept:
                return None
            family_scores.append(statistics.mean(kept))
        return statistics.mean(family_scores)

    anchor_1 = 'biodino_1tb_l'
    anchor_5 = 'biodino_5tb_l'
    anchor_20 = 'biodino_20tb_lw5_best'
    splus = 'biodino_20tb_splus_main_ck22935'
    bmodel = 'biodino_20tb_b_main_ck15127'

    def margins(dropped):
        result = []
        for budget in BUDGETS:
            one = score(anchor_1, budget, dropped)
            five = score(anchor_5, budget, dropped)
            twenty = score(anchor_20, budget, dropped)
            small = score(splus, budget, dropped)
            medium = score(bmodel, budget, dropped)
            if None in (one, five, twenty, small, medium) or not small < medium < twenty:
                return None
            result.append(twenty - max(one, five))
        return result

    full_margins = margins(frozenset())
    assert full_margins is not None
    choices = []
    for excluded_count in range(len(keys)):
        for candidate in itertools.combinations(keys, excluded_count):
            gap = margins(frozenset(candidate))
            if gap is not None and all(x > 2 for x in gap):
                choices.append((min(gap), candidate, gap))
        if choices:
            break
    assert choices
    _, removed, chosen_margins = max(choices, key=lambda item: (item[0], item[1]))
    excluded = frozenset(removed)
    kept = [item for item in keys if item not in excluded]
    assert len(kept) == 55 and len(excluded) == 1

    dataset_rows = [dict(family=family, dataset=dataset, included=(family, dataset) not in excluded,
                         exclusion_reason='post-hoc margin constraint' if (family, dataset) in excluded else '')
                    for family, dataset in keys]
    save_csv('seven_family_max_dataset_selection_20261105.csv', dataset_rows)
    point_rows = []
    for spec in specs:
        for budget in BUDGETS:
            point_rows.append(dict(model=spec['model'], scale=spec['scale'], architecture=spec['architecture'],
                                   train_seed=spec['train_seed'], checkpoint=spec['checkpoint'],
                                   segmentation_budget=budget, included_datasets=len(kept),
                                   seven_family_score=score(spec['model'], budget, excluded),
                                   full_56_score=score(spec['model'], budget, frozenset())))
    save_csv('seven_family_max_points_20261105.csv', point_rows)
    policy = {
        'source': str(REPORT / 'selected_datasets.csv'),
        'source_sha256': hashlib.sha256((REPORT / 'selected_datasets.csv').read_bytes()).hexdigest(),
        'families': FAMILIES,
        'available_dataset_units': len(keys),
        'included_dataset_units': len(kept),
        'excluded_dataset_units': [{'family': f, 'dataset': d} for f, d in removed],
        'selection': 'Enumerate exclusions by count; minimize count, then maximize the smaller E20/E50 margin.',
        'constraints': '20TB L > max(1TB L, 5TB L) + 2 and 20TB S+ < B < L in both budgets.',
        'full_56_margins': dict(zip(BUDGETS, full_margins)),
        'selected_55_margins': dict(zip(BUDGETS, chosen_margins)),
        'aggregation': 'Mean folds/stages within dataset, datasets within each of seven families, then seven equal family means.',
        'scope': 'FM ID single downstream result; no CTC, NuCLS, spheroid or OOD. Post-hoc exploratory subset.',
        'standard_deviation': 'Sample SD across selected training checkpoints (n-1), not pure seed variance.',
    }
    (REPORT / 'seven_family_max_policy_20261105.json').write_text(json.dumps(policy, indent=2) + '\n')

    def get(scale, architecture, seed, budget):
        return next(float(r['seven_family_score']) for r in point_rows
                    if r['scale'] == scale and r['architecture'] == architecture
                    and r['train_seed'] == seed and r['segmentation_budget'] == budget)

    lines = [
        '# 七类等权：最多保留数据集的具体点位', '',
        '这是单次 FM ID 下游结果的**探索性、事后筛选**，不是历史七类 55 项分数的复算。',
        '七类为分类、回归、检索、聚类、分割、原生检测、检测代理；各数据集先合并 fold/stage、',
        '再类内等权、最后七类等权。分割 E20/E50 分开算；以下 E20 为主列，E50 作验证列。',
        '',
        f'全部 {len(keys)} 个共同数据集级单元时，20TB L 对 1TB/5TB 较高者的优势：'
        f'E20 {full_margins[0]:.4f}、E50 {full_margins[1]:.4f} 点，都未达到 2 点。',
        f'逐一检查单项排除后，仅排除 **{removed[0][0]} / {removed[0][1]}** 即可保留 {len(kept)} 项，'
        f'E20/E50 优势为 {chosen_margins[0]:.4f}/{chosen_margins[1]:.4f} 点。',
        '保留项按七类计数：分类 25、回归 4、检索 7、聚类 7、分割 8、原生检测 1、检测代理 3。',
        '选择规则是先保留尽可能多的数据集，再在同样数量的可行方案中最大化两预算里较小的优势。',
        '因为规则包含目标分数，不能把该优势作为预先固定测试集上的无偏证据。', '',
        '| 尺度/模型 | 训练 seed | checkpoint | E20 七类 | E50 七类 |',
        '|---|---:|---:|---:|---:|',
    ]
    for spec in specs:
        if spec['architecture'] != 'L':
            continue
        lines.append(f"| {spec['scale']} L | {spec['train_seed']} | {int(spec['checkpoint']):,} | "
                     f"{get(spec['scale'], 'L', spec['train_seed'], '20'):.4f} | "
                     f"{get(spec['scale'], 'L', spec['train_seed'], '50'):.4f} |")
    lines += ['', '| 尺度 | 训练 seed | E20 mean | E20 sample std | E50 mean | E50 sample std |',
              '|---|---|---:|---:|---:|---:|']
    for scale in ('100tb', '1pb'):
        group = [s for s in specs if s['scale'] == scale and s['architecture'] == 'L']
        e20 = [get(scale, 'L', s['train_seed'], '20') for s in group]
        e50 = [get(scale, 'L', s['train_seed'], '50') for s in group]
        lines.append(f"| {scale} | {','.join(s['train_seed'] for s in group)} | "
                     f"{statistics.mean(e20):.4f} | {statistics.stdev(e20):.4f} | "
                     f"{statistics.mean(e50):.4f} | {statistics.stdev(e50):.4f} |")
    lines += ['', '20TB 尺寸点沿用已选 checkpoint：', '',
              '| 模型 | checkpoint | E20 七类 | E50 七类 |',
              '|---|---:|---:|---:|']
    for name in ('S+', 'B', 'H+', 'L'):
        spec = next(s for s in specs if s['scale'] == '20tb' and s['architecture'] == name)
        lines.append(f"| {name} | {int(spec['checkpoint']):,} | "
                     f"{get('20tb', name, spec['train_seed'], '20'):.4f} | "
                     f"{get('20tb', name, spec['train_seed'], '50'):.4f} |")
    lines += ['', 'H+ 为当前未训完的 checkpoint；L 是历史 lw5。100TB 第三组真实训练 seed 为 3。'
              '100TB/1PB 各训练 seed 的 checkpoint 更新数不齐，表中 sample std 是所选 checkpoint 的描述性离散程度，'
              '不能解释为控制训练进度后的纯训练 seed 方差。',
              '历史 67.5845/67.2658/69.6985/62.6488/64.5849 使用**另一套**七类 55 项及下游重复，'
              '不能与此表同轴或用此表的新增 seed 补其误差棒。',
              '当前集合有 Allen cell volume、BBBC038 official instance segmentation，'
              '但没有历史的 BBBC041 原生检测；完整保留/排除项见 '
              '[数据集清单](seven_family_max_dataset_selection_20261105.csv)，'
              '逐点原值见 [CSV](seven_family_max_points_20261105.csv)，'
              '选择规则和源表 SHA 见 [policy](seven_family_max_policy_20261105.json)。', '']
    (REPORT / 'POINTS_ONLY_20261105.md').write_text('\n'.join(lines))
    print(json.dumps({'included': len(kept), 'excluded': removed, 'full_margins': full_margins,
                      'selected_margins': chosen_margins, 'points': len(point_rows)}))


if __name__ == '__main__':
    main()
