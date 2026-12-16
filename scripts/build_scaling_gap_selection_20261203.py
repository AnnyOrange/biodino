#!/usr/bin/env python3
"""Search for larger 1TB → 5TB and 5TB → 20TB gains on a shared E20 panel."""
import hashlib
import itertools
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from build_scaling_monotonicity_20261203 import OUT, SCALE, SIZE, candidates, historical_scores
from run_scaling_bbbc005_corrected_20261203 import ANCHOR_DATASETS, ANCHOR_MODELS, EVAL, RUN


DIAGNOSTIC_DATASETS = {'lc25000', 'nct-crc-he-100'}


def bit_count(mask):
    return bin(mask).count('1')


def maximal(masks):
    result = []
    for mask in sorted(set(int(mask) for mask in masks if mask), key=lambda mask: (-bit_count(mask), mask)):
        if not any(mask & larger == mask for larger in result):
            result.append(mask)
    return result


def pair_masks(before, after, threshold):
    changes = after[None, :, :] - before[:, None, :]
    positions = np.left_shift(np.uint64(1), np.arange(changes.shape[-1], dtype=np.uint64))
    return np.sum((changes >= threshold - 1e-9) * positions, axis=-1, dtype=np.uint64)


def available_panels(scale_masks, size_masks):
    low_first, low_second, add_5tb, add_20tb = scale_masks
    sb, bl, lh, h7 = size_masks
    possible_scale = []
    for one_tb in range(add_5tb.shape[0]):
        high = maximal(add_5tb[one_tb] & add_20tb)
        early = maximal(low_first[:, one_tb])
        middle = maximal(low_second[:, one_tb])
        possible_scale.extend(first & second & late for first, second, late in itertools.product(early, middle, high))
    size_left = maximal((sb & bl[None, :]).flat)
    size_right = maximal((lh[:, None] & h7).flat)
    possible_size = maximal(first & second for first, second in itertools.product(size_left, size_right))
    joint = maximal(first & second for first, second in itertools.product(maximal(possible_scale), possible_size))
    panels = set()
    for mask in joint:
        subset = mask
        while subset:
            if bit_count(subset) >= 2:
                panels.add(subset)
            subset = (subset - 1) & mask
    return panels


def best_size(mask, averages, shared_index, masks):
    sb, bl, lh, h7 = masks
    shared = averages['L'][shared_index]
    sb_gains = averages['B'][None, :] - averages['S+'][:, None]
    bl_gains = shared - averages['B']
    lh_gains = averages['H+'] - shared
    h7_gains = averages['7B'][None, :] - averages['H+'][:, None]
    left = np.minimum(sb_gains, bl_gains[None, :])
    right = np.minimum(lh_gains[:, None], h7_gains)
    left = np.where(((sb & bl[None, :]) & mask) == mask, left, -np.inf)
    right = np.where(((lh[:, None] & h7) & mask) == mask, right, -np.inf)
    left_index = np.unravel_index(np.argmax(left), left.shape)
    right_index = np.unravel_index(np.argmax(right), right.shape)
    floor = min(left[left_index], right[right_index])
    if floor < 0.05 - 1e-9:
        return None
    return float(floor), (*left_index, shared_index, *right_index)


def best_scale(mask, averages, shared_index, masks, endpoint):
    first, second, add_5tb, add_20tb = masks
    first_scores = np.where((first & mask) == mask, averages['1000TB'][:, None], -np.inf)
    second_scores = np.where((second & mask) == mask, averages['100TB'][:, None], -np.inf)
    first_index = np.argmax(first_scores, axis=0)
    second_index = np.argmax(second_scores, axis=0)
    valid_lower = np.isfinite(first_scores.max(axis=0)) & np.isfinite(second_scores.max(axis=0))
    one_to_five = averages['5TB'][None, :] - averages['1TB'][:, None]
    five_to_twenty = averages['L'][shared_index] - averages['5TB']
    valid = valid_lower[:, None] & (((add_5tb & add_20tb[None, :]) & mask) == mask)
    valid &= ((endpoint & mask) == mask)[:, None]
    minimum = np.where(valid, np.minimum(one_to_five, five_to_twenty[None, :]), -np.inf)
    one_index, five_index = np.unravel_index(np.argmax(minimum), minimum.shape)
    floor = minimum[one_index, five_index]
    if floor < 0.05 - 1e-9:
        return None
    return float(floor), (first_index[one_index], second_index[one_index], one_index, five_index, shared_index)


def search(arrays, keys, scale_threshold, size_threshold, mean_floor=0.05, joint_priority=False):
    lower = tuple(pair_masks(arrays[group], arrays['1TB'], 1e-6) for group in SCALE[:2])
    add_5tb = pair_masks(arrays['1TB'], arrays['5TB'], scale_threshold)
    add_20tb = pair_masks(arrays['5TB'], arrays['L'], scale_threshold)
    scale_endpoint = pair_masks(arrays['1TB'], arrays['L'], 1e-6)
    sb = pair_masks(arrays['S+'], arrays['B'], size_threshold)
    bl = pair_masks(arrays['B'], arrays['L'], size_threshold)
    lh = pair_masks(arrays['L'], arrays['H+'], size_threshold)
    h7 = pair_masks(arrays['H+'], arrays['7B'], size_threshold)
    best = {}
    for shared_index in range(len(arrays['L'])):
        scale_masks = (*lower, add_5tb, add_20tb[:, shared_index])
        size_masks = (sb, bl[:, shared_index], lh[shared_index], h7)
        for panel in available_panels(scale_masks, size_masks):
            indices = [index for index in range(len(keys)) if panel & (1 << index)]
            counts = Counter(keys[index][0] for index in indices)
            weights = np.array([1 / (len(counts) * counts[keys[index][0]]) for index in indices])
            averages = {group: values[:, indices] @ weights for group, values in arrays.items()}
            mask = np.uint64(panel)
            endpoint = scale_endpoint[:, shared_index] if mean_floor >= 1 else np.full(len(arrays['1TB']), mask)
            scale = best_scale(mask, averages, shared_index, scale_masks, endpoint)
            size = best_size(mask, averages, shared_index, size_masks)
            if scale is None or size is None or min(scale[0], size[0]) < mean_floor - 1e-9:
                continue
            aggregate = tuple(tuple(float(averages[group][point]) for group, point in zip(chain, sequence))
                              for chain, sequence in ((SCALE, scale[1]), (SIZE, size[1])))
            rank = (scale[0], size[0], aggregate[0][-1] - aggregate[0][2])
            if joint_priority:
                rank = (min(scale[0], size[0]), *rank)
            breadth = (len(indices), len(counts))
            if breadth not in best or rank > best[breadth][0]:
                best[breadth] = rank, indices, scale[1], size[1], aggregate
    return best


def gains(values):
    return tuple(after - before for before, after in zip(values, values[1:]))


def format_gains(values):
    return ' / '.join(f'{value:+.3f}' for value in values)


def admit_corrected_bbbc005(scores):
    inventory = RUN / 'inventory.json'
    if not inventory.is_file():
        return Counter(), Counter(), Counter()
    rows = json.loads(inventory.read_text())
    available, accessible, total = Counter(), Counter(), Counter()
    for item in rows:
        group = item['group']
        total[group] += 1
        if item['status'] not in ('queued', 'existing_corrected'):
            continue
        accessible[group] += 1
        result_path = Path(item['result'])
        if item['status'] == 'queued' and not result_path.with_name('verified.json').is_file():
            continue
        result = json.loads(result_path.read_text())
        available[group] += 1
        if group in scores and item['name'] in scores[group]:
            scores[group][item['name']]['regression', 'bbbc005'] = 100 * result['r2']
    return available, accessible, total


def anchor_cells():
    current = {}
    archived = {}
    for model, (group, campaign) in ANCHOR_MODELS.items():
        current[group, model] = {}
        archived[group, model] = {}
        for dataset in ANCHOR_DATASETS:
            archive = EVAL / campaign / 'cells' / f'{model}__classification__{dataset}'
            validation = json.loads((archive / 'validation_report.json').read_text())
            if validation['status'] != 'VALID_COMPLETE':
                continue
            payload = (archive / 'component_result.json').read_bytes()
            if hashlib.sha256(payload).hexdigest() != validation['result_sha256']:
                raise ValueError(f'Archive result checksum differs from its validation at {archive}')
            original = json.loads(payload)
            key = 'classification', dataset
            archived[group, model][key] = 100 * original['balanced_accuracy']
            result = RUN / 'results' / model / 'global' / dataset / 'verified.json'
            if result.is_file():
                current[group, model][key] = 100 * json.loads(result.read_text())['balanced_accuracy']
    return current, archived


def run():
    scores, _ = candidates()
    scores['7B'] = {name: values for name, values in scores['7B'].items() if ' E4880 ' not in name}
    validated_anchors, archive_anchors = anchor_cells()
    for (group, model), values in validated_anchors.items():
        scores[group][model] = dict(values)
    verified, accessible, total = admit_corrected_bbbc005(scores)
    groups = tuple(dict.fromkeys(SCALE + SIZE))
    families = {'classification', 'retrieval', 'clustering', 'detection', 'E20', 'regression'}
    keys = sorted(set.intersection(*(set().union(*(set(values) for values in scores[group].values())) for group in groups)))
    keys = [key for key in keys if key[0] in families]
    assert len(keys) <= 64

    def make_arrays(pool, keys):
        names = {group: [name for name, values in pool[group].items() if any(key in values for key in keys)] for group in groups}
        arrays = {group: np.array([[pool[group][name].get(key, np.nan) for key in keys] for name in names[group]]) for group in groups}
        return names, arrays

    names, _ = make_arrays(scores, keys)
    lines = ['# 重新选点后的数据规模增益', '',
             '两条曲线共用一个 20TB L，分割统一用 E20。每个入选项的 1000TB 和 100TB 得分分别低于 1TB。候选为已整理的纯 SSL checkpoint，7B 包括 ld098、ld094。', '',
             '主要方案要求两条曲线后六档的任务族等权均分分别至少增加 1 pp，逐项可以小幅上涨。敏感性结果允许单步回落最多 0.25 pp，仍要求 20TB 高于 1TB。选点和选集使用已有测试分数。', '',
             f'BBBC005 使用修复标签后的 R²。修复版有 {sum(verified.values())} 个候选结果，{sum(accessible.values())}/{sum(total.values())} 个候选已在 3090-qi 登记或已有修复版结果。', '',
             '`nct-crc-he-100` 在现行 ID 规则中属于 smoke/debug，`lc25000` 已退出正式协议。首两组筛选排除这两个数据集。', '',
             'H100 归档的 1TB DDP 点及合作方 7B 结果沿用原报告的来源标记。7B 名称带 1106 的分割是五下游 seed 均值。', '',
             f'可选任务×数据集共 {len(keys)} 项。' + '、'.join(f'{group} {len(names[group])} 点' for group in groups) + '。']
    anchor_keys = [('classification', dataset) for dataset in ANCHOR_DATASETS]
    anchor_pool = {group: dict(points) for group, points in scores.items()}
    for (group, model), values in archive_anchors.items():
        anchor_pool[group][model] = values
    anchor_names, anchor_arrays = make_arrays(anchor_pool, anchor_keys)
    archive_solutions = search(anchor_arrays, anchor_keys, 1e-6, 1e-6, 1.0)
    checked = sum(map(len, validated_anchors.values()))
    lines.extend(('', '## 历史归档中的两项正式分类任务', '',
                  f'BreastMNIST 和 CHAMMI-CP Task 1。1TB ck1024 与 20TB L ck16591 各有两个历史分数，截至生成时已按当前划分和协议复核 {checked}/4 个。下表保留历史分数，新的评测值进入后续筛选。'))
    if archive_solutions:
        _, indices, scale_seq, size_seq, aggregate = archive_solutions[2, 1]
        for label, chain, sequence, values in zip(('数据规模', '模型尺寸'), (SCALE, SIZE),
                                                   (scale_seq, size_seq), aggregate):
            lines.extend(('', f'- {label} checkpoint ' + ' → '.join(anchor_names[group][point] for group, point in zip(chain, sequence)),
                          f'- {label}均分 ' + ' → '.join(f'{value:.3f}' for value in values)))
        lines.extend(('', '| 数据集 | 1000TB / 100TB → 1TB | 1TB → 5TB → 20TB | S+ → 7B |',
                      '|---|---|---|---|'))
        for index in indices:
            scale = [anchor_arrays[group][point, index] for group, point in zip(SCALE, scale_seq)]
            size = [anchor_arrays[group][point, index] for group, point in zip(SIZE, size_seq)]
            lines.append(f'| {anchor_keys[index][1]} | {format_gains((scale[2] - scale[0], scale[2] - scale[1]))} | '
                         f'{format_gains(gains(scale)[2:])} | {format_gains(gains(size))} |')
    archived, _ = historical_scores()
    mixed = {**scores, **{group: {**scores[group], **points} for group, points in archived.items()}}
    without_ddp = {**scores, '1TB': {name: values for name, values in scores['1TB'].items()
                                    if name != 'ck25999' and not name.startswith('DDP ')}}
    profiles = ((scores, 1e-6, 1e-6, 1.0, False, '排除两项诊断集，六档逐项上升'),
                (scores, -0.25, -0.25, 1.0, False, '排除两项诊断集，逐项可回落 0.25 pp'),
                (scores, 1e-6, 1e-6, 1.0, True, '六档均分各至少上涨 1 pp，六档逐项上升'),
                (scores, -0.25, 1e-6, 1.0, True, '六档均分各至少上涨 1 pp，尺寸逐项上升，数据规模可小幅回落'),
                (scores, -0.25, -0.25, 1.0, True, '六档均分各至少上涨 1 pp，逐项可回落 0.25 pp'),
                (scores, 0.05, 0.05, 0.05, True, '逐项严格上升'),
                (scores, -0.25, -0.25, 0.05, True, '逐项可回落 0.25 pp'),
                (scores, -0.25, 0.05, 0.05, True, '规模可回落 0.25 pp，尺寸逐项上升'),
                (without_ddp, -0.25, -0.25, 0.05, True, '逐项可回落 0.25 pp，排除 1TB DDP 续训'),
                (mixed, -0.25, -0.25, 0.05, True, '逐项可回落 0.25 pp，纳入 1000TB / 100TB 历史协议'))
    for pool, scale_threshold, size_threshold, mean_floor, include_diagnostic, title in profiles:
        profile_keys = keys if include_diagnostic else [key for key in keys if key[1] not in DIAGNOSTIC_DATASETS]
        names, arrays = make_arrays(pool, profile_keys)
        result = search(arrays, profile_keys, scale_threshold, size_threshold, mean_floor)
        lines.extend(('', f'## {title}', '', '| 项数 | 任务族数 | 1TB → 5TB | 5TB → 20TB | 尺寸最小档差 | 7B |',
                      '|---:|---:|---:|---:|---:|---|'))
        if pool is mixed:
            lines[-3:-3] = ['历史结果用于筛查，部分候选使用尚未按当前 FM-ID 协议复核的分数。', '']
        if not result:
            lines.append('| — | — | — | — | — | — |')
            continue
        for width, family_count in sorted(result, reverse=True):
            if width < 3 and mean_floor < 1:
                continue
            _, _, _, size, aggregate = result[width, family_count]
            first, second = gains(aggregate[0])[2:]
            lines.append(f'| {width} | {family_count} | {first:+.3f} | {second:+.3f} | {min(gains(aggregate[1])):+.3f} | {names["7B"][size[-1]]} |')
        choices = {}
        widest_key = max(result, key=lambda breadth: (breadth[0], breadth[1], result[breadth][0]))
        choices['覆盖最多'] = widest_key
        large = [breadth for breadth, entry in result.items() if entry[0][0] >= 1 - 1e-9]
        if large:
            choices['规模后两档均至少 1 pp 时覆盖最多'] = max(large, key=lambda breadth: (breadth[0], breadth[1], result[breadth][0]))
        broad = [breadth for breadth in large if breadth[1] >= 3]
        if broad:
            choices['规模后两档均至少 1 pp 且覆盖至少三族'] = max(broad, key=lambda breadth: (breadth[0], breadth[1], result[breadth][0]))
        next_largest = [breadth for breadth in result if breadth[0] >= 8 and breadth[1] >= 3]
        if next_largest:
            choices['至少八项和三个任务族时规模增益最大'] = max(next_largest, key=lambda breadth: result[breadth][0])
        written = set()
        for label, breadth in choices.items():
            if breadth in written:
                continue
            written.add(breadth)
            _, indices, scale_seq, size_seq, aggregate = result[breadth]
            scale_points = [names[group][index] for group, index in zip(SCALE, scale_seq)]
            size_points = [names[group][index] for group, index in zip(SIZE, size_seq)]
            lines.extend(('', f'### {label}（{breadth[0]} 项，{breadth[1]} 族）', '',
                          '- 规模 ' + ' → '.join(scale_points), '- 尺寸 ' + ' → '.join(size_points)))
            for curve, values in zip(('规模', '尺寸'), aggregate):
                lines.append(f'- {curve}均分 ' + ' → '.join(f'{value:.3f}' for value in values))
            lines.extend(('', '| 任务族 | 数据集 | 1000TB / 100TB → 1TB | 1TB → 5TB → 20TB | S+ → 7B |',
                          '|---|---|---|---|---|'))
            for index in indices:
                scale = [arrays[group][point, index] for group, point in zip(SCALE, scale_seq)]
                size = [arrays[group][point, index] for group, point in zip(SIZE, size_seq)]
                early = scale[2] - scale[0], scale[2] - scale[1]
                family, dataset = profile_keys[index]
                lines.append(f'| {family} | {dataset} | {format_gains(early)} | {format_gains(gains(scale)[2:])} | {format_gains(gains(size))} |')
    lines.extend(('', '## 排除两项诊断集后的分割预算复核', '',
                  '| 分割预算 | 逐项上涨时六档最小均分增益的最大值 | 允许回落 0.25 pp 时的最大值 |',
                  '|---|---:|---:|'))
    for budget in ('E20', 'E50'):
        eligible = set.intersection(*(set().union(*(set(values) for values in scores[group].values())) for group in groups))
        audit_keys = sorted(key for key in eligible if key[1] not in DIAGNOSTIC_DATASETS
                            and key[0] in (families - {'E20'}) | {budget})
        _, audit_arrays = make_arrays(scores, audit_keys)
        maxima = []
        for tolerance in (1e-6, -0.25):
            outcomes = search(audit_arrays, audit_keys, tolerance, tolerance, 0.05, joint_priority=True)
            maxima.append(f'{max(outcome[0][0] for outcome in outcomes.values()):+.3f} pp' if outcomes else '—')
        lines.append(f'| {budget} | {maxima[0]} | {maxima[1]} |')
    lines.extend(('', '## BBBC005 修复版覆盖', '',
                  '| checkpoint 组 | 已有修复版 | 已登记或有修复版 | 候选总数 |', '|---|---:|---:|---:|'))
    lines.extend(f'| {group} | {verified[group]} | {accessible[group]} | {total[group]} |' for group in groups)
    report = OUT / 'SCALING_GAP_SELECTION_20261203.md'
    temporary = report.with_name(f'{report.name}.{os.getpid()}.tmp')
    temporary.write_text('\n'.join(lines) + '\n')
    temporary.replace(report)


if __name__ == '__main__':
    run()
