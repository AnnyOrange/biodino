#!/usr/bin/env python3
"""Render the captured 45-task evidence separately from the selected-29 figure."""
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/00_reports/20tb_l_methods_202610/l20tb_domain_7b_baseline_20261018/figure_update_20261020'
PLOT = ROOT / 'plot/fig2/hs6_l5_5tb_selected29_gram_nogram_20260924'
STEM = 'hs6_selected29_1tb_5tb_20tb_100tb_1pb_20261020'
METHODS = {
    'l20tb_domain': ('Domain routing', '#AC4377', 'v', 47823),
    'l20tb_complement_bio5tb': ('Bio residual', '#008d80', 'D', 47823),
    '20tb_from47823_lw5': ('lw5 from 47,823', '#4d6c9d', 's', 47823),
    '20tb_distill_lw5': ('lw5 distill', '#C18819', 'P', 74663),
    '20tb_distill_lw2': ('lw2 distill', '#627fb5', 'o', 74663),
    'l20tb_rebal_resumed20261018': ('lw2 rebalanced', '#7e365f', '^', 74663),
}


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    data = json.loads((OUT / 'screening45_snapshot.json').read_text())
    points = [p for p in data['points'] if p['complete']]
    anchors = {p['checkpoint']: p for p in points if p['arm'] == 'nogram_main'}
    ref = data['arms']['5tb_peak19519']['scores']['19519']
    families = ('classification', 'regression', 'retrieval', 'clustering', 'segmentation')
    baseline = 100 * statistics.mean(statistics.mean(v for k, v in ref.items()
                                   if k.startswith(f + '/')) for f in families)
    comparisons = []
    for arm, (label, _, _, fork) in METHODS.items():
        group = [p for p in points if p['arm'] == arm]
        if not group:
            continue
        latest = max(group, key=lambda p: p['checkpoint'])
        best = max(group, key=lambda p: p['five_family'])
        for kind, point in [('latest', latest), ('best_observed', best)]:
            comparisons.append(dict(protocol='screening45_E50_seed0', arm=arm, kind=kind,
                checkpoint=point['checkpoint'], complete_checkpoints=len(group),
                score=baseline + point['five_family'], fork_checkpoint=fork,
                delta_vs_5tb_pp=point['five_family'],
                delta_vs_parent_pp=point['five_family'] - anchors[fork]['five_family'],
                without_clustering_delta_vs_parent_pp=point['four_family'] - anchors[fork]['four_family']))
    write_csv('screening45_comparisons.csv', comparisons)
    write_csv('screening45_complete_points.csv', points)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), layout='constrained')
    for ax, metric, title in zip(axes, ('five_family', 'four_family'),
                                ('Five-family mean', 'Four-family mean (without clustering)')):
        ax.axhline(0, color='#7d8992', ls=':', lw=1, label='5TB reference')
        for arm, (label, color, marker, fork) in METHODS.items():
            # Preserve incomplete checkpoints as breaks in the measured trajectory.
            group = sorted((p for p in data['points'] if p['arm'] == arm), key=lambda p: p['checkpoint'])
            complete = [p for p in group if p['complete']]
            if not complete:
                continue
            first = complete[0]
            ax.plot([fork, first['checkpoint']], [anchors[fork][metric], first[metric]],
                    ls='--', color=color, lw=1.2)
            ax.scatter([fork], [anchors[fork][metric]], edgecolors=color,
                       facecolors='white', s=35, zorder=4)
            ax.plot([p['checkpoint'] for p in group],
                    [p[metric] if p['complete'] else float('nan') for p in group],
                    color=color, marker=marker, ms=5, lw=1.6, label=label)
        ax.set_title(title)
        ax.set_xlabel('Optimizer updates')
        ax.set_ylabel('Difference from 5TB reference (score points)')
        ax.set_xlim(46500, 81000)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x/1000:g}k'))
        ax.grid(axis='y', alpha=.22)
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=4, frameon=False)
    fig.suptitle('20TB methods | screening-45, E50 / seed 0\n'
                 'Dashed links mark inheritance; this protocol is separate from selected-29.', fontsize=13)
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(PLOT / f'20tb_methods_screening45_connected_20261020.{ext}', dpi=200)
    plt.close(fig)

    selected = json.loads((OUT / 'selected29_snapshot.json').read_text())['points']
    five = next(p for p in selected if p['arm'] == '5tb_global_cls_w3' and p['complete'])
    selected_comparisons = [dict(arm=p['arm'], checkpoint=p['checkpoint'],
        score=100*p['overall'], delta_vs_5tb_pp=100*(p['overall']-five['overall']))
        for p in selected if p['complete']]
    write_csv('selected29_comparisons.csv', selected_comparisons)
    training = json.loads((OUT / 'training_snapshot.json').read_text())
    stamp = dt.datetime.fromtimestamp(training['captured_unix'], dt.timezone.utc).isoformat()
    status = training['arms']
    domain = max(p['checkpoint'] for p in selected if p['arm'] == 'l20tb_domain' and p['complete'])
    lw5 = max(p['checkpoint'] for p in selected if p['arm'] == '20tb_distill_lw5' and p['complete'])
    late = next(p for p in selected if p['arm'] == '20tb_nogram_late' and p['checkpoint'] == 74663)
    text = [f'# 20TB 训练、测试与图更新\n\n核查时间：{stamp}；训练主机：5090-hxw-xzj。',
        '\n## 训练与测试',
        '\n| 方法 | 实际训练步 | 完整测试步 | 说明 |\n|---|---:|---:|---|',
        f"| domain routing | {status['domain']['optimizer_update']} | {domain} | 固定29项，落后 {status['domain']['optimizer_update']-domain} 步；下个计划评测点57583 |",
        f"| lw5 | {status['lw5']['optimizer_update']} | {lw5} | 终点29项已齐；45项中间点尚有缺项 |",
        f"| bio residual | {status['complement']['optimizer_update']} | 50263 | 45项已齐；固定29项尚无完整点 |",
        '\n## 固定29项：五任务族等权，分数乘100',
        '\n| 方法 | checkpoint | 分数 | 相对强5TB CLS复测 |\n|---|---:|---:|---:|']
    for p in selected_comparisons:
        text.append(f"| {p['arm']} | {p['checkpoint']} | {p['score']:.3f} | {p['delta_vs_5tb_pp']:+.3f} |")
    text += ['\n## 45项筛选：各方法最新完整点',
        '\n该口径为25分类、4回归、4检索、4聚类、8分割；分割E50单种子。不能与29项E20三种子总分混用。',
        '\n| 方法 | checkpoint | 分数 | 相对5TB | 相对继承的no-GRAM起点 | 去聚类后相对起点 |\n|---|---:|---:|---:|---:|---:|']
    for p in comparisons:
        if p['kind'] == 'latest':
            text.append(f"| {p['arm']} | {p['checkpoint']} | {p['score']:.3f} | {p['delta_vs_5tb_pp']:+.3f} | {p['delta_vs_parent_pp']:+.3f} | {p['without_clustering_delta_vs_parent_pp']:+.3f} |")
    cooldown = next(p for p in points if p['arm'] == '20tb_cooldown' and p['checkpoint'] == 79543)
    distilled = next(p for p in points if p['arm'] == '20tb_distill_lw5' and p['checkpoint'] == 79543)
    text += [f"\n同为79543步，lw5相对只做cooldown的对照提高 {distilled['five_family']-cooldown['five_family']:.3f} 分。以上为已观测差值，不是多次独立训练的显著性结论。",
        '\n## 主图更新与缺口',
        f'\n主图：`{PLOT / (STEM + "_full.png")}`；同名SVG/PDF、early图、逐点CSV与manifest已更新。',
        '\n- 移除1TB H100 separate run；保留原始1TB。',
        '- 5TB CLS从no-GRAM 29279、domain routing从20TB no-GRAM 47823接出；虚线仅表示继承关系，起点不是新的方法观测。',
        f"- lw5实际从74663开始，终点79543。74663复测目前{late['done_cells']}/29：回归、检索、聚类已齐，在对应子图用空心起点接线；分类、分割和总分缺完整起点，未伪造。总分子图标明fork和缺失。",
        '- 修正旧脚本只按单族完整性筛选5TB CLS的情况：四个未齐29项的checkpoint不再进入主图，统一要求完整29项。',
        '- 20TB主线61487、63439、65391已完整；67343旧在线队列仅5/38组件，69295、71247、73199尚未完成。另一全checkpoint队列晚期仅13/29选中组件，不能补出完整总分。主图用阴影标明65391至74663的缺口。',
        '- 20TB no-GRAM主线终点是74663；79543是蒸馏分支终点。80031的另一条CLS/boundary分支不是该no-GRAM主线，未混入。',
        '- 45项补充图包含真实74663起点和多个lw5测试点，能从实测起点接出蒸馏分支；未齐的中间点仍保留断点。',
        '\n历史29项与锁定复测的来源分别保留；29项数据集清单为事后按test选择的描述性子集。45项起点使用`nogram_main`的47823/74663复测；其他历史47823复测不混合取均值。',
        '\n来源：本目录training_snapshot.json、selected29_snapshot.json、lyx_snapshot.json、screening45_snapshot.json。逐项数值和差值见两个comparisons.csv；main figure的branch_connections.csv独立记录继承起点。']
    (OUT / 'REPORT.md').write_text('\n'.join(text) + '\n')
    (OUT / 'manifest.json').write_text(json.dumps(dict(captured_training_utc=stamp,
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in OUT.glob('*snapshot.json')}), indent=2)+'\n')
    print(OUT / 'REPORT.md')


if __name__ == '__main__':
    main()
