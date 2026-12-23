#!/usr/bin/env python3
"""Plot measured screening trajectories with fixed dataset inventories.

Reads a captured lyx snapshot and refreshes local results. Aggregate points
require all 11 lanes and all 48 reference metrics. Per-family plots may show a
completed family from an otherwise incomplete point, using a hollow marker.
"""
import csv
import datetime as dt
import json
import math
from pathlib import Path
import statistics as st
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from score_cooldown_arms_20261013 import parse_fleet

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / 'outputs/00_reports/20tb_l_methods_202610/l20tb_domain_7b_baseline_20261018'
OUT = CONTROL / 'curves_20261019'
BASE = ROOT / 'outputs/01_training_runs/cooldown_20261013/eval_root'
FAMILIES = ('classification', 'regression', 'retrieval', 'clustering', 'segmentation')
LABELS = dict(classification='分类 · 25项', regression='回归 · 4项',
              retrieval='检索 · 4项', clustering='聚类 · 4项',
              segmentation='分割 · 8项', detection='检测代理 · 3项（不计入总分）')
LANES = dict(classification={f'classification_{x}' for x in 'abcd'},
             regression={'regression'}, retrieval={'retrieval'}, clustering={'retrieval'},
             segmentation={f'segmentation_{x}' for x in 'abcd'}, detection={'detection'})
STYLE = {
    '20tb_from47823_lw5': ('旧 lw5：追加4,880步', '#3d6ba7', 'o'),
    'l20tb_domain': ('新：领域路由', '#9a5dba', '^'),
    'l20tb_complement_bio5tb': ('新：互补生物残差', '#008d80', 'D'),
    '20tb_distill_lw5': ('旧 lw5', '#e17b30', 'o'),
    '20tb_distill_lw2': ('旧 lw2', '#627fb5', 's'),
    '20tb_rebal_distill_lw2': ('旧 lw2 + 重平衡', '#b45589', '^'),
    'l20tb_rebal_resumed20261018': ('lw2重平衡续训', '#7e365f', 'P'),
    '20tb_cooldown': ('只做冷却', '#9299a2', 'v'),
}
EARLY = ['20tb_from47823_lw5', 'l20tb_domain', 'l20tb_complement_bio5tb']
LATE = ['20tb_distill_lw5', '20tb_distill_lw2', '20tb_rebal_distill_lw2',
        'l20tb_rebal_resumed20261018', '20tb_cooldown']


def capture_local():
    roots = {a: BASE/a/'results' for a in
             ['5tb_peak19519', '20tb_from47823_lw5', '20tb_distill_lw2',
              '20tb_selfread', '20tb_scv_p05']}
    roots.update({a: ROOT/'outputs/02_eval_runs/l20tb_domain_online_20261018'/a/'results'
                  for a in EARLY[1:]})
    roots['nogram_main'] = ROOT/'outputs/02_eval_runs/20tb_completed_sparse_20261016/arms/nogram_main/results'
    arms = {}
    for arm, root in roots.items():
        scores = parse_fleet(root)
        state = {}
        for ck in scores:
            done = [p.stem.split('__', 1)[1] for p in
                    (root/'_state/done').glob(f'ckpt_{ck}__*.json')]
            state[str(ck)] = dict(done=len(done), done_lanes=done,
                terminal=len(list((root/'_state/terminal').glob(f'ckpt_{ck}__*.json'))))
        arms[arm] = dict(root=str(root), state=state,
            scores={str(ck): {'/'.join(k): v for k, v in cells.items()} for ck, cells in scores.items()})
    snapshot = dict(captured=time.time(), arms=arms)
    (OUT/'local_snapshot.json').write_text(json.dumps(snapshot, indent=2)+'\n')
    assert arms['nogram_main']['scores'], 'Missing no-GRAM anchor results'
    return snapshot


def calculate(arms):
    ref = arms['5tb_peak19519']['scores']['19519']
    assert len(ref) == 48
    rows, dataset_rows = [], []
    for arm, data in arms.items():
        for ck, cells in sorted(data['scores'].items(), key=lambda x: int(x[0])):
            state = data['state'].get(ck, {})
            inventory_ok = set(ref).issubset(cells) and all(math.isfinite(cells[k]) for k in ref)
            complete = inventory_ok and state.get('done') == 11 and state.get('terminal', 0) == 0
            r = dict(arm=arm, checkpoint=int(ck), done_lanes=state.get('done', 0),
                     complete=complete, five_family=None, four_family=None)
            for family in (*FAMILIES, 'detection'):
                expected = {k for k in ref if k.startswith(family+'/')}
                present = expected.intersection(cells)
                family_done = complete or LANES[family].issubset(state.get('done_lanes', []))
                ready = family_done and present == expected and all(math.isfinite(cells[k]) for k in expected)
                r[family] = 100*st.mean(cells[k]-ref[k] for k in expected) if ready else None
                for k in sorted(present):
                    dataset_rows.append(dict(arm=arm, checkpoint=int(ck), metric=k,
                        value=cells[k], reference=ref[k], delta_pp=100*(cells[k]-ref[k]),
                        family_complete=ready, checkpoint_complete=complete))
            if complete:
                r['five_family'] = st.mean(r[f] for f in FAMILIES)
                r['four_family'] = st.mean(r[f] for f in FAMILIES if f != 'clustering')
            rows.append(r)
    return rows, dataset_rows


def setup():
    font = Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family': ['Droid Sans Fallback', 'DejaVu Sans'],
        'font.size': 11, 'axes.titlesize': 13, 'axes.labelsize': 10,
        'axes.unicode_minus': False, 'figure.facecolor': '#ffffff',
        'axes.facecolor': '#ffffff', 'axes.edgecolor': '#d8dee6',
        'text.color': '#233247', 'axes.labelcolor': '#526174',
        'xtick.color': '#526174', 'ytick.color': '#526174', 'pdf.fonttype': 42})


def base_axis(ax):
    ax.axhline(0, color='#8592a2', lw=1.1, ls='--', zorder=1)
    ax.grid(axis='y', color='#e9edf2', lw=.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.set_ylabel('相对强5TB的提升（分 / pp）')


def curve(ax, rows, arm, metric, origin=0):
    points = sorted((r for r in rows if r['arm'] == arm), key=lambda r: r['checkpoint'])
    label, color, marker = STYLE[arm]
    xs = [r['checkpoint']-origin for r in points]
    ys = [r[metric] if r[metric] is not None else np.nan for r in points]
    ax.plot(xs, ys, color=color, lw=2, zorder=3)
    for x, y, r in zip(xs, ys, points):
        if not math.isfinite(y):
            continue
        ax.scatter(x, y, s=55 if arm in EARLY[1:] else 28, marker=marker,
                   edgecolors=color, facecolors=color if r['complete'] else 'white',
                   linewidths=1.5, zorder=5 if arm in EARLY[1:] else 4)
    return Line2D([], [], color=color, marker=marker, lw=2, label=label)


def overview(rows, stamp):
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.5))
    fig.suptitle('20TB L：45项筛选的性能曲线（非29任务）', x=.07, y=.98, ha='left', fontsize=20, weight='bold')
    fig.text(.07, .938, f'固定参照：强5TB / 19519  ·  {stamp}  ·  25分类 + 4回归 + 4检索 + 4聚类 + 8分割', fontsize=11, color='#526174')
    for ax, metric, title in zip(axes[0], ['five_family', 'four_family'],
            ['A  从47823继续：五任务族均值', 'B  从47823继续：去掉聚类的四族均值']):
        base_axis(ax)
        handles = [curve(ax, rows, arm, metric, 47823) for arm in EARLY]
        ax.set_title(title, loc='left', pad=12)
        ax.set_xlim(200, 5400)
        ax.set_xlabel('从47823起新增的优化步数')
        ax.set_xticks([488, 976, 2440, 4880])
        ax.set_ylim(-.48, 1.35 if metric == 'five_family' else .72)
        for arm, offset in [('l20tb_domain', (24, -26)), ('l20tb_complement_bio5tb', (24, 9))]:
            r = next(r for r in rows if r['arm'] == arm and r['checkpoint'] == 48311)
            ax.annotate(f'{r[metric]:+.2f}', (488, r[metric]), xytext=offset,
                        textcoords='offset points', color=STYLE[arm][1], fontsize=11, weight='bold',
                        arrowprops=dict(arrowstyle='-', color=STYLE[arm][1], lw=.8))
        end = next(r for r in rows if r['arm'] == EARLY[0] and r['checkpoint'] == 52703)
        ax.annotate(f'{end[metric]:+.2f}', (4880, end[metric]), xytext=(7, 2),
                    textcoords='offset points', color=STYLE[EARLY[0]][1], fontsize=11)
        if metric == 'five_family':
            ax.legend(handles=handles, loc='upper left', fontsize=9, frameon=False)
            pending = next(r for r in rows if r['arm'] == 'l20tb_domain' and r['checkpoint'] == 50263)
            status = f'已完成，总分{pending["five_family"]:+.2f}' if pending['complete'] else f'{pending["done_lanes"]}/11组，暂不计总分'
            ax.text(.97, .05, f'领域路由 +2440步：{status}\n新方法均计划追加19,520步',
                    transform=ax.transAxes, ha='right', fontsize=9, color='#68778b')
        else:
            ax.text(.97, .95, '聚类可能放大总分波动\n四族均值用于辅助判断', transform=ax.transAxes,
                    ha='right', va='top', fontsize=10, color='#68778b')
    ax = axes[1, 0]
    base_axis(ax)
    handles = [curve(ax, rows, arm, 'five_family', 74663) for arm in LATE]
    ax.set_title('C  较晚分支：从74663继续的已有方案', loc='left', pad=12)
    ax.set_xlim(250, 5400)
    ax.set_xlabel('从74663起新增的优化步数（起点与上图不同）')
    ax.set_xticks([488, 1464, 2440, 4880])
    late_values = [r['five_family'] for r in rows if r['arm'] in LATE and r['complete']]
    ax.set_ylim(min(late_values)-.18, max(late_values)+.55)
    ax.legend(handles=handles, loc='upper left', fontsize=9, frameon=False, ncol=2)
    for arm, dy in [('20tb_distill_lw5', 8), ('20tb_distill_lw2', -10)]:
        r = next(r for r in rows if r['arm'] == arm and r['checkpoint'] == 79543)
        ax.annotate(f'{r["five_family"]:+.2f}', (4880, r['five_family']), xytext=(8, dy),
                    textcoords='offset points', color=STYLE[arm][1], fontsize=11)
    peak = max((r for r in rows if r['arm'] in LATE and r['complete']), key=lambda r: r['five_family'])
    ax.annotate(f'最高单点 {peak["five_family"]:+.2f}',
                (peak['checkpoint']-74663, peak['five_family']), xytext=(12, 12),
                textcoords='offset points', color=STYLE[peak['arm']][1], fontsize=10)
    ax = axes[1, 1]
    base_axis(ax)
    pts = sorted((r for r in rows if r['arm'] == 'nogram_main'), key=lambda r: r['checkpoint'])
    ax.plot([r['checkpoint'] for r in pts], [r['five_family'] for r in pts],
            color='#65758a', marker='o', markersize=7, ls=':', lw=2)
    for r in pts:
        ax.annotate(f'{r["five_family"]:+.2f}', (r['checkpoint'], r['five_family']),
                    xytext=(0, -22), textcoords='offset points', ha='center', fontsize=12, weight='bold')
    ax.set_title('D  no-GRAM：同一cpu2环境的两个复测点', loc='left', pad=12)
    ax.set_xlabel('累计优化步数')
    ax.set_xticks([47823, 74663])
    ax.set_xlim(44500, 78000)
    ax.set_ylim(-1.1, .55)
    ax.text(.04, .95, '47823 → 74663：五族均值下降约0.59分\n虚线只连接两个观测点，期间走势未知',
            transform=ax.transAxes, va='top', fontsize=10, color='#68778b')
    fig.text(.07, .043, '0线 = 本筛选中的强5TB。五族等权；另有3项检测代理不计总分。45项筛选的分数不能换算成selected-29分数。', fontsize=10)
    fig.text(.07, .018, '总分只用11/11组且指标齐全的点；缺失处断线，无平滑或外推。训练日程和历史运行环境有差异，图中差值不等于方法的净贡献。',
             fontsize=9, color='#68778b')
    fig.subplots_adjust(left=.07, right=.98, bottom=.12, top=.87, wspace=.23, hspace=.44)
    return fig


def family_figure(rows, stamp):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9))
    fig.suptitle('新方法：45项筛选的分族曲线（非29任务）', x=.065, y=.975, ha='left', fontsize=20, weight='bold')
    fig.text(.065, .93, f'均从47823继续训练  ·  相对本筛选中的强5TB  ·  {stamp}  ·  分割为E50', color='#526174')
    handles = []
    for ax, family in zip(axes.flat, (*FAMILIES, 'detection')):
        base_axis(ax)
        handles = [curve(ax, rows, arm, family, 47823) for arm in EARLY]
        ax.set_title(LABELS[family], loc='left', pad=10)
        ax.set_xlabel('新增优化步数')
        ax.set_xlim(150, 5400)
        ax.set_xticks([488, 2440, 4880])
        valid = [r[family] for r in rows if r['arm'] in EARLY and r[family] is not None]
        low, high = min(valid+[0]), max(valid+[0])
        pad = max(.2, (high-low)*.20)
        ax.set_ylim(low-pad, high+pad)
        d = next(r for r in rows if r['arm'] == 'l20tb_domain' and r['checkpoint'] == 50263)
        if d[family] is not None:
            ax.annotate(f'{d[family]:+.2f}', (2440, d[family]), xytext=(8, 9),
                        textcoords='offset points', color=STYLE['l20tb_domain'][1], fontsize=10)
    handles += [Line2D([], [], color='#68778b', marker='o', markerfacecolor='white',
                       lw=0, label='空心：该族已完成，整个点尚未评完')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52, .90), ncol=4,
               frameon=False, fontsize=10)
    fig.text(.065, .04, '每族必须完成固定数据集及对应评测组才画点；PanNuke须完成全部轮转。互补生物残差目前只有新增488步的观测点。', fontsize=10)
    fig.text(.065, .016, '旧lw5计划追加4,880步，新方法计划追加19,520步；日程与运行环境有差异。本图描述已观察到的效果，不作因果或收敛判断。',
             fontsize=9, color='#68778b')
    fig.subplots_adjust(left=.065, right=.98, bottom=.13, top=.81, hspace=.42, wspace=.27)
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    local = capture_local()
    remote = json.loads((OUT/'lyx_snapshot.json').read_text())
    arms = dict(remote['arms'])
    arms.update(local['arms'])
    rows, dataset_rows = calculate(arms)
    for name, data in [('curve_points.csv', rows), ('dataset_deltas.csv', dataset_rows)]:
        with (OUT/name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader(); writer.writerows(data)
    setup()
    stamp = dt.datetime.fromtimestamp(local['captured'], dt.timezone(dt.timedelta(hours=8))).strftime('%m月%d日 %H:%M 北京时间')
    figs = [overview(rows, stamp), family_figure(rows, stamp)]
    with PdfPages(OUT/'20tb_L_curves.pdf') as pdf:
        for fig, stem in zip(figs, ['20tb_L_curves', '20tb_L_family_curves']):
            fig.savefig(OUT/f'{stem}.png', dpi=175)
            fig.savefig(OUT/f'{stem}.svg')
            pdf.savefig(fig)
            plt.close(fig)
    complete = [r for r in rows if r['complete'] and r['arm'] not in ('5tb_peak19519', '20tb_peak47823')
                and not r['arm'].startswith('7b')]
    summary = dict(updated=local['captured'], remote_captured=remote['captured'],
                   protocol='screening45_not_selected29', aggregate_metric_count=45,
                   selected29_comparable=False,
                   best_observed=max(complete, key=lambda r:r['five_family']),
                   complete_points=len(complete), sources=[str(OUT/'local_snapshot.json'), str(OUT/'lyx_snapshot.json')])
    (OUT/'plot_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))
    print(OUT)


if __name__ == '__main__':
    main()
