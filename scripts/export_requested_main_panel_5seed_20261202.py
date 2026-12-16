#!/usr/bin/env python3
"""5-seed version of the 13-model requested main panel (user 2026-12-02).

Input : figure_main_requested_plot_ready.csv / figure_main_requested_wide.csv (export_requested_main_panel.py,
        pinned to the user's 21-row main table; NOT modified).
Change: every cell whose model has all 5 downstream seeds (FMs and the official DINOv3-7B) is displayed as the
        5-seed mean with the downstream-seed SD. Previously NuCLS used seed0 for every model ("fold2-5 mean (seed0)")
        and the official 7B used seed0 on Cellpose/LIVECell/MoNuSeg/TissueNet E20, BCCD and CTC.
        BioDINO-7B ld094/ld098 (collaborator) only have seed0 -> kept, n=1, SD empty.
        Classification/regression are single deterministic fits: SD column = test-set bootstrap SD where the
        source provides it (sd_basis says which).
        The segmentation "4 项等权均值" row is recomputed from the updated cells (classification mean unchanged).
Output: figure_main_requested_plot_ready_5seed.csv, figure_main_requested_wide_5seed.csv (means),
        figure_main_requested_wide_sd_5seed.csv (SD), figure_main_requested_wide_display_5seed.csv ("mean ± SD").
"""
import csv
import statistics as st
from pathlib import Path

D = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/fm18_idtongji')


def read(name):
    with open(D / name, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(name, rows, header):
    with open(D / name, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


long = read('figure_main_requested_plot_ready.csv')
changed = []
for r in long:
    seeds = [float(r[f'plot_seed{i}']) for i in range(5) if r[f'plot_seed{i}'] != '']
    if r['n_seeds_available'] == '5' and len(seeds) == 5 and r['n_seeds_used_in_plot_mean'] != '5':
        old = r['plot_mean']
        m, sd = st.mean(seeds), st.stdev(seeds)
        r.update(plot_mean=repr(m), display_point_basis='seed_mean', downstream_seed_sd_pp=repr(sd),
                 plot_error_bar_basis='downstream_seed_SD', n_seeds_used_in_plot_mean='5',
                 available_seed_mean=repr(m), available_seed_std=repr(sd))
        changed.append((r['family'], r['dataset'], r['display_name'], float(old), m, sd))
    if r['dataset'] == 'nucls_qc':
        r['fold_or_stage'] = 'fold2-5 mean' if r['n_seeds_used_in_plot_mean'] == '5' else 'fold2-5 mean (seed0 only)'
    if r['n_seeds_used_in_plot_mean'] == '5':
        r['sd_basis'] = 'downstream_seed_SD (n=5)'
        r['sd_pp'] = r['downstream_seed_sd_pp']
    elif r['test_bootstrap_sd_pp']:
        r['sd_basis'] = 'test_bootstrap_SD (single deterministic fit)'
        r['sd_pp'] = r['test_bootstrap_sd_pp']
    else:
        r['sd_basis'] = 'none (seed0 only / single reported point)' if r['plot_mean'] else 'missing'
        r['sd_pp'] = ''
header = list(long[0].keys())
write('figure_main_requested_plot_ready_5seed.csv', long, header)

wide = read('figure_main_requested_wide.csv')
models = [c for c in wide[0].keys() if c not in ('family', 'dataset', 'fold_or_stage', 'metric', 'higher_is_better', 'modality')]
index = {}
for r in long:
    index.setdefault((r['family'], r['dataset']), {})[r['display_name']] = r
sd_rows, disp_rows, unmatched = [], [], []
for w in wide:
    key = (w['family'], w['dataset'])
    sd = {k: w[k] for k in ('family', 'dataset', 'fold_or_stage', 'metric', 'higher_is_better', 'modality')}
    disp = dict(sd)
    if key in index:
        cells = index[key]
        for m in models:
            r = cells.get(m)
            if r is None:
                unmatched.append((key, m)); continue
            w[m] = r['plot_mean']
            sd[m] = r['sd_pp']
            disp[m] = '' if not r['plot_mean'] else (f"{float(r['plot_mean']):.2f} ± {float(r['sd_pp']):.2f}" if r['sd_pp'] else f"{float(r['plot_mean']):.2f} (n=1)")
        if w['dataset'] == 'nucls_qc':
            w['fold_or_stage'] = sd['fold_or_stage'] = disp['fold_or_stage'] = 'fold2-5 mean (FM/7B 5 seeds; BioDINO-7B seed0)'
    elif '等权均值' in w['dataset']:
        panel = [x for x in wide if x['family'] == w['family'] and (x['family'], x['dataset']) in index]
        for m in models:
            vals = [float(x[m]) for x in panel]
            w[m] = repr(sum(vals) / len(vals))
            sd[m] = ''
            disp[m] = f"{float(w[m]):.2f}"
    else:
        unmatched.append((key, '*'))
    sd_rows.append(sd)
    disp_rows.append(disp)
assert not unmatched, unmatched[:5]
head = list(wide[0].keys())
write('figure_main_requested_wide_5seed.csv', wide, head)
write('figure_main_requested_wide_sd_5seed.csv', sd_rows, head)
write('figure_main_requested_wide_display_5seed.csv', disp_rows, head)
print(f'{len(changed)} cells switched from seed0 to 5-seed mean:')
for c in changed:
    print(f'  {c[0]} {c[1]} {c[2]}: {c[3]:.2f} -> {c[4]:.2f} ± {c[5]:.2f}')
