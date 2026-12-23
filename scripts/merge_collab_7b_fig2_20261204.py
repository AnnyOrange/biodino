#!/usr/bin/env python3
"""Merge the 2026-12-04 collaborator delivery (dino_vae_7b_fig2_and_ridge_alpha_20261204.zip) into a long table.

Content: pure-SSL 7B points ld094 ck21503 / ck31743 (independent E20/E50 segmentation, 5 global regressions) and
ld098 ck13311 / 29695 / 37887 / 46079 (5 global regressions; ld098 ck13311 also BCCD + NuCLS fold2/3 detection).
Values are read from the delivered component_result.json files (not from their Markdown), then cross-checked against
the delivered SUMMARY.md.  BBBC005 rows carry the label version from split_sha256: the corrected manifest is
393b3cad…a3cfb1 (verify_main11_bbbc005_corrected.SPLIT_SHA); anything else is the old label parsing.
The ridge-alpha sub-package is kept as received (protocol proposal, not merged into scores).
"""
import csv, json, re
from pathlib import Path

R = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924')
N = R / 'collab_7b_fig2_ridge_20261204'
A = N / 'as_received/dino_vae_7b_fig2_and_ridge_alpha_20261204/dino_vae_7b_fig2_ssl_component_results_20261204'
CORRECTED_BBBC005 = '393b3cad45489020224e5c8567c7d6f0cc0c54e82d449f8ac7ae34e8b3a3cfb1'
FIELDS = ['point', 'run', 'checkpoint', 'task', 'dataset', 'split_or_fold', 'budget', 'seed', 'metric', 'value',
          'label_version', 'source']

rows = []
for f in sorted(A.glob('*/**/component_result.json')):
    rel = f.relative_to(A); parts = rel.parts
    run, ck = parts[0].split('_ck')
    base = dict(point=f'{run} ck{ck}', run=run, checkpoint=ck, source=str(f.relative_to(N)))
    d = json.loads(f.read_text())
    if parts[1] == 'global':
        lv = ''
        if parts[2] == 'bbbc005':
            lv = 'corrected' if d.get('split_sha256') == CORRECTED_BBBC005 else f"old (split {d.get('split_sha256', '')[:12]}…)"
        for m in ('r2', 'mae'):
            rows.append(dict(base, task='regression', dataset=parts[2], split_or_fold=d.get('split', ''), budget='',
                             seed='', metric=m, value=d[m], label_version=lv))
    elif parts[1] == 'segmentation':
        rows.append(dict(base, task='segmentation', dataset=parts[2], split_or_fold=parts[3], budget=str(d['budget']),
                         seed=str(d['seed']), metric='test_mDice', value=d['test']['mDice'], label_version=''))
    elif parts[1] in ('native_box', 'nucls_qc'):
        fold = 'fixed' if parts[1] == 'native_box' else parts[2]          # nucls_qc/<fold>/seed0/
        for m in ('bbox_ap_50_95', 'bbox_ap_50', 'bbox_ap_75'):
            rows.append(dict(base, task='box_detection', dataset=parts[2] if parts[1] == 'native_box' else 'nucls_qc',
                             split_or_fold=fold, budget='', seed=str(d['seed']), metric=m, value=d['metrics'][m],
                             label_version=''))
    else:
        raise SystemExit(f'unexpected path {rel}')

# PanNuke: mean over the three fold rotations, per point and budget (the scaling panel uses this aggregate)
agg = {}
for r in rows:
    if r['dataset'] == 'pannuke':
        agg.setdefault((r['point'], r['budget']), []).append(float(r['value']))
for (point, budget), vals in sorted(agg.items()):
    assert len(vals) == 3, (point, budget, vals)
    run, ck = point.split(' ck')
    rows.append(dict(point=point, run=run, checkpoint=ck, task='segmentation', dataset='pannuke',
                     split_or_fold='three rotations mean', budget=budget, seed='0', metric='test_mDice',
                     value=sum(vals) / 3, label_version='', source='mean of the three pannuke rows above'))

with open(N / 'collab_fig2_long.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)

# ---- cross-check against the delivered SUMMARY.md (4-decimal rounding)
summary = (A / 'SUMMARY.md').read_text()
look = {(r['point'], r['dataset'], r['budget'], r['metric'], r['split_or_fold']): float(r['value']) for r in rows}
checked = mismatched = 0
sec_a = summary.split('## (a)')[1].split('## (b)')[0]
for ck, budget, *vals in re.findall(r'^\| (\d+) \| E(\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$', sec_a, re.M):
    for ds, v in zip(('cellpose', 'conic', 'livecell', 'monuseg', 'multimodal_cellseg', 'pannuke', 'tissuenet'), vals):
        key = [k for k in look if k[0] == f'ld094 ck{ck}' and k[1] == ds and k[2] == budget and k[3] == 'test_mDice'
               and (ds != 'pannuke' or k[4] == 'three rotations mean')]
        assert len(key) == 1, (ck, ds, budget, key)
        checked += 1; mismatched += abs(look[key[0]] - float(v)) > 5e-5
sec_b = summary.split('## (b)')[1].split('## (c)')[0]
for run, ck, *cells in re.findall(r'^\| (ld09\d) \| (\d+) \| (.+?) \| (.+?) \| (.+?) \| (.+?) \| (.+?) \|$', sec_b, re.M):
    for ds, cell in zip(('allen-cell-volume', 'bbbc005', 'bbbc013', 'conic-cell-count', 'livecell-cell-count'), cells):
        r2 = float(cell.split(' (')[0])
        checked += 1; mismatched += abs(look[(f'{run} ck{ck}', ds, '', 'r2', [k for k in look if k[0] == f'{run} ck{ck}' and k[1] == ds and k[3] == 'r2'][0][4])] - r2) > 5e-5
sec_c = summary.split('## (c)')[1]
for ck, bccd, f2, f3 in re.findall(r'^\| (\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$', sec_c, re.M):
    for ds, fold, v in (('bccd', 'fixed', bccd), ('nucls_qc', 'fold2', f2), ('nucls_qc', 'fold3', f3)):
        key = (f'ld098 ck{ck}', ds, '', 'bbox_ap_50_95', fold)
        assert key in look, f'missing {key}'     # every SUMMARY value must have a parsed counterpart
        checked += 1; mismatched += abs(look[key] - float(v)) > 5e-5
print(f'{len(rows)} rows -> {N / "collab_fig2_long.csv"}; SUMMARY.md cross-check {checked} values, {mismatched} mismatched')
lv = sorted({r['label_version'] for r in rows if r['dataset'] == 'bbbc005'})
print('BBBC005 label versions in this delivery:', lv)
