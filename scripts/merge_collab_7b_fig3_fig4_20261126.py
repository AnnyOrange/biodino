#!/usr/bin/env python3
"""Merge the 2026-11-26 collaborator delivery (dino_vae_7b_fig3_fig4_E4880_20261126.tar.zst) into a long table.
New content: ld098 & ld094 segmentation E20/E50 split + measured R2 (E4880_seg_E20_E50_and_R2.md, transcribed from their
component_result.json); BBBC041 seed0, RSNA bone age, NuCLS fold2-5 seed0 for both points (their result JSONs, read directly)."""
import csv, json, re, glob, hashlib
from pathlib import Path
R = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924')
N = R / 'collab_7b_fig3_fig4_e4880_20261126'; A = N / 'as_received/dino_vae_7b_fig3_fig4_E4880_20261126'
POINT = {'ld094': 'e4880ld094_26383', 'ld098': 'E4880_26383'}
rows = []
md = (A / 'E4880_seg_E20_E50_and_R2.md').read_text()
seg_md, reg_md = md.split('## 回归', 1)
for m in re.findall(r'^\| ([a-z_]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$', seg_md, re.M):
    ds = m[0]
    for (p, b), v in zip([('ld098', '20'), ('ld098', '50'), ('ld094', '20'), ('ld094', '50')], m[1:]):
        rows.append(dict(point=POINT[p], task='segmentation', dataset=ds, metric='mDice', budget=b, fold='three rotations mean' if ds == 'pannuke' else '', seed='0', value=v, source='E4880_seg_E20_E50_and_R2.md'))
for m in re.findall(r'^\| ([a-z0-9-]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$', reg_md, re.M):
    ds = m[0]
    for p, mae, r2 in [('ld098', m[1], m[2]), ('ld094', m[3], m[4])]:
        rows.append(dict(point=POINT[p], task='regression', dataset=ds, metric='r2', budget='', fold='', seed='', value=r2, source='E4880_seg_E20_E50_and_R2.md'))
        rows.append(dict(point=POINT[p], task='regression', dataset=ds, metric='mae', budget='', fold='', seed='', value=mae, source='E4880_seg_E20_E50_and_R2.md'))
for p, pt in POINT.items():
    f = A / p / 'fig3/results/native_box/bbbc041/seed0/component_result.json'; d = json.loads(f.read_text())
    for k in ('bbox_ap_50_95', 'bbox_ap_50', 'bbox_ap_75'):
        rows.append(dict(point=pt, task='box_detection', dataset='bbbc041', metric=k, budget='', fold='fixed', seed='0', value=d['metrics'][k], source=str(f.relative_to(N))))
    f = A / p / 'fig3/results/bone_age/component_result.json'; d = json.loads(f.read_text()); mm = d.get('metrics', d)
    for k in ('mae', 'r2'):
        rows.append(dict(point=pt, task='bone_age_regression', dataset='xray_bone', metric=k, budget='', fold='official_validation', seed='', value=mm[k], source=str(f.relative_to(N))))
    for f in sorted((A / p / 'fig3/nucls_qc').glob('fold*/seed0/component_result.json')):
        d = json.loads(f.read_text()); fold = f.parts[-3][4:]
        for k in ('bbox_ap_50_95', 'bbox_ap_50', 'detection_f1_iou50', 'matched_mask_dice_pooled', 'matched_classification_accuracy'):
            rows.append(dict(point=pt, task='nuclei_detection_segmentation', dataset='nucls_qc', metric=k, budget='', fold=fold, seed='0', value=d['metrics'][k], source=str(f.relative_to(N))))
with open(N / 'collab_fig3_new_long.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), 'rows ->', N / 'collab_fig3_new_long.csv')
