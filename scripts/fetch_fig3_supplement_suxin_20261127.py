#!/usr/bin/env python3
"""Run ON suxin: dump BBBC041 (author_task_v2 native box), RSNA bone age and NuCLS results for given models as CSV on stdout."""
import json, glob, csv, sys, os
ROOTS = ['/data_2/suxin/runs/fm_uni_layerscale_rerun_20261106/hd/dinov3/outputs/02_eval_runs/unified_paper',
         '/data_2/suxin/runs/hplus_fmid_20261109/hd/dinov3/outputs/02_eval_runs/unified_paper']
models = sys.argv[1:]
w = csv.writer(sys.stdout); w.writerow(['model', 'task', 'dataset', 'fold', 'seed', 'metric', 'value', 'protocol', 'source'])
for m in models:
    seen = set()
    for R in ROOTS:
        for f in sorted(glob.glob(f'{R}/author_task_v2/results/{m}/native_box/bbbc041/seed*/component_result.json')):
            d = json.load(open(f)); s = f.split('/')[-2][4:]
            if ('bbbc041', s) in seen: continue
            seen.add(('bbbc041', s)); w.writerow([m, 'box_detection', 'bbbc041', 'fixed', s, 'bbox_ap_50_95', d['metrics']['bbox_ap_50_95'], d.get('task_protocol'), f])
        for f in glob.glob(f'{R}/author_task_v2/results/{m}/rsna_bone_age_test/component_result.json') + glob.glob(f'{R}/results/{m}/bone_age/component_result.json'):
            if 'bone' in seen: continue
            d = json.load(open(f)); mm = d.get('metrics', d); v = mm.get('mae', mm.get('mae_months'))
            if v is None: continue
            seen.add('bone'); w.writerow([m, 'bone_age_regression', 'xray_bone', 'fixed', '', 'mae', v, d.get('protocol') or d.get('task_protocol'), f])
        for f in sorted(glob.glob(f'{R}/results/{m}/nucls_qc/fold*/seed*/component_result.json')):
            p = f.split('/'); fold, s = p[-3][4:], p[-2][4:]
            if ('nucls', fold, s) in seen: continue
            d = json.load(open(f)); seen.add(('nucls', fold, s))
            for k in ('bbox_ap_50_95', 'detection_f1_iou50', 'matched_mask_dice_pooled'):
                w.writerow([m, 'nuclei_detection_segmentation', 'nucls_qc', fold, s, k, d['metrics'][k], d.get('protocol'), f])
