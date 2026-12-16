#!/usr/bin/env python3
"""Run ON suxin. Writes two CSVs (paths given as argv[1], argv[2]):
1) CTC for the new FMs: per fold, TRA = mean over the 4 held-out domains, then mean/SD over downstream seeds 0-4
   (identical to the FM18 table; reproduces H-optimus-0 fold0 0.331197 exactly).
2) Official DINOv3-7B (fp8 off) downstream-seed means over seeds 0-4 for every seed-dependent cell:
   segmentation E20/E50 (PanNuke = mean of 3 rotations per seed), detection proxy, BCCD native box,
   BBBC038 official stages, clustering NMI (7 datasets), CTC TRA (5 folds)."""
import csv, glob, json, statistics, sys
FM_CTC = '/data_2/suxin/runs/fm_uni_layerscale_rerun_20261106/ctcroot/outputs/02_eval_runs/unified_paper/results'
H = '/data_2/suxin/runs/hplus_fmid_20261109'; R7 = H + '/hd/dinov3/outputs/02_eval_runs/unified_paper/results/dinov3_official_7b_fp8off_ck0'
CTC7 = H + '/ctcroot/outputs/02_eval_runs/unified_paper/results/dinov3_official_7b_fp8off_ck0/ctc'
NEW = ['musk', 'mstar', 'virchow', 'chief', 'deepcellmorpho', 'deepcellmorpho_xb', 'gpfm']
def ctc_fold(root, fold):
    v = []
    for f in sorted(glob.glob(f'{root}/fold{fold}/seed*/component_result.json')):
        d = json.load(open(f)); rows = d['domain_rows']
        assert len(rows) == 4 and all(x.get('status') == 'VALID_COMPLETE' for x in rows), f
        v.append(statistics.mean(x['ctc_metrics']['TRA'] for x in rows))
    return v
with open(sys.argv[1], 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['model', 'fold', 'value', 'sd', 'n_seeds'])
    for m in NEW:
        for fold in range(5):
            v = ctc_fold(f'{FM_CTC}/{m}/ctc', fold)
            w.writerow([m, fold, statistics.mean(v), statistics.stdev(v) if len(v) > 1 else '', len(v)])
rows = []
def add(task, ds, budget, fold, metric, vals, unit='fraction'):
    rows.append([task, ds, budget, fold, metric, statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else '', len(vals), unit])
for b in (20, 50):
    per = {}
    for f in glob.glob(f'{R7}/segmentation/*/*/E{b}/seed*/component_result.json'):
        p = f.split('/'); per.setdefault((p[-5], p[-4]), {})[int(p[-2][4:])] = json.load(open(f))['test']['mDice']
    pan = [v for (ds, sp), v in per.items() if ds == 'pannuke']
    for (ds, sp), v in sorted(per.items()):
        if ds != 'pannuke': add('segmentation', ds, b, 'fixed', 'mDice', [v[s] for s in sorted(v)])
    seeds = sorted(set.intersection(*[set(x) for x in pan]))
    add('segmentation', 'pannuke', b, 'mean_of_3_rotations', 'mDice', [statistics.mean(x[s] for x in pan) for s in seeds])
for ds in ('bbbc038', 'conic', 'livecell'):
    add('detection_proxy', ds, '', 'fixed', 'test_patch_f1', [json.load(open(f))['test_patch_f1'] for f in sorted(glob.glob(f'{R7}/detection_proxy/{ds}/seed*/component_result.json'))], 'percent')
add('box_detection', 'bccd', '', 'fixed', 'bbox_ap_50_95', [json.load(open(f))['metrics']['bbox_ap_50_95'] for f in sorted(glob.glob(f'{R7}/native_box/bccd/seed*/component_result.json'))])
for st in ('stage1', 'stage2'):
    add('instance_segmentation', 'bbbc038-official', '', st, 'dsb_mean_precision', [json.load(open(f))['stages'][st]['metrics']['dsb_mean_precision'] for f in sorted(glob.glob(f'{R7}/bbbc038_official/seed*/component_result.json'))])
for f in sorted(glob.glob(f'{R7}/retrieval_clustering/*/seed4/clustering_result.json')):
    ds = f.split('/')[-3]
    add('clustering', ds, '', 'fixed', 'nmi', [json.load(open(f'{R7}/retrieval_clustering/{ds}/seed{s}/clustering_result.json'))['metrics']['nmi'] for s in range(5)])
for fold in range(5):
    v = ctc_fold(CTC7, fold); add('cell_tracking', 'ctc', '', fold, 'TRA', v)
with open(sys.argv[2], 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['task', 'dataset', 'budget', 'fold', 'metric', 'value', 'sd', 'n_seeds', 'unit']); w.writerows(rows)
print('ok', len(rows), '7B rows')
