#!/usr/bin/env python3
"""Run ON suxin: per-dataset CTC (seq01 -> seq02) results -> CSV on stdout (one row per model x dataset x seed)."""
import csv, glob, json, sys
ROOTS = ['/data_2/suxin/runs/fm_uni_layerscale_rerun_20261106/ctcroot', '/data_2/suxin/runs/hplus_fmid_20261109/ctcroot']
w = csv.writer(sys.stdout); w.writerow(['model', 'dataset', 'seed', 'DET', 'SEG', 'TRA', 'OP_CTB', 'OP_CSB', 'valid', 'test_frames', 'seconds', 'source'])
for R in ROOTS:
    for f in sorted(glob.glob(f'{R}/outputs/02_eval_runs/unified_paper/results/*/ctc_perdataset_01to02/*/seed*/component_result.json')):
        d = json.load(open(f)); x = d['domain_rows'][0]; m = x['ctc_metrics']
        assert d['n_domains'] == 1 and x['domain'] == d['domain'] and d['protocol'] == 'ctc-per-dataset-seq01-train-seq02-test-v1'
        det, seg, tra = float(m['DET']), float(m['SEG']), float(m['TRA'])
        w.writerow([d['model'], d['domain'], d['seed'], det, seg, tra, (seg + tra) / 2, (seg + det) / 2, m['Valid'], x.get('test_frames'), x.get('seconds'), f])
