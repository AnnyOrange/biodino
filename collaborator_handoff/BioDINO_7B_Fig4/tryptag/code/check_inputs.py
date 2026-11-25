#!/usr/bin/env python3
"""Backbone-independent check that cell selection, cropping and contrast scaling reproduce ours exactly.
For the constructs listed in ../data/input_reference.json, decodes the same fields/cells as extract_v2.py and compares the
SHA256 of every uint8 crop array (phase, mNG, DNA; 440x440) with our reference.  Run this BEFORE the full extraction.
Usage: python check_inputs.py --manifest manifest_v2.jsonl --archives-dir <dir>"""
import argparse, hashlib, json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_v2 import Fields, MAX_CELLS
p = argparse.ArgumentParser(); p.add_argument('--manifest', required=True); p.add_argument('--archives-dir', required=True)
a = p.parse_args()
ref = json.load(open(Path(__file__).resolve().parent.parent / 'data' / 'input_reference.json'))
rows = {(r['gene'], r['tag']): r for r in map(json.loads, open(a.manifest))}
tasks = []
for item in ref['fields']:
    r = rows[(item['gene'], item['tag'])]
    tasks.append((str(Path(a.archives_dir) / Path(r['archive']).name), item['field'], math.ceil(MAX_CELLS / len(r['fields'])), (item['gene'], item['tag'])))
ds = Fields(tasks); ok = bad = 0
for k, item in enumerate(ref['fields']):
    key, name, arr, cells, err = ds[k]
    got = dict(n_cells=len(cells), cells=cells, sha256=hashlib.sha256(arr.tobytes()).hexdigest())
    if err or got['sha256'] != item['sha256'] or got['cells'] != item['cells']:
        bad += 1; print('MISMATCH', item['gene'], item['tag'], name, err or '')
    else:
        ok += 1
print(f'{ok} fields identical, {bad} mismatched' + ('  -> INPUT PIPELINE MATCHES' if bad == 0 else ''))
