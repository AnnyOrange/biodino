#!/usr/bin/env python3
"""Per-dataset CTC manifest (official-style offline protocol): for each of the 20 labelled CTC datasets,
train the head on that dataset's sequence 01 and test on its sequence 02. Derived from the verified resident
cross-domain manifest: domain entries (train_samples = seq 01, test_* = seq 02) are copied unchanged; only the
fold table changes to one fold per dataset (train_domains == test_domains == [dataset]).
Usage: make_ctc_perdataset_manifest_20261130.py <ctcroot>"""
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1]); d = root / 'outputs/02_eval_inputs/formal_v3/ctc_native_full'
src = d / 'data_manifest.json'; data = json.loads(src.read_text())
names = sorted(data['domains'])
assert len(names) == 20
new = dict(data)
new['per_dataset_protocol'] = 'ctc-per-dataset-seq01-train-seq02-test-v1'  # protocol_id kept: the cache validator requires it
new['folds'] = [{'fold': i, 'train_domains': [n], 'test_domains': [n]} for i, n in enumerate(names)]
new['derived_from'] = {'path': str(src), 'sha256': hashlib.sha256(src.read_bytes()).hexdigest(),
                       'note': 'domains/files copied unchanged; folds = one per dataset (seq01 train -> seq02 test)'}
out = d / 'data_manifest_perdataset_01to02.json'
out.write_text(json.dumps(new, indent=1) + '\n')
print(out, hashlib.sha256(out.read_bytes()).hexdigest()[:16], [f['train_domains'][0] for f in new['folds']][:3])
