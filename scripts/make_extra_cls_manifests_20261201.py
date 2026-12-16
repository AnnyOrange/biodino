#!/usr/bin/env python3
"""Fixed split manifests for the 2026-12-01 extra pathology classification datasets (stdlib only).

Usage: make_extra_cls_manifests_20261201.py <Classification root>
Writes <root>/_extra_manifests_20261201/{mhist,breakhis,sicapv2}.csv with
rel_path,label,label_name,split,group,sha256 (+ SUMMARY.json).
  * MHIST   : official Partition column of annotations.csv (2175 train / 977 test), HP=0, SSA=1.
  * SICAPv2 : official partition/Test/{Train,Test}.xlsx (converted to CSV), classes NC/G3/G4/G5 (G4C is a
              cribriform flag inside G4, not a class); group = slide id (filename prefix).
  * BreakHis: NO official split. Patient-disjoint split defined here (NON-OFFICIAL): per subtype, patients
              sorted, permuted with numpy-free LCG seed 0, round(30%) (>=1) of patients to test; all four
              magnifications of a patient stay together. 8 subtypes A,F,PT,TA,DC,LC,MC,PC.
"""
import csv, hashlib, json, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
OUT = ROOT / '_extra_manifests_20261201'
OUT.mkdir(exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write(name, rows):
    rows.sort(key=lambda r: (r['split'], r['rel_path']))
    with open(OUT / f'{name}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['rel_path', 'label', 'label_name', 'split', 'group', 'sha256'])
        w.writeheader()
        w.writerows(rows)
    groups = defaultdict(set)
    for r in rows:
        groups[r['split']].add(r['group'])
    assert not (groups['train'] & groups['test']), f'{name}: group leakage'
    return {'n': len(rows), 'by_split': dict(Counter(r['split'] for r in rows)),
            'by_split_label': {f'{s}/{l}': c for (s, l), c in sorted(Counter((r['split'], r['label_name']) for r in rows).items())},
            'groups': {s: len(g) for s, g in groups.items()},
            'manifest_sha256': hashlib.sha256((OUT / f'{name}.csv').read_bytes()).hexdigest()}


summary = {}
# MHIST
rows = []
for r in csv.DictReader(open(ROOT / 'MHIST/annotations.csv')):
    rel = f"MHIST/images/{r['Image Name']}"
    lab = r['Majority Vote Label']
    rows.append(dict(rel_path=rel, label={'HP': 0, 'SSA': 1}[lab], label_name=lab, split=r['Partition'],
                     group=r['Image Name'], sha256=sha(ROOT / rel)))
summary['mhist'] = write('mhist', rows)
assert summary['mhist']['by_split'] == {'train': 2175, 'test': 977}, summary['mhist']

# SICAPv2
names = ['NC', 'G3', 'G4', 'G5']
rows = []
for split, f in [('train', 'Train.csv'), ('test', 'Test.csv')]:
    for r in csv.DictReader(open(ROOT / 'SICAPv2/SICAPv2/partition/Test' / f)):
        onehot = [int(float(r[k])) for k in names]
        assert sum(onehot) == 1, r
        lab = onehot.index(1)
        rel = f"SICAPv2/SICAPv2/images/{r['image_name']}"
        rows.append(dict(rel_path=rel, label=lab, label_name=names[lab], split=split,
                         group=r['image_name'].split('_')[0], sha256=sha(ROOT / rel)))
summary['sicapv2'] = write('sicapv2', rows)
assert summary['sicapv2']['by_split'] == {'train': 9959, 'test': 2122}, summary['sicapv2']

# BreakHis (non-official patient-disjoint split)
SUB = ['A', 'F', 'PT', 'TA', 'DC', 'LC', 'MC', 'PC']
base = ROOT / 'BreakHis/BreaKHis_v1/histology_slides/breast'
items = []
for dp, _, fs in os.walk(base):
    for f in fs:
        if f.endswith('.png'):
            m = re.match(r'SOB_([BM])_([A-Z]+)-(\d+-[0-9A-Z]+)-(\d+)-(\d+)\.png', f)
            assert m, f
            items.append((os.path.relpath(os.path.join(dp, f), ROOT), m.group(2), m.group(3)))
patients = defaultdict(set)
for _, s, p in items:
    patients[s].add(p)
test_patients = set()
state = 0
for s in SUB:
    ps = sorted(patients[s])
    order = []
    for p in ps:  # deterministic LCG permutation keys (seed 0)
        state = (1103515245 * state + 12345) % (2 ** 31)
        order.append((state, p))
    k = max(1, round(0.3 * len(ps)))
    test_patients |= {p for _, p in sorted(order)[:k]}
rows = [dict(rel_path=rel, label=SUB.index(s), label_name=s, split='test' if p in test_patients else 'train',
             group=p, sha256=sha(ROOT / rel)) for rel, s, p in items]
summary['breakhis'] = write('breakhis', rows)
assert summary['breakhis']['n'] == 7909
summary['breakhis']['note'] = 'NON-OFFICIAL patient-disjoint split (no official split exists); 30% of patients per subtype to test, seed-0 LCG'
(OUT / 'SUMMARY.json').write_text(json.dumps(summary, indent=1) + '\n')
print(json.dumps(summary, indent=1))
