#!/usr/bin/env python3
"""Check downloaded TrypTag files against ../data/tryptag_archives.csv and tryptag_metadata.csv (size + MD5; --sha256 for full SHA).
Usage: python verify_downloads.py --root <dir with archives/ and metadata/> [--sha256]"""
import argparse, csv, hashlib
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument('--root', required=True); p.add_argument('--sha256', action='store_true')
a = p.parse_args(); root = Path(a.root); here = Path(__file__).resolve().parent.parent / 'data'
def digest(path, algo):
    h = hashlib.new(algo)
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()
bad = 0
for csvname, sub in (('tryptag_metadata.csv', 'metadata'), ('tryptag_archives.csv', 'archives')):
    for row in csv.DictReader(open(here / csvname)):
        f = root / sub / row['file']
        if not f.exists():
            print('MISSING', f); bad += 1; continue
        if f.stat().st_size != int(row['size_bytes']):
            print('SIZE MISMATCH', f); bad += 1; continue
        algo, want = ('sha256', row['sha256']) if a.sha256 else ('md5', row['md5'])
        if digest(f, algo) != want:
            print(f'{algo.upper()} MISMATCH', f); bad += 1
print('ALL OK' if bad == 0 else f'{bad} problems')
