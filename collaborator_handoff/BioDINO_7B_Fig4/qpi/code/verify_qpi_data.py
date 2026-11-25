#!/usr/bin/env python3
"""Verify a local MorphoGenie QPI 'ProcessedDatasets' tree before extraction (CPU, read-only).

For each task: rebuild the exact image list used by extract_qpi_features.py
(sorted rglob('*.png') under CCy/, LC/Selected/, T-Cells/, Batches/WithCellTypes/),
check count, order and labels against our shipped features, check paths_sha256
against data/<task>_split.json (CCy, LC), and with --hash compare every image's
SHA256 with data/qpi_image_sha256.txt (our copy on suxin, 68,088 PNGs).

Usage: python verify_qpi_data.py --qpi-root /path/to/ProcessedDatasets [--tasks CCy LC] [--hash]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qpi_common import DATA, check_identity_against_package, env_path, files_for, label_for, paths_sha256

EXPECTED = {'CCy': 2722, 'LC': 5997, 'TCells': 10587, 'Batches': 48782}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--qpi-root', type=Path, default=env_path('QPI_DATA_ROOT', None))
    p.add_argument('--tasks', nargs='+', default=['CCy', 'LC'], choices=list(EXPECTED))
    p.add_argument('--hash', action='store_true', help='also verify per-image SHA256')
    args = p.parse_args()
    if args.qpi_root is None:
        p.error('--qpi-root or $QPI_DATA_ROOT required')
    ref_hash = {}
    if args.hash:
        for line in (DATA / 'qpi_image_sha256.txt').read_text().splitlines():
            h, rel = line.split(None, 1)
            ref_hash[rel.strip()] = h
    ok = True
    for task in args.tasks:
        paths = files_for(args.qpi_root, task)
        rel = np.array([str(x.relative_to(args.qpi_root)) for x in paths])
        labels = np.array([label_for(args.qpi_root, x, task) for x in paths])
        if len(rel) != EXPECTED[task]:
            print(f'[{task}] FAIL count {len(rel)} != {EXPECTED[task]}'); ok = False; continue
        check_identity_against_package(task, rel, labels)   # exits on mismatch
        msg = f'[{task}] OK {len(rel)} images, paths_sha256 {paths_sha256(rel)}'
        if args.hash:
            bad = [r for r, x in zip(rel, paths) if hashlib.sha256(x.read_bytes()).hexdigest() != ref_hash.get(r)]
            if bad:
                ok = False
                msg = f'[{task}] FAIL {len(bad)} image(s) differ in SHA256, e.g. {bad[:3]}'
            else:
                msg += '; all image SHA256 match'
        print(msg, flush=True)
    print('ALL OK' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
