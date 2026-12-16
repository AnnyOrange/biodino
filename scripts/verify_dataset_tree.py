#!/usr/bin/env python3
"""Compare two dataset trees byte for byte with bounded parallel I/O."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            value.update(block)
    return value.hexdigest()


def compare(pair):
    relative, left, right = pair
    if left.stat().st_size != right.stat().st_size:
        return relative, 'size differs'
    if digest(left) != digest(right):
        return relative, 'content differs'
    return relative, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    left_files = {p.relative_to(args.left).as_posix(): p
                  for p in args.left.rglob('*') if p.is_file()}
    right_files = {p.relative_to(args.right).as_posix(): p
                   for p in args.right.rglob('*') if p.is_file()}
    missing_left = sorted(right_files.keys() - left_files.keys())
    missing_right = sorted(left_files.keys() - right_files.keys())
    common = sorted(left_files.keys() & right_files.keys())
    differences = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(compare, (name, left_files[name], right_files[name]))
                   for name in common]
        for index, future in enumerate(as_completed(futures), 1):
            name, problem = future.result()
            if problem:
                differences.append({'path': name, 'problem': problem})
            if index % 1000 == 0:
                print(f'checked={index}/{len(common)} differences={len(differences)}', flush=True)
    report = {
        'left': str(args.left), 'right': str(args.right),
        'files_left': len(left_files), 'files_right': len(right_files),
        'files_checked': len(common), 'missing_left': missing_left,
        'missing_right': missing_right, 'differences': differences,
        'identical': not (missing_left or missing_right or differences),
        'elapsed_seconds': round(time.time() - started, 2),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(f'identical={report["identical"]} checked={len(common)}', flush=True)
    if not report['identical']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
