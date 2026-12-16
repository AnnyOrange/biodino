#!/usr/bin/env python3
"""Restore only canonical CTC members from resident archives, checking each SHA."""
import concurrent.futures
import fcntl
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/02_eval_runs/scale_seed_fmid_single_20261104'
ARCHIVES = Path('/data_2/suxin/dataset_transfer_formal_v3_remaining_20260920/ctc/training_zips')
MANIFEST = ROOT / 'outputs/02_eval_inputs/formal_v3/ctc_native_full/data_manifest.json'


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def main():
    target = OUT / 'validation/ctc_local_archive_restore'
    target.mkdir(parents=True, exist_ok=True)
    with (target / 'restore.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = json.loads(MANIFEST.read_text())
        rows = []
        for row in data['files']:
            rel = Path(row['path']).relative_to('/mnt/huawei_deepcad/dinov3')
            assert '..' not in rel.parts
            dest = ROOT / rel
            if dest.is_file() and dest.stat().st_size == row['bytes']:
                continue  # Existing files are separately hashed by the resident verifier.
            domain = row['source_member'].split('/')[0]
            archive = ARCHIVES / (domain + '.zip')
            with zipfile.ZipFile(archive) as z:
                assert z.getinfo(row['source_member']).file_size == row['bytes']
            rows.append((row, archive, dest))
        save(target / 'plan.json', dict(time=time.time(), files=len(rows), bytes=sum(r['bytes'] for r, _, _ in rows), workers=4, weights_transferred=False))

        def extract(item):
            row, archive, dest = item
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_name(dest.name + '.archive_restore_partial')
            digest = hashlib.sha256()
            with zipfile.ZipFile(archive) as z, z.open(row['source_member']) as source, temp.open('wb') as output:
                while True:
                    chunk = source.read(4 * 1024**2)
                    if not chunk:
                        break
                    digest.update(chunk)
                    output.write(chunk)
            assert temp.stat().st_size == row['bytes'], row['source_member']
            assert digest.hexdigest() == row['sha256'], row['source_member']
            temp.replace(dest)
            return dict(member=row['source_member'], bytes=row['bytes'], sha256=digest.hexdigest(), archive=str(archive), path=str(dest))

        completed = 0
        restored_bytes = 0
        # Small inputs become ready first; each file is atomically published after SHA validation.
        rows.sort(key=lambda item: item[0]['bytes'])
        with (target / 'verified_members.jsonl').open('a') as evidence:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(extract, row) for row in rows]
                for future in concurrent.futures.as_completed(futures):
                    result = future.result()
                    evidence.write(json.dumps(result) + '\n')
                    evidence.flush()
                    completed += 1
                    restored_bytes += result['bytes']
                    save(target / 'status.json', dict(pid=os.getpid(), time=time.time(), completed_files=completed, files=len(rows), restored_bytes=restored_bytes, status='RESTORING'))
        save(target / 'status.json', dict(pid=os.getpid(), time=time.time(), completed_files=completed, files=len(rows), restored_bytes=restored_bytes, status='RESTORED_SHA_VERIFIED_WAITING_FULL_RESIDENT_PROOF'))


if __name__ == '__main__':
    main()
