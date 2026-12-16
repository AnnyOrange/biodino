#!/usr/bin/env python3
"""Resume canonical CTC inputs in disjoint streams; never transfer weights."""
import concurrent.futures
import fcntl
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/02_eval_runs/scale_seed_fmid_single_20261104/transfer'
REMOTE = '/data_2/suxin/runs/scale_seed_fmid_single_20261104/repo'
HOST = 'suxin-8H100-1'
N = 8


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def main():
    with (OUT / 'parallel_transfer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code = """import json
from pathlib import Path
p=Path('/data_2/suxin/runs/scale_seed_fmid_single_20261104/repo')
d=json.loads((p/'outputs/02_eval_inputs/formal_v3/ctc_native_full/data_manifest.json').read_text())
rows=[]
for r in d['files']:
 rel=str(Path(r['path']).relative_to('/mnt/huawei_deepcad/dinov3'))
 q=p/rel
 if not q.is_file() or q.stat().st_size!=r['bytes']:rows.append({'path':rel,'bytes':r['bytes']})
print(json.dumps(rows))
"""
        missing = json.loads(subprocess.check_output(
            ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', HOST, 'python3', '-'],
            input=code.encode(), timeout=90))
        batches = [[] for _ in range(N)]
        sizes = [0] * N
        for row in sorted(missing, key=lambda r: r['bytes'], reverse=True):
            rel = Path(row['path'])
            assert str(rel).startswith('outputs/02_eval_inputs/formal_v3/ctc_native_full/')
            assert '..' not in rel.parts and rel.suffix in {'.tif', '.txt'}
            assert (ROOT / rel).stat().st_size == row['bytes']
            index = min(range(N), key=lambda i: sizes[i])
            batches[index].append(row)
            sizes[index] += row['bytes']
        paths = [r['path'] for batch in batches for r in batch]
        assert len(paths) == len(set(paths)) == len(missing)
        for i, batch in enumerate(batches):
            (OUT / f'ctc_parallel_{i}.txt').write_text(''.join(r['path'] + '\n' for r in batch))
        save(OUT / 'parallel_transfer_plan.json', dict(
            created=time.time(), streams=N, files=len(missing), bytes=sum(sizes),
            stream_bytes=sizes, destination=REMOTE, weights_transferred=False,
            verification='Resident source SHA256 and split-manifest verifier gates evaluations'))

        def transfer(index):
            command = ['rsync', '-a', '--partial', '--append-verify', '--timeout=180',
                       '--stats', '--files-from=' + str(OUT / f'ctc_parallel_{index}.txt'),
                       '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=4',
                       './', HOST + ':' + REMOTE + '/']
            for attempt in range(1, 7):
                with (OUT / f'parallel_{index}.log').open('a') as log:
                    proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    save(OUT / f'parallel_{index}.json', dict(pid=proc.pid, attempt=attempt, started=time.time(), status='RUNNING'))
                    rc = proc.wait()
                save(OUT / f'parallel_{index}.json', dict(pid=proc.pid, attempt=attempt, finished=time.time(), returncode=rc, status='TRANSFERRED_PENDING_HASH' if rc == 0 else 'TRANSFER_ERROR'))
                if rc == 0:
                    return index, rc
                time.sleep(30)
            return index, rc

        with concurrent.futures.ThreadPoolExecutor(max_workers=N) as pool:
            results = list(pool.map(transfer, range(N)))
        save(OUT / 'parallel_transfer_complete.json', dict(time=time.time(), results=results, all_transferred=all(rc == 0 for _, rc in results), scientific_complete=False))


if __name__ == '__main__':
    main()
