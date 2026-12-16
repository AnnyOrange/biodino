#!/usr/bin/env python3
"""Set up a resident CTC root on lyx (user 2026-12-02: run per-dataset CTC seeds 1-4 for MUSK/Virchow on lyx).

Same proof format as prepare_unified_ctc_resident_data.py (consumed by unified_paper_ctc_runner.verify_resident_inputs),
but read-only on the shared data dir (the official script writes an .extraction.lock next to every file):
every canonical file is SHA256-hashed in place and must equal the canonical manifest, otherwise abort.

Usage (on lyx, stdlib only):
  setup_ctc_resident_lyx_20261202.py <W> <lyx data ctc_native_full> <code dir to copy (hd/dinov3)>
Inputs copied beforehand into <W>/in/: ctc_canonical_manifest.json, split_manifest.jsonl
"""
import concurrent.futures, hashlib, json, os, shutil, sys, time
from pathlib import Path

W, DATA, CODE = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
CANON = '/mnt/huawei_deepcad/dinov3'
repo, ctc = W / 'repo', W / 'ctcroot'
canonical_path = W / 'in/ctc_canonical_manifest.json'
canonical = json.loads(canonical_path.read_text())
assert len(canonical['domains']) == 20


def relocate(v, root):
    if isinstance(v, str) and v.startswith(CANON + '/'):
        return str(root) + v[len(CANON):]
    if isinstance(v, list):
        return [relocate(x, root) for x in v]
    if isinstance(v, dict):
        return {k: relocate(x, root) for k, x in v.items()}
    return v


def sig(p):
    s = p.stat()
    return dict(size=s.st_size, mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns, inode=s.st_ino)


def dump(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + '.tmp'); t.write_text(json.dumps(v, indent=2) + '\n'); t.replace(p)


# 1. resident data root: real dir + one symlink per domain into the shared data
rd = repo / 'outputs/02_eval_inputs/formal_v3/ctc_native_full'
rd.mkdir(parents=True, exist_ok=True)
for d in canonical['domains']:
    link = rd / d
    if not link.exists():
        link.symlink_to(DATA / d)
dump(rd / 'data_manifest.json', relocate(canonical, repo))

# 2. code root (identical code to the suxin mirror), pointing at the resident data
if not (ctc / 'scripts').exists():
    for name in ('dinov3', 'scripts', 'Evaluation Rules'):
        shutil.copytree(CODE / name, ctc / name, symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
(ctc / 'outputs/02_eval_inputs/formal_v3/ctc').mkdir(parents=True, exist_ok=True)
shutil.copy(W / 'in/split_manifest.jsonl', ctc / 'outputs/02_eval_inputs/formal_v3/ctc/split_manifest.jsonl')
assert hashlib.sha256((ctc / 'outputs/02_eval_inputs/formal_v3/ctc/split_manifest.jsonl').read_bytes()).hexdigest() == canonical['source_split_manifest_sha256']
link = ctc / 'outputs/02_eval_inputs/formal_v3/ctc_native_full'
if not link.exists():
    link.symlink_to(rd)
val = ctc / 'outputs/02_eval_runs/unified_paper/validation'
val.mkdir(parents=True, exist_ok=True)
shutil.copy(canonical_path, val / 'ctc_canonical_manifest.json')
shutil.copy(CODE / 'outputs/02_eval_runs/unified_paper/config.json', ctc / 'outputs/02_eval_runs/unified_paper/config.json')
for sub in ('results', 'logs', 'locks', 'states'):
    (ctc / 'outputs/02_eval_runs/unified_paper' / sub).mkdir(parents=True, exist_ok=True)

# 3. hash every canonical file in place (read-only) and write per-domain proofs
def check(row):
    p = Path(relocate(row['path'], repo))
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    if h.hexdigest() != row['sha256']:
        raise ValueError('SHA mismatch ' + str(p))
    return str(p), sig(p), row['sha256']

t0 = time.time()
proofs = []
for d in sorted(canonical['domains'], key=lambda d: canonical['domains'][d]['archive']['bytes']):
    files = [r for r in canonical['files'] if r['source_member'].startswith(d + '/')]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        res = list(pool.map(check, files))
    proof = dict(domain=d, canonical_files_sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
                 source_stats={p: s for p, s, _ in res}, source_fingerprints={p: h for p, _, h in res},
                 source_url='https://data.celltrackingchallenge.net/training-datasets/' + d + '.zip',
                 verified_in_place='lyx shared data, read-only SHA256 check (setup_ctc_resident_lyx_20261202.py)')
    pp = val / f'ai_ctc_data_{d}.json'; dump(pp, proof); proofs.append(str(pp))
    print(f'{time.time()-t0:7.0f}s verified {d} {len(files)} files', flush=True)
resident = ctc / 'outputs/02_eval_inputs/formal_v3/ctc_native_full/data_manifest.json'
dump(val / 'ai_ctc_inputs_complete.json', dict(status='PASS', domains=20, files=len(canonical['files']),
     canonical_manifest_sha256=hashlib.sha256(canonical_path.read_bytes()).hexdigest(),
     resident_manifest_sha256=hashlib.sha256(resident.read_bytes()).hexdigest(),
     source_split_manifest_sha256=canonical['source_split_manifest_sha256'], domain_proofs=proofs))
print('ALL VERIFIED', len(canonical['files']), 'files', f'{time.time()-t0:.0f}s', flush=True)
