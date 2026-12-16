#!/usr/bin/env python3
"""Transfer the explicitly authorized lw5 teacher; verify before publishing it."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'outputs/02_eval_runs/lw5_ood_transfer_20261110'
REPORT = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/lw5_ood_transfer_20261110'
HOST = 'suxin-8H100-1'
REMOTE = '/data_2/suxin/runs/lw5_ood_transfer_20261110'
SOURCE = ROOT / 'outputs/02_eval_runs/l20tb_selected29_20261019/assets/20tb_distill_lw5'
FILES = {
    'teacher_checkpoint.pth': 'f63544ca11ab72d7c3e05b5765c613ebc9d6374ba45ee5ca0c619eaa2f4cc423',
    'config.yaml': 'e33cb26b1eecbec0efa7a466b17fb59f16f7a77ae25aa6b4b138028aa95eabe3',
}
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
       '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=4', HOST]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def remote(code):
    result = subprocess.run(SSH + ['python3', '-'], input=code, text=True,
                            capture_output=True, timeout=90)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    return json.loads(result.stdout)


def record(state):
    state['updated_utc'] = now()
    for base in (RUN, REPORT):
        save(base / 'transfer_status.json', state)
        plan = json.loads((base / 'weight_transfer_plan.json').read_text())
        plan.update(status=state['status'], authorization='USER_EXPLICITLY_APPROVED_THIS_LW5_WEIGHT',
                    policy_source='User approval received 2026-11-10 in this conversation',
                    transferred=state['status'] == 'REMOTE_SHA256_VERIFIED', updated_utc=state['updated_utc'])
        save(base / 'weight_transfer_plan.json', plan)
        jobs = json.loads((base / 'job_plan.json').read_text())
        jobs['gates']['weight_transfer_authorization'] = 'approved'
        jobs['gates']['suxin_same_checkpoint_found'] = state['status'] == 'REMOTE_SHA256_VERIFIED'
        jobs['gates']['suxin_checkpoint_sha256_verified'] = state['status'] == 'REMOTE_SHA256_VERIFIED'
        if state['status'] == 'REMOTE_SHA256_VERIFIED':
            jobs['model']['suxin_checkpoint'] = REMOTE + '/assets/lw5_79543/teacher_checkpoint.pth'
            jobs['model']['suxin_train_config'] = REMOTE + '/assets/lw5_79543/config.yaml'
        save(base / 'job_plan.json', jobs)
        status = json.loads((base / 'status.json').read_text())
        status.update(weight_transfer_authorization='approved', weight_transfer_status=state['status'],
                      suxin_checkpoint_ready=state['status'] == 'REMOTE_SHA256_VERIFIED', updated_utc=state['updated_utc'])
        save(base / 'status.json', status)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / 'transfer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(status='VERIFYING_SOURCE', started_utc=now(), host=HOST,
                     pid=os.getpid(), training_started=False, expected_sha256=FILES)
        record(state)
        try:
            for name, expected in FILES.items():
                if sha(SOURCE / name) != expected:
                    raise ValueError('Source SHA256 mismatch: ' + name)
            setup = remote(f'''
import json, shutil, hashlib
from pathlib import Path
root=Path({REMOTE!r})
incoming=root/'incoming/lw5_79543'
target=root/'assets/lw5_79543'
expected={FILES!r}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
root.mkdir(parents=True,exist_ok=True)
assert shutil.disk_usage(root).free > 120*1024**3+1500000000, 'Disk reserve'
ready=True
for n,s in expected.items():
 p=target/n
 if p.exists():
  assert sha(p)==s, 'Existing destination differs: '+n
 else:ready=False
incoming.mkdir(parents=True,exist_ok=True)
print(json.dumps({{'ready':ready,'incoming':str(incoming),'target':str(target)}}))
''')
            state['remote_preflight'] = setup
            if not setup['ready']:
                state['status'] = 'TRANSFERRING'
                state['log'] = str(RUN / 'rsync.log')
                record(state)
                command = ['rsync', '-a', '-z', '--compress-level=3', '--partial',
                           '--partial-dir=.rsync-partial', '--timeout=180', '--bwlimit=20480',
                           '--info=progress2', '--stats', '-e',
                           'ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=4',
                           *[str(SOURCE / name) for name in FILES],
                           HOST + ':' + setup['incoming'] + '/']
                with (RUN / 'rsync.log').open('a') as log:
                    child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                    state['rsync_pid'] = child.pid
                    record(state)
                    result = child.wait()
                if result:
                    raise RuntimeError('rsync failed with code ' + str(result))
            state['status'] = 'VERIFYING_REMOTE'
            record(state)
            receipt = remote(f'''
import datetime, hashlib, json, os
from pathlib import Path
root=Path({REMOTE!r})
incoming=root/'incoming/lw5_79543'
target=root/'assets/lw5_79543'
expected={FILES!r}
already_ready={setup['ready']!r}
files={{}}
for name,wanted in expected.items():
 p=(target if already_ready else incoming)/name
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8<<20),b''):h.update(block)
 assert h.hexdigest()==wanted, 'Remote SHA256 mismatch: '+name
 files[name]={{'sha256':h.hexdigest(),'bytes':p.stat().st_size,'path':str(target/name)}}
target.mkdir(parents=True,exist_ok=True)
if not already_ready:
 for name in expected:os.replace(incoming/name,target/name)
receipt={{'status':'REMOTE_SHA256_VERIFIED','verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':files,'training_started':False}}
tmp=target/'VERIFIED.json.tmp'
tmp.write_text(json.dumps(receipt,indent=2)+'\\n')
os.replace(tmp,target/'VERIFIED.json')
print(json.dumps(receipt))
''')
            for base in (RUN, REPORT):
                save(base / 'remote_weight_verified.json', receipt)
            state.update(status='REMOTE_SHA256_VERIFIED', receipt=receipt, finished_utc=now())
            record(state)
            print(json.dumps(state), flush=True)
        except Exception as error:
            state.update(status='TRANSFER_OR_VERIFICATION_FAILED', error=str(error), failed_utc=now())
            record(state)
            raise


if __name__ == '__main__':
    os.nice(15)
    main()
