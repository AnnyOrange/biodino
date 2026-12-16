#!/usr/bin/env python3
"""Supervisor for the H+ multi-teacher PHI-S pair on the main building.

user 2026-11-10 (update): E on 5090-zxr, F on 3090-qi, in parallel; both 8 GPUs x 32 x accumulation 4 (same layout).
One instance per host:  run_arms_zxr.py --host zxr --arms E_mt3_lw5weights
                        run_arms_zxr.py --host qi  --arms F_mt3_phis   (python /home/bbnc/anaconda3/envs/dinov3)

1. Wait for the 16591 full DCP state pulled from hxw; its file SHA256 must equal hxw's (origin_dcp/16591.files.sha256).
2. Arms run one after the other on all 8 GPUs (8 x 32 x accumulation 4 = global 1024; 256 images per micro-step,
   as the 4-GPU hxw arms): E_mt3_lw5weights then F_mt3_phis.  An arm is launched only when every GPU has
   >= MIN_FREE_MIB free (other users' memory is never touched); a crashed arm resumes from its latest DCP state
   (max 3 failures).  Running arms of an earlier supervisor instance are adopted, never duplicated.
3. Exports (eval/training_<step>) are discovered by the S+/B FM-ID watcher on the shared repo -> tests on qi.
STOP file in the workspace: no new launches.  Never deletes a checkpoint.
"""
import argparse, fcntl, hashlib, json, os, subprocess, time
from pathlib import Path

WS = Path('/mnt/huawei_deepcad/dinov3/outputs/01_training_runs/hplus_cls_fork_20261109')
FORK, UPDATES = 16591, 2048
FINAL = FORK + UPDATES
HOSTS = {  # smoke peak 18.8 GB/card (8 x 32, three bf16 teachers) + margin; other users' memory is never touched
    'zxr': dict(python='/home/lxy/miniconda3/envs/dinov3/bin/python', min_free=22000, port=29961),
    'qi': dict(python='/home/bbnc/anaconda3/envs/dinov3/bin/python', min_free=20000, port=29962),
}
_a = argparse.ArgumentParser(); _a.add_argument('--host', choices=HOSTS, required=True); _a.add_argument('--arms', nargs='+', required=True)
_a.add_argument('--min-free', type=int, help='override MiB required free on every GPU (B: no teachers, smaller)')
_a.add_argument('--gpus', default='0,1,2,3,4,5,6,7', help='CUDA device list of this supervisor (4+4 split on zxr)')
_a.add_argument('--port', type=int, help='torchrun master port')
_a.add_argument('--tag', default='', help='suffix for lock/log/state files when several supervisors share a host')
ARGS = _a.parse_args()
ARMS = ARGS.arms
GPUS, MB, PORT = ARGS.gpus, 32, (ARGS.port or HOSTS[ARGS.host]['port'])
MIN_FREE_MIB = ARGS.min_free or HOSTS[ARGS.host]['min_free']
PY = HOSTS[ARGS.host]['python']
OVERLAY = WS / 'pydeps_transformers4571'
LOG, STATE = WS / f'supervisor_{ARGS.host}{ARGS.tag}.log', WS / f'supervisor_{ARGS.host}{ARGS.tag}_state.json'


def log(msg):
    with LOG.open('a') as f:
        f.write(f"{time.strftime('%FT%TZ', time.gmtime())} {msg}\n")


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()


def origin_ready():
    d = WS / 'origin_dcp' / str(FORK)
    ok = WS / 'origin_dcp' / f'{FORK}.verified.json'
    if ok.exists():
        return True
    if not (d / '__0_0.distcp').is_file() or not (d / '.metadata').is_file():
        return False
    r = subprocess.run(['ssh', '-o', 'BatchMode=yes', '5090-hxw-xzj',
                        'cat /data/xzj_checkpoint_offload/biodino_hs6_weights/20TB/Hplus/cls_fork_20261109/origin_dcp/16591.files.sha256'],
                       capture_output=True, text=True, timeout=60)
    want = {l.split()[1]: l.split()[0] for l in r.stdout.splitlines() if len(l.split()) == 2}
    if set(want) != {'__0_0.distcp', '.metadata'}:
        log(f'hxw hash list not ready: {r.stdout.strip()[:200]} {r.stderr.strip()[:200]}')
        return False
    got = {name: sha(d / name) for name in want}
    if got != want:
        log(f'ORIGIN HASH MISMATCH {got} != {want}')
        (WS / 'STOP').write_text('origin DCP hash mismatch\n')
        return False
    ok.write_text(json.dumps(dict(fork=FORK, sha256=got, source='5090-hxw-xzj cls_fork_20261109/origin_dcp/16591',
                                  verified=time.time()), indent=2) + '\n')
    log(f'origin {FORK} verified {got}')
    return True


def final_of(arm):
    """Last update of the arm (train.max_updates is an exclusive bound); None = open-ended trunk."""
    import yaml
    mu = (yaml.safe_load((WS / 'arms' / arm / 'arm_config.yaml').read_text()).get('train') or {}).get('max_updates')
    return None if mu is None else int(mu) - 1


def complete(arm):
    f = final_of(arm)
    return f is not None and f in full_states(arm)


def full_states(arm):
    d = WS / 'arms' / arm / 'ckpt'
    return sorted(int(p.name) for p in d.glob('*') if p.name.isdigit() and (p / '.metadata').is_file()) if d.exists() else []


def gpus_free():
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, timeout=30).stdout
    free = {int(i): int(t) - int(u) for i, u, t in (l.split(',') for l in out.strip().splitlines())}
    return all(free.get(int(g), 0) >= MIN_FREE_MIB for g in GPUS.split(',')), free


def running_arm():
    for d in Path('/proc').glob('[0-9]*'):
        try:
            argv = [x.decode(errors='replace') for x in (d / 'cmdline').read_bytes().split(b'\0')]
        except OSError:
            continue
        if 'torch.distributed.run' in argv and '--output-dir' in argv:
            out = argv[argv.index('--output-dir') + 1]
            for arm in ARMS:
                if out == str(WS / 'arms' / arm):
                    return arm, int(d.name)
    return None


def launch(arm):
    out = WS / 'arms' / arm
    (out / 'ckpt').mkdir(parents=True, exist_ok=True)
    src, dst = WS / 'origin_dcp' / str(FORK), out / 'ckpt' / str(FORK)
    if not dst.exists():
        # hard links, no attribute preservation (the NFS export squashes ownership; cp -a fails on chown)
        subprocess.run(['cp', '-rl', str(src), str(dst)], check=True)
    for name in ('__0_0.distcp', '.metadata'):
        if (dst / name).stat().st_ino != (src / name).stat().st_ino:
            raise RuntimeError(f'{dst / name} is not a hard link of the verified origin state')
    first = full_states(arm) in ([], [FORK])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPUS, PYTHONPATH=f'{OVERLAY}:{WS / "code"}', PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MALLOC_ARENA_MAX='4',
               PYTORCH_ALLOC_CONF='expandable_segments:True', TORCH_NCCL_ASYNC_ERROR_HANDLING='1',
               NCCL_P2P_DISABLE='1', NCCL_IB_DISABLE='1')
    cmd = [PY, '-m', 'torch.distributed.run', '--nnodes=1', f'--nproc_per_node={len(GPUS.split(","))}',
           '--master_addr=127.0.0.1', f'--master_port={PORT}', 'dinov3/train/train.py',
           '--config-file', str(out / 'arm_config.yaml'), '--output-dir', str(out), '--seed', '0']
    if first:
        cmd += ['--expected-start-iteration', str(FORK + 1)]
    logf = open(out / f'attempt_{int(time.time())}.log', 'w')
    p = subprocess.Popen(cmd, cwd=str(WS / 'code'), stdout=logf, stderr=subprocess.STDOUT, env=env,
                         start_new_session=True)
    log(f'started {arm} pid={p.pid} from {max(full_states(arm) or [FORK])} first={first}')
    return p


def main():
    lock = open(WS / f'.supervisor_{ARGS.host}{ARGS.tag}.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = json.loads(STATE.read_text()) if STATE.exists() else dict(failures={})
    if not all((WS / 'arms' / a / 'arm_config.yaml').is_file() for a in ARMS):
        raise SystemExit('arm configs missing: run code/make_arm_configs_zxr.py first')
    log(f'supervisor start host={ARGS.host} arms={ARMS} python={PY}')
    proc, adopted_pid, current, waiting_logged = None, None, None, 0
    found = running_arm()
    if found:
        current, adopted_pid = found
        log(f'adopted running {current} pid={adopted_pid}')
    while True:
        if current:
            alive = (proc.poll() is None) if proc else Path(f'/proc/{adopted_pid}').exists()
            if not alive:
                done = complete(current)
                log(f'{current} exited rc={proc.returncode if proc else "adopted"} complete={done} states={full_states(current)}')
                if not done:
                    state['failures'][current] = state['failures'].get(current, 0) + 1
                proc, adopted_pid, current = None, None, None
        if not current and not (WS / 'STOP').exists() and origin_ready():
            todo = [a for a in ARMS if not complete(a) and state['failures'].get(a, 0) < 3]
            if todo:
                ok, free = gpus_free()
                if ok:
                    current, proc = todo[0], launch(todo[0])
                elif time.time() - waiting_logged > 1800:
                    log(f'waiting for GPU memory (need {MIN_FREE_MIB} MiB free on every GPU): {free}')
                    waiting_logged = time.time()
        state['current'] = current
        STATE.write_text(json.dumps(state, indent=2) + '\n')
        time.sleep(60)


if __name__ == '__main__':
    main()
