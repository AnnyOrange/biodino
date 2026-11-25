"""v2 (paper convention): validation run + three final fits per species and mode.

Handoff copy of our schedule_v2.py. The job definitions are unchanged:
  <species>/<mode>/validation : train_v2.py <manifest> <out> <mode> 17 --patience 8
  <species>/<mode>/seed_<s>   : train_v2.py <manifest> <out> <mode> <s> --patience 8 --final
                                --schedule-epochs 100 --epochs <validation best_epoch>
                                for s in 17, 23, 42
Differences (scheduling only, no protocol change):
  * paths from paths.py (--work, --crops, --dinov3-repo, --backbone-ckpt, --backbone-config);
  * default modes = the main experiment only (biodino7b_frozen_attn_reg); others via --modes;
  * the official EmbryoNet ONNX phase is not run: its predictions are shipped in
    ../reference/results/<species>/official/ and score_v2.py reads them from there;
  * final fits start after the validation run has written best_epoch (our run let them run
    ahead and evaluated the saved selected epoch, which gives the same model because the
    schedule length is fixed by --schedule-epochs; --run-ahead restores that behaviour);
  * GPU packing is configurable (--gpus, --per-gpu, --min-free-mib); our H100 runs stacked up
    to 8 ViT-L jobs per GPU, the 7B default is 1 job per GPU.
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

CODE = Path(__file__).resolve().parent


class AdoptedProcess:
    def __init__(self, pid, output):
        self.pid = pid
        self.output = output

    def poll(self):
        try:
            argv = Path(f'/proc/{self.pid}/cmdline').read_bytes().split(b'\0')
        except FileNotFoundError:
            argv = []
        return None if os.fsencode(self.output) in argv else 0


SPECIES = ('medaka', 'stickleback')
MAIN_MODES = ('biodino7b_frozen_attn_reg',)
# Every token-head mode in our campaign used patience 8 (frozen_attn_reg, hplus_*); the 7B
# main mode inherits frozen_attn_reg's settings.
PATIENCE8 = {'frozen_attn_reg', 'hplus_frozen_attn', 'hplus_frozen_meanfilm', 'biodino7b_frozen_attn_reg'}
SEEDS = (17, 23, 42)


def gpu_free():
    data = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
        text=True)
    return {int(row.split(',')[0]): int(row.split(',')[1]) for row in data.splitlines()}


def main():
    paths.apply_cli()
    p = argparse.ArgumentParser()
    p.add_argument('--species', nargs='+', default=list(SPECIES), choices=SPECIES)
    p.add_argument('--modes', nargs='+', default=list(MAIN_MODES),
                   help='default: the main experiment only. Supplementary: any train_v2 mode')
    p.add_argument('--gpus', type=int, nargs='+', default=None, help='GPU indices to use (default all)')
    p.add_argument('--per-gpu', type=int, default=1, help='max concurrent jobs per GPU')
    p.add_argument('--min-free-mib', type=int, default=40000, help='free memory needed to start a job')
    p.add_argument('--reserve-mib', type=int, default=40000, help='memory booked for a just-started job')
    p.add_argument('--run-ahead', action='store_true',
                   help='start final fits before validation finishes (our original behaviour)')
    p.add_argument('--batch', type=int, default=None,
                   help='microbatch passed to train_v2 (default 32 = protocol; effective batch stays 64)')
    a = p.parse_args()
    work = paths.work()
    results = work / 'results'
    os.chdir(work)
    results.mkdir(exist_ok=True)
    jobs = {}
    for s, mode in itertools.product(a.species, a.modes):
        jobs[f'{s}/{mode}/validation'] = ('validation', s, mode, SEEDS[0])
    for seed, s, mode in itertools.product(SEEDS, a.species, a.modes):
        jobs[f'{s}/{mode}/seed_{seed}'] = ('final', s, mode, seed)
    active, failed, combinations = {}, {}, {}
    status_path = results / 'status.json'
    if status_path.exists():
        previous = json.loads(status_path.read_text())
        for key, value in previous['running'].items():
            process = AdoptedProcess(value['pid'], results / key)
            if process.poll() is None:
                active[key] = value['gpu'], process
    while True:
        for s in a.species:
            manifest = work / f'{s}_manifest.json'
            if s not in combinations and not manifest.exists() and all(
                (work / f'{s}_{split}.json').exists() for split in ('test', 'train')
            ):
                combinations[s] = subprocess.run([sys.executable, str(CODE / 'prepare_v2.py'), s, 'combine'],
                                                 check=False).returncode
        for key, (gpu, proc) in list(active.items()):
            rc = proc.poll()
            if rc is not None:
                active.pop(key)
                if rc or not (results / key / 'result.json').exists():
                    failed[key] = rc
                print('EXIT', key, rc, flush=True)
        done = {key for key in jobs if (results / key / 'result.json').exists()}
        free = gpu_free()
        if a.gpus is not None:
            free = {g: m for g, m in free.items() if g in a.gpus}
        for key, (phase, s, mode, seed) in jobs.items():
            if key in done or key in active or key in failed:
                continue
            if (work / 'STOP').exists():
                continue
            if not (work / f'{s}_manifest.json').exists():
                continue
            args = [str(CODE / 'train_v2.py'), str(work / f'{s}_manifest.json'), str(results / key), mode, str(seed)]
            if mode in PATIENCE8:
                args += ['--patience', '8']
            if a.batch:
                args += ['--batch', str(a.batch)]
            if phase == 'final':
                selection = results / s / mode / 'validation/result.json'
                if f'{s}/{mode}/validation' in failed and not selection.exists():
                    failed[key] = 'validation_failed'
                    continue
                args += ['--final', '--schedule-epochs', '100']
                if selection.exists():
                    args += ['--epochs', str(json.loads(selection.read_text())['best_epoch'])]
                elif a.run_ahead:  # evaluated at the validation-selected epoch (same schedule)
                    args += ['--epochs', '100', '--selection', str(selection)]
                else:
                    continue
            load = {g: sum(1 for gpu, _ in active.values() if gpu == g) for g in free}
            available = sorted((g for g, mem in free.items() if mem >= a.min_free_mib and load[g] < a.per_gpu),
                               key=lambda g: (load[g], -free[g], g))
            if not available:
                break
            gpu = available[0]
            log = results / key / 'run.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                       MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2')
            with log.open('a') as out:
                proc = subprocess.Popen(['nice', '-n', '15', sys.executable, '-u', *args],
                                        stdout=out, stderr=out, env=env)
            active[key] = gpu, proc
            free[gpu] -= a.reserve_mib  # memory not yet allocated by the new job
            print('START', key, gpu, proc.pid, flush=True)
        status = dict(done=sorted(done), running={k: {'gpu': v[0], 'pid': v[1].pid} for k, v in active.items()},
                      failed=failed, manifest_build_exit_codes=combinations,
                      pending=sorted(set(jobs) - done - set(active) - set(failed)))
        tmp = results / 'status.tmp'
        tmp.write_text(json.dumps(status, indent=2))
        tmp.replace(results / 'status.json')
        if len(done) == len(jobs):
            break
        if not active and not set(jobs) - done - set(failed):
            print('finished with failures', failed, flush=True)
            break
        time.sleep(15)


if __name__ == '__main__':
    main()
