"""Schedule two official comparisons, six development runs and 18 final fits."""
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from archives import WORK, ROOT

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


RESULTS = WORK / 'results'
SPECIES = ('medaka', 'stickleback')
MODES = ('frozen', 'lora', 'full')
SEEDS = (17, 23, 42)


def gpu_free():
    data = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
        text=True)
    return {int(row.split(',')[0]): int(row.split(',')[1]) for row in data.splitlines()}


def main():
    os.chdir(WORK)
    RESULTS.mkdir(exist_ok=True)
    jobs = {}
    for s in SPECIES:
        jobs[f'{s}/official'] = ('official', s, None, None)
    for s, mode in itertools.product(SPECIES, MODES):
        jobs[f'{s}/{mode}/validation'] = ('validation', s, mode, SEEDS[0])
    for seed, s, mode in itertools.product(SEEDS, SPECIES, MODES):
        jobs[f'{s}/{mode}/seed_{seed}'] = ('final', s, mode, seed)
    active, failed, combinations = {}, {}, {}
    status_path = RESULTS / 'status.json'
    if status_path.exists():
        previous = json.loads(status_path.read_text())
        for key, value in previous['running'].items():
            process = AdoptedProcess(value['pid'], RESULTS / key)
            if process.poll() is None:
                active[key] = value['gpu'], process
    while True:
        for s in SPECIES:
            manifest = WORK / f'{s}_manifest.json'
            if s not in combinations and not manifest.exists() and all(
                (WORK / f'{s}_{split}.json').exists() for split in ('test', 'train')
            ):
                combinations[s] = subprocess.run([sys.executable, 'prepare.py', s, 'combine'],
                                                 check=False).returncode
        for key, (gpu, proc) in list(active.items()):
            rc = proc.poll()
            if rc is not None:
                active.pop(key)
                if rc or not (RESULTS / key / 'result.json').exists():
                    failed[key] = rc
                print('EXIT', key, rc, flush=True)
        done = {key for key in jobs if (RESULTS / key / 'result.json').exists()}
        free = gpu_free()
        used = {gpu for gpu, proc in active.values()}
        for key, (phase, s, mode, seed) in jobs.items():
            if key in done or key in active or key in failed:
                continue
            if (ROOT / 'STOP_EMBRYONET_FIG4').exists():
                continue
            if phase == 'official' and (WORK / f'{s}_test.json').exists() and (WORK / 'deps_cuda12/onnxruntime').exists():
                args = ['official_eval.py', s, str(RESULTS / key)]
            elif phase != 'official' and (WORK / f'{s}_manifest.json').exists():
                args = ['train.py', str(WORK / f'{s}_manifest.json'), str(RESULTS / key), mode, str(seed)]
                if phase == 'final':
                    selection = RESULTS / s / mode / 'validation/result.json'
                    if not selection.exists():
                        continue
                    epochs = json.loads(selection.read_text())['best_epoch']
                    args += ['--final', '--epochs', str(epochs)]
            else:
                continue
            available = sorted((g for g, mem in free.items() if mem >= 38000 and g not in used),
                               key=lambda g: (-free[g], g))
            if not available:
                break
            gpu = available[0]
            log = RESULTS / key / 'run.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                       MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2',
                       PYTHONPATH=str(WORK / 'deps_cuda12') if phase == 'official' else '')
            with log.open('a') as out:
                proc = subprocess.Popen(['nice', '-n', '15', sys.executable, '-u', *args],
                                        stdout=out, stderr=out, env=env)
            active[key] = gpu, proc
            used.add(gpu)
            print('START', key, gpu, proc.pid, flush=True)
        status = dict(done=sorted(done), running={k: {'gpu': v[0], 'pid': v[1].pid} for k, v in active.items()},
                      failed=failed, manifest_build_exit_codes=combinations,
                      pending=sorted(set(jobs) - done - set(active) - set(failed)))
        tmp = RESULTS / 'status.tmp'
        tmp.write_text(json.dumps(status, indent=2))
        tmp.replace(RESULTS / 'status.json')
        if len(done) == len(jobs):
            break
        time.sleep(15)


if __name__ == '__main__':
    main()
