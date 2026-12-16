"""Medaka label-budget runs: frozen BioPanorama + v2 decoders on 5/10/25/100 % of training embryos."""
import itertools
import os
from pathlib import Path
import subprocess
import sys
import time

V2 = Path('/home/suxin/usb_device/biodino_fig4_datasets/campaign/v2_paper')
OUT = V2 / 'results_lowdata'
FRACTIONS = (0.05, 0.10, 0.25, 1.0)
DECODERS = ('frozen_meanfilm', 'frozen_attn_reg')  # validation-selected primary, attention control
DRAWS = ((0, 17), (1, 23), (2, 42))  # (subset seed, training seed)
# 2026-11-23: 10 independent embryo draws for the sub-sampled budgets (draws 3-9 use seed 100+draw)
EXTRA_DRAWS = tuple((d, 100 + d) for d in range(3, 10))
PER_GPU = 3
GPUS = range(8)


def main():
    os.chdir(V2)
    OUT.mkdir(exist_ok=True)
    jobs = []
    combos = list(itertools.product(FRACTIONS, DECODERS, DRAWS))
    combos += [(f, d, x) for f, d, x in itertools.product(FRACTIONS, DECODERS, EXTRA_DRAWS) if f < 1]
    for frac, dec, (subset, seed) in combos:
        out = OUT / 'medaka' / f'frac_{int(round(frac * 100)):03d}' / dec / f'draw_{subset}'
        jobs.append((out, ['train_v2.py', str(V2 / 'medaka_manifest.json'), str(out), dec, str(seed),
                           '--train-fraction', str(frac), '--subset-seed', str(subset)]))
    active = {}
    while jobs or active:
        for out, proc in list(active.items()):
            if proc.poll() is not None:
                print('EXIT', out, proc.returncode, flush=True)
                active.pop(out)
        load = {g: sum(1 for p in active.values() if p.gpu == g) for g in GPUS}
        while jobs:
            out, args = jobs[0]
            if (out / 'result.json').exists():
                jobs.pop(0)
                continue
            gpu = min(GPUS, key=lambda g: (load[g], g))
            if load[gpu] >= PER_GPU:
                break
            jobs.pop(0)
            out.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                       OPENBLAS_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2', PYTHONPATH='')
            with (out / 'run.log').open('a') as log:
                proc = subprocess.Popen(['nice', '-n', '15', sys.executable, '-s', '-u', *args],
                                        stdout=log, stderr=log, env=env)
            proc.gpu = gpu
            active[out] = proc
            load[gpu] += 1
            print('START', out, gpu, proc.pid, flush=True)
        time.sleep(20)


if __name__ == '__main__':
    main()
