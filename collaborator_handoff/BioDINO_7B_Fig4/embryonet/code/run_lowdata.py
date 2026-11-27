"""Medaka label-budget runs (Fig. 4 EmbryoNet supplement), handoff version.

Job definitions are those of our run_lowdata.py (BioPano-L), only the backbone changes:
  results_lowdata/medaka/frac_<pct>/<mode>/draw_<d> :
      train_v2.py <work>/medaka_manifest.json <out> <mode> <seed> --train-fraction <f> --subset-seed <d>
  fractions 5, 10, 25, 50, 75 % (10 embryo draws each) and 100 % (3 draws);
  draws 0, 1, 2 use training seeds 17, 23, 42; draws 3-9 use seed 100 + draw;
  modes biodino7b_frozen_meanfilm and biodino7b_frozen_attn_reg (same heads and hyperparameters as
  our frozen_meanfilm / frozen_attn_reg).
With --train-fraction, train_v2 subsamples whole training embryos (seeded by --subset-seed), selects the
epoch on the validation embryos and tests that epoch; it does not refit on train+validation. The 100 %
points of this curve are therefore NOT the main-experiment numbers (those refit on train+validation).
Paths come from paths.py (--work, --crops, --dinov3-repo, --backbone-ckpt, --backbone-config).
"""
import argparse
import itertools
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

CODE = Path(__file__).resolve().parent
FRACTIONS = (0.05, 0.10, 0.25, 0.50, 0.75, 1.0)
MODES = ('biodino7b_frozen_meanfilm', 'biodino7b_frozen_attn_reg')
DRAWS = ((0, 17), (1, 23), (2, 42)) + tuple((d, 100 + d) for d in range(3, 10))


def gpu_free():
    data = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    return {int(r.split(',')[0]): int(r.split(',')[1]) for r in data.splitlines()}


def main():
    paths.apply_cli()
    p = argparse.ArgumentParser()
    p.add_argument('--fractions', type=float, nargs='+', default=list(FRACTIONS))
    p.add_argument('--modes', nargs='+', default=list(MODES))
    p.add_argument('--draws', type=int, default=10, help='embryo draws per sub-sampled fraction (100 %% always uses 3)')
    p.add_argument('--gpus', type=int, nargs='+', default=None)
    p.add_argument('--per-gpu', type=int, default=1)
    p.add_argument('--min-free-mib', type=int, default=40000)
    p.add_argument('--reserve-mib', type=int, default=40000)
    p.add_argument('--batch', type=int, default=None, help='microbatch passed to train_v2 (default 32 = protocol)')
    a = p.parse_args()
    work = paths.work(); out_root = work / 'results_lowdata'; os.chdir(work)
    jobs = []
    for frac, mode in itertools.product(a.fractions, a.modes):
        for subset, seed in DRAWS[:3 if frac >= 1 else a.draws]:
            out = out_root / 'medaka' / f'frac_{int(round(frac * 100)):03d}' / mode / f'draw_{subset}'
            args = [str(CODE / 'train_v2.py'), str(work / 'medaka_manifest.json'), str(out), mode, str(seed),
                    '--train-fraction', str(frac), '--subset-seed', str(subset)]
            if a.batch:
                args += ['--batch', str(a.batch)]
            jobs.append((out, args))
    active = {}
    while jobs or active:
        for out, (gpu, proc) in list(active.items()):
            if proc.poll() is not None:
                print('EXIT', out, proc.returncode, flush=True); active.pop(out)
        free = gpu_free()
        if a.gpus is not None:
            free = {g: m for g, m in free.items() if g in a.gpus}
        while jobs and not (work / 'STOP').exists():
            out, args = jobs[0]
            if (out / 'result.json').exists():
                jobs.pop(0); continue
            load = {g: sum(1 for x, _ in active.values() if x == g) for g in free}
            ok = sorted((g for g, m in free.items() if m >= a.min_free_mib and load[g] < a.per_gpu), key=lambda g: (load[g], -free[g]))
            if not ok:
                break
            gpu = ok[0]; jobs.pop(0); out.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                       OPENBLAS_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2')
            with (out / 'run.log').open('a') as log:
                proc = subprocess.Popen(['nice', '-n', '15', sys.executable, '-u', *args], stdout=log, stderr=log, env=env)
            active[out] = (gpu, proc); free[gpu] -= a.reserve_mib
            print('START', out, gpu, proc.pid, flush=True)
        if (work / 'STOP').exists() and not active:
            break
        time.sleep(20)


if __name__ == '__main__':
    main()
