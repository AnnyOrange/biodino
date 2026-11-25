#!/usr/bin/env python3
"""Run the TrypTag v2 pipeline on one pack: Dev screening -> rule-based selection -> Cal/Test (once) ->
stability seeds -> label-budget runs.  All selection uses Dev only (records_v2 without --final)."""
from __future__ import annotations
import argparse, json, os, subprocess, time
from pathlib import Path

import sys
PY = sys.executable
ROOT = None  # set from --root
COMMON = ['--labels', 'labels_v2.jsonl', '--nodes', 'ontology_nodes.json']


def run_parallel(jobs, gpus):
    """jobs: list of (name, argv). One job per GPU slot at a time."""
    free = list(gpus); running = {}
    queue = list(jobs)
    while queue or running:
        while queue and free:
            name, argv = queue.pop(0); g = free.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
            log = open(ROOT / 'logs' / f'{name}.log', 'w')
            running[name] = (subprocess.Popen(['nice', '-n', '5', PY] + argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), g)
            print('start', name, 'gpu', g, flush=True)
        time.sleep(5)
        for name, (pr, g) in list(running.items()):
            if pr.poll() is not None:
                print('end', name, 'rc', pr.returncode, flush=True)
                free.append(g); del running[name]


def train_argv(pack, out, cfg, seed=0, extra=()):
    m, protein, wd, dr, tw = cfg
    return ['code/mil_v2.py', 'train', '--pack', pack, *COMMON, '--out', out, '--model', m,
            '--protein', protein, '--wd', wd, '--dropout', dr, '--tmpl-weight', tw,
            '--seed', str(seed), *(['--feat-on-gpu'] if FEAT_GPU else []), *extra]


def cname(cfg):
    return '_'.join(cfg)


def records(run, final, out=None):
    argv = [PY, 'code/records_v2.py', '--run', run, *COMMON] + (['--final'] if final else []) + (['--out', out] if out else [])
    subprocess.run(argv, cwd=ROOT, check=True, stdout=open(ROOT / 'logs' / (Path(run).name + ('_final' if final else '_dev') + '.rec.log'), 'w'))
    return json.load(open(ROOT / (out or f'{run}/records.json')))


def main():
    global FEAT_GPU, ROOT
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True, help='working directory (holds code/, labels_v2.jsonl, ontology_nodes.json, budget_subsets/, packs)')
    p.add_argument('--pack', required=True)
    p.add_argument('--tag', required=True)
    p.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    p.add_argument('--feat-on-gpu', action='store_true')
    p.add_argument('--only', default='', help='skip screening; use this config "MODEL:protein"')
    p.add_argument('--max-cells', type=int, default=256)
    p.add_argument('--dev-only', action='store_true', help='stop after Dev selection (no Test scoring)')
    a = p.parse_args()
    FEAT_GPU = a.feat_on_gpu
    ROOT = Path(a.root).resolve()
    gpus = [int(x) for x in a.gpus.split(',')]
    base = f'runs_{a.tag}'
    (ROOT / base).mkdir(exist_ok=True); (ROOT / 'logs').mkdir(exist_ok=True)
    extra = ['--max-cells', str(a.max_cells)]
    # Dev grid (Addendum B): model x protein x weight decay x dropout x template-loss weight
    configs = []
    for m in ('M0', 'M1', 'M2'):
        for pr in ('pgray', 'pgreen'):
            for wd in ('1e-2', '1e-1'):
                for dr in (('0.0',) if m == 'M0' else ('0.1', '0.3')):
                    for tw in ('0.5', '2'):
                        configs.append((m, pr, wd, dr, tw))
    if a.only:
        configs = [tuple(a.only.split(':'))]
    # 1) screening (Dev only)
    run_parallel([(f'{a.tag}_{cname(c)}_s0', train_argv(a.pack, f'{base}/{cname(c)}_s0', c, 0, extra))
                  for c in configs if not (ROOT / base / f'{cname(c)}_s0' / 'pred.npz').exists()], gpus)
    dev = {}
    for c in configs:
        r = records(f'{base}/{cname(c)}_s0', final=False, out=f'{base}/{cname(c)}_s0/records_dev.json')
        lw = r['levels']['rec_lw']['dev']
        dev[':'.join(c)] = dict(dev_cov90=lw['coverage'] or 0.0, dev_acc=lw['acceptance'], dev_macro_ap=r['dev_macro_ap'],
                                dev_top1=lw['top1_exact_all'], cal_cov=r['levels']['rec_lw']['cal']['coverage'])
    choice = max(dev, key=lambda k: (round(dev[k]['dev_cov90'], 3), dev[k]['dev_macro_ap']))
    json.dump(dict(rule='max Dev LW coverage at >=90% Dev acceptance; tie-break Dev macro-AP', dev=dev, choice=choice,
                   time=time.strftime('%Y-%m-%d %H:%M:%S %Z')), open(ROOT / base / 'SELECTION.json', 'w'), indent=1)
    print('SELECTED', choice, json.dumps(dev[choice]), flush=True)
    if a.dev_only:
        return
    best = tuple(choice.split(':')); bn = cname(best)
    # 2) seeds (stability + ensemble candidate) and budget runs for the selected configuration
    jobs = []
    for s in (1, 2):
        if not (ROOT / base / f'{bn}_s{s}' / 'pred.npz').exists():
            jobs.append((f'{a.tag}_{bn}_s{s}', train_argv(a.pack, f'{base}/{bn}_s{s}', best, s, extra)))
    for pct in (10, 25):
        for d in range(10):
            out = f'{base}/budget_p{pct}_d{d}'
            if not (ROOT / out / 'pred.npz').exists():
                jobs.append((f'{a.tag}_b{pct}_{d}', train_argv(a.pack, out, best, 0,
                                                               extra + ['--subset-genes', f'budget_subsets/p{pct}_d{d}.json'])))
    run_parallel(jobs, gpus)
    # ensemble candidate (mean of seed 0-2 probabilities); kept only if it wins the same Dev rule
    subprocess.run([PY, 'code/ensemble_v2.py', '--runs', *[f'{base}/{bn}_s{s}' for s in (0, 1, 2)], '--out', f'{base}/{bn}_ens3'],
                   cwd=ROOT, check=True)
    r = records(f'{base}/{bn}_ens3', final=False, out=f'{base}/{bn}_ens3/records_dev.json')
    ens = dict(dev_cov90=r['levels']['rec_lw']['dev']['coverage'] or 0.0, dev_macro_ap=r['dev_macro_ap'])
    use_ens = (round(ens['dev_cov90'], 3), ens['dev_macro_ap']) > (round(dev[choice]['dev_cov90'], 3), dev[choice]['dev_macro_ap'])
    final_run = f'{base}/{bn}_ens3' if use_ens else f'{base}/{bn}_s0'
    sel = json.load(open(ROOT / base / 'SELECTION.json')); sel.update(ensemble_dev=ens, use_ensemble=use_ens, final_run=final_run)
    json.dump(sel, open(ROOT / base / 'SELECTION.json', 'w'), indent=1)
    print('FINAL RUN', final_run, flush=True)
    # 3) Test scoring (after choice is frozen)
    summary = dict(choice=choice, final_run=final_run, configs={}, seeds={}, budget={})
    r = records(final_run, final=True, out=f'{final_run}/records_final.json')
    summary['final'] = dict(test_macro_ap=r['test_macro_ap_quant'], **{lvl: r['levels'][lvl]['test'] for lvl in ('rec_lw', 'rec_loc', 'rec_full')})
    for c in configs:
        mm = cname(c)
        r = records(f'{base}/{mm}_s0', final=True, out=f'{base}/{mm}_s0/records_final.json')
        summary['configs'][':'.join(c)] = dict(test_macro_ap=r['test_macro_ap_quant'],
                                                **{lvl: r['levels'][lvl]['test'] for lvl in ('rec_lw', 'rec_loc', 'rec_full')})
    for s in (0, 1, 2):
        r = records(f'{base}/{bn}_s{s}', final=True, out=f'{base}/{bn}_s{s}/records_final.json')
        summary['seeds'][s] = dict(test_macro_ap=r['test_macro_ap_quant'], rec_lw=r['levels']['rec_lw']['test'])
    for pct in (10, 25):
        for d in range(10):
            run = f'{base}/budget_p{pct}_d{d}'
            r = records(run, final=True, out=f'{run}/records_final.json')
            r['budget_pct'] = pct
            json.dump(r, open(ROOT / run / 'records_final.json', 'w'))
            summary['budget'][f'p{pct}_d{d}'] = dict(test_macro_ap=r['test_macro_ap_quant'], rec_lw=r['levels']['rec_lw']['test'],
                                                     n_templates=r['levels']['rec_lw']['n_templates'], n_train_genes=r['n_train_genes'])
    json.dump(summary, open(ROOT / base / 'SUMMARY.json', 'w'), indent=1)
    subprocess.run([PY, 'code/plot_fig4_v2.py', '--main', f'{final_run}/records_final.json',
                    '--budget-glob', f'{base}/budget_p*_d*/records_final.json', '--nodes', 'ontology_nodes.json',
                    '--out', f'{base}/figures'], cwd=ROOT)
    subprocess.run([PY, 'code/plot_examples_v2.py', '--records', f'{final_run}/records_final.json', '--manifest',
                    'manifest_v2.jsonl', '--labels', 'labels_v2.jsonl', '--out', f'{base}/figures'], cwd=ROOT)
    (ROOT / base / 'DONE').write_text(final_run + '\n')
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
