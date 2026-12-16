#!/usr/bin/env python3
"""Build the isolated hxw single-seed formal retrieval/clustering queue."""

import argparse
import json
from pathlib import Path


DATASETS = {
    'nct-crc-he-1k': 'run_sbh_formal_retrieval_seed0.py',
    'crc-val-he-7k': 'run_sbh_formal_retrieval_seed0.py',
    'nct-crc-he-100': 'run_sbh_formal_retrieval_seed0.py',
    'lc25000': 'run_sbh_formal_retrieval_seed0.py',
    'hpa-subcellular': 'run_sbh_formal_hpa_retrieval_seed0.py',
    'rxrx1-cross': 'run_sbh_formal_rxrx1_seed0.py',
    'rxrx3-core': 'run_sbh_formal_rxrx3_seed0.py',
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, required=True)
    args = parser.parse_args()
    repo = args.workspace.resolve()
    out = repo / 'outputs/02_eval_runs/unified_paper'
    models = json.loads((out / 'config.json').read_text())['models']
    jobs = []
    for model in models:
        name = model['model']
        for dataset, entrypoint in DATASETS.items():
            key = f'{name}__retrieval_clustering__{dataset}__seed0'
            extra_args = ['--dataset', dataset] if entrypoint == 'run_sbh_formal_retrieval_seed0.py' else []
            required = [str(repo / 'outputs/02_eval_inputs/formal_v4' /
                            f'{dataset}_retrieval_manifest.json')]
            if dataset == 'rxrx3-core':
                required += [str(repo / 'outputs/02_eval_inputs/formal_v3/rxrx3-core' / file)
                             for file in ('images.npy', 'labels.npy', 'metadata.json')]
            if dataset == 'rxrx1-cross':
                required += [str(out / 'validation/rxrx1_v4_member_hashes.json'),
                             str(out / 'prepared_inputs/rxrx1_v4_complete_core.zip')]
            host_peak = (32 if dataset == 'lc25000' else
                         24 if dataset == 'rxrx1-cross' else
                         16 if model['arm'] == '20tb_hplus' or dataset in
                         ('hpa-subcellular', 'rxrx3-core') else 8)
            jobs.append(dict(key=key, model=name, task='retrieval_clustering',
                             dataset=dataset, fold='fixed', seed=0,
                             entrypoint=entrypoint, args=['--model', name, *extra_args],
                             claim_key='retrieval_' + name,
                             min_free_mib=16000 if model['arm'] == '20tb_hplus' else 8000,
                             expected_peak_mib=12000 if model['arm'] == '20tb_hplus' else 6000,
                             host_peak_mib=host_peak * 1024,
                             requires=required,
                             result=str(out / 'results' / name / 'retrieval_clustering' /
                                        dataset / 'component_result.json'),
                             log=str(out / 'logs' / f'{key}.log')))
    destination = out / 'retrieval_queue.json'
    temp = destination.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(scope='Formal V4-ID retrieval and clustering, seed0',
                                    tasks=jobs), indent=2) + '\n')
    temp.replace(destination)
    print(json.dumps(dict(models=len(models), datasets=list(DATASETS), tasks=len(jobs))))


if __name__ == '__main__':
    main()
