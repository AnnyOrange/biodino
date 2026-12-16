#!/usr/bin/env python3
"""Prioritize smaller formal S+ global jobs after B completes on hxw."""

import argparse
import json
from pathlib import Path


ORDER = {'20tb_b': 0, '20tb_splus': 1, '20tb_hplus': 2}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, required=True)
    args = parser.parse_args()
    out = args.workspace / 'outputs/02_eval_runs/unified_paper'
    arms = {model['model']: model['arm'] for model in
            json.loads((out / 'config.json').read_text())['models']}
    destination = out / 'global_queue.json'
    queue = json.loads(destination.read_text())
    tasks = queue['tasks']
    before = {job['key'] for job in tasks}
    if len(tasks) != 754 or len(before) != len(tasks):
        raise ValueError('Formal global queue identity changed')
    completed = sum(Path(job['result']).is_file() for job in tasks)
    tasks.sort(key=lambda job: (ORDER[arms[job['model']]], job['model'], job['dataset']))
    if {job['key'] for job in tasks} != before:
        raise ValueError('Queue membership changed')
    temp = destination.with_suffix('.tmp')
    temp.write_text(json.dumps(queue, indent=2) + '\n')
    temp.replace(destination)
    print(json.dumps(dict(tasks=len(tasks), completed_unchanged=completed,
                          first_pending=next(job['key'] for job in tasks
                                             if not Path(job['result']).is_file()))))


if __name__ == '__main__':
    main()
