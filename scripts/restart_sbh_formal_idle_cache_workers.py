#!/usr/bin/env python3
"""Retire only idle dense-cache controllers so revised admission takes effect."""

import json
import os
from pathlib import Path
import signal


OUT = Path('/home/xzj/biodino_archive/temporary_evaluation/20TB/sbh/formal_id_seed0/repo/outputs/02_eval_runs/unified_paper')
SCRIPT = str(OUT.parents[2] / 'scripts/unified_paper_queue.py')
QUEUE = str(OUT / 'segmentation_cache_queue.json')


def main():
    stopped = []
    for gpu in range(8):
        state = OUT / 'states' / f'worker_5090-hxw-xzj_gpu{gpu}_slot6.json'
        if not state.is_file():
            continue
        record = json.loads(state.read_text())
        if record.get('status') not in ('waiting', 'waiting_host_memory') or 'child_pid' in record:
            continue
        pid = record['pid']
        try:
            args = [os.fsdecode(item) for item in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if item]
            if SCRIPT not in args or QUEUE not in args or args[args.index('--slot') + 1] != '6':
                continue
            if (Path(f'/proc/{pid}/task/{pid}/children').read_text().strip() or
                    json.loads(state.read_text()).get('status') not in ('waiting', 'waiting_host_memory')):
                continue
            os.kill(pid, signal.SIGTERM)
            stopped.append(pid)
        except (FileNotFoundError, ProcessLookupError, OSError, ValueError, IndexError):
            continue
    print(json.dumps(dict(retired_idle_cache_workers=stopped)))


if __name__ == '__main__':
    main()
