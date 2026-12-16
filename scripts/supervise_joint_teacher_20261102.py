#!/usr/bin/env python3
"""Restartable phase runner with shared GPU peak reservations and PID identities."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from supervise_sbh_20tb_hxw_20261027 import gpu_state, identity, available_ram_mib, tail_metric


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def descendants(pid):
    found = {pid}
    for _ in range(8):
        before = len(found)
        for path in Path('/proc').glob('[0-9]*/stat'):
            try:
                values = path.read_text().rsplit(')', 1)[1].split()
                if int(values[1]) in found:
                    found.add(int(path.parent.name))
            except (OSError, ValueError):
                continue
        if len(found) == before:
            break
    return found


def reserve(directory, gpu, own, peak):
    path = Path(directory) / (gpu['uuid'] + '.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = {k: v for k, v in read(path, {}).get('reservations', {}).items()
                   if identity(k) is not None and identity(k) == v.get('start_ticks')}
        entries.pop(str(os.getpid()), None)
        extra = sum(max(0, v['expected_peak_mib'] - gpu['apps'].get(int(k), 0))
                    for k, v in entries.items())
        actual = sum(used for pid, used in gpu['apps'].items() if pid in own)
        entries[str(os.getpid())] = dict(
            pid=os.getpid(), start_ticks=identity(os.getpid()), host=socket.gethostname(),
            task='joint_teacher_corrca_20261102', kind='training',
            expected_peak_mib=max(0, peak - actual), full_peak_mib=peak,
            descendant_used_mib=actual, updated=time.time(),
        )
        write(path, dict(reservations=entries, updated=time.time()))
    return extra, actual


def reserve_host(plan, own):
    """Expose remaining host peak to the existing evaluator admission guard."""
    sys.path.insert(0, plan['shared_scripts'])
    import unified_paper_host_admission as admission
    admission.DIRECTORY.mkdir(mode=0o700, exist_ok=True)
    physical = 0
    for pid in own:
        try:
            data = Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines()
            physical += int(next(line for line in data if line.startswith('Pss:')).split()[1]) * 1024
        except (OSError, StopIteration):
            pass
    path = admission.DIRECTORY / 'reservations.json'
    with (admission.DIRECTORY / 'admission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = admission.evaluators()
        prior = read(path, {})
        live = {pid: row for pid, row in prior.items()
                if int(pid) in rows and rows[int(pid)]['start'] == row['start']}
        parent_rss = rows.get(os.getpid(), {}).get('rss', 0)
        remaining = max(0, plan.get('host_peak_gib', 128) * 2**30 - physical)
        fits, details = admission.budget(*admission.memory(), rows, live,
                                         os.getpid(), remaining + parent_rss)
        live[str(os.getpid())] = dict(start=identity(os.getpid()), peak=remaining + parent_rss,
            full_peak=plan.get('host_peak_gib', 128) * 2**30,
            descendant_pss=physical, task='joint_teacher_corrca_training_20261102',
            status='admitted', updated=time.time())
        write(path, live)
    return fits, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign', type=Path, required=True)
    a = parser.parse_args()
    lock = (a.campaign / 'supervisor.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    state_path = a.campaign / 'status.json'
    state = read(state_path, dict(jobs={}, completed_stages=[]))
    children = {}
    while True:
        plan = read(a.campaign / 'plan.json')
        if not plan:
            raise RuntimeError('Missing plan.json')
        if (a.campaign / 'USER_PAUSED').exists():
            state['status'] = 'USER_PAUSED_NO_NEW_WORK'
            write(state_path, state)
            time.sleep(20)
            continue
        gpus = gpu_state()
        own = descendants(os.getpid())
        for job in state['jobs'].values():
            if identity(job.get('pid', -1)) == job.get('start_ticks') and job.get('start_ticks'):
                own.update(descendants(job['pid']))
        budgets = {}
        for i in range(8):
            extra, actual = reserve(plan['reservation_dir'], gpus[i], own, plan['training_peak_mib'])
            budgets[i] = dict(other_reserved_mib=extra, own_used_mib=actual,
                              other_used_mib=gpus[i]['used'] - actual)
        host_fits, host_budget = reserve_host(plan, own)
        state.update(updated=time.time(), supervisor_pid=os.getpid(),
                     supervisor_start_ticks=identity(os.getpid()), gpus=gpus, budgets=budgets,
                     ram_available_mib=available_ram_mib(),
                     metric=tail_metric(str(a.campaign / 'train')), host_budget=host_budget)
        pending = [stage for stage in plan['stages'] if stage['name'] not in state['completed_stages']]
        if not pending:
            state['status'] = 'ALL_STAGES_COMPLETE'
            write(state_path, state)
            return
        stage = pending[0]
        state['stage'] = stage['name']
        all_done = True
        for command in stage['jobs']:
            name = command['name']
            job = state['jobs'].setdefault(name, dict(attempts=0))
            if name in children and children[name].poll() is not None:
                job['returncode'] = children[name].returncode
                job['finished'] = time.time()
                job.setdefault('attempt_history', []).append({key: job.get(key) for key in
                    ('attempts', 'pid', 'start_ticks', 'started', 'finished', 'returncode', 'argv')})
                del children[name]
            outputs_ok = all(Path(p).is_file() for p in command.get('outputs', []))
            completion = read(command.get('completion_json', ''), {})
            if (command.get('completion_json') and outputs_ok and
                    completion.get('status') == 'COMPLETE' and
                    identity(job.get('pid', -1)) != job.get('start_ticks')):
                job['returncode'] = 0
            if job.get('returncode') == 0 and outputs_ok:
                job['status'] = 'COMPLETE'
                continue
            # A surviving child of a restarted supervisor retains its identity.
            if job.get('start_ticks') and identity(job.get('pid', -1)) == job['start_ticks']:
                job['status'] = 'RUNNING'
                all_done = False
                continue
            all_done = False
            # A successful process with delayed/missing output must be audited,
            # not replayed with a stale fixed expected-start iteration.
            if job.get('returncode') == 0:
                job['status'] = 'WAITING_FOR_COMMITTED_OUTPUTS'
                job['missing_outputs'] = [p for p in command.get('outputs', []) if not Path(p).is_file()]
                continue
            if job['attempts'] >= command.get('max_attempts', 3):
                job['status'] = 'FAILED_REQUIRES_REPAIR'
                continue
            if command.get('gate') and not Path(command['gate']).exists():
                job['status'] = 'WAITING_FOR_PREFLIGHT_GATE'
                continue
            blockers = []
            if not host_fits:
                blockers.append('shared host RAM admission: ' + json.dumps(host_budget))
            for i in command.get('gpus', []):
                used = budgets[i]['other_used_mib'] + budgets[i]['other_reserved_mib']
                if used + command.get('peak_mib', plan['training_peak_mib']) > .80 * gpus[i]['total']:
                    blockers.append(f'GPU{i}: others+reserved={used}, peak={command.get("peak_mib")}')
            if available_ram_mib() < command.get('min_ram_mib', 131072):
                blockers.append('host memory below phase headroom')
            if blockers:
                job.update(status='WAITING_CAPACITY', blockers=blockers)
                continue
            env = os.environ.copy()
            env.update(plan['environment'])
            env.update(command.get('environment', {}))
            logpath = a.campaign / 'logs' / (name + '.log')
            logpath.parent.mkdir(parents=True, exist_ok=True)
            with logpath.open('a') as log:
                child = subprocess.Popen(command['argv'], cwd=plan['code_root'], env=env,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            children[name] = child
            job.update(pid=child.pid, start_ticks=identity(child.pid), status='STARTING',
                       started=time.time(), returncode=None, attempts=job['attempts'] + 1,
                       argv=command['argv'], log=str(logpath))
            write(state_path, state)
        if all_done:
            state['completed_stages'].append(stage['name'])
        state['status'] = 'RUNNING' if any(j.get('status') in ('RUNNING', 'STARTING')
                                         for j in state['jobs'].values()) else 'WAITING'
        write(state_path, state)
        time.sleep(15)


if __name__ == '__main__':
    main()
