"""Prepare, discover, validate and optionally keep this campaign's local workers alive.

No job starts without --launch; run on the declared qi/zxr host. No remote
commands, canonical queue edits, training changes or checkpoint copies occur.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import report_joint_teacher_eval_20261102 as report
from joint_teacher_eval_20261102 import (ALLOWED, OUT, PYTHON, ROOT, TRAIN, discover,
                                       initialize, prepare_baselines, read, sha, write)

RUNNER = ROOT / 'scripts/run_joint_teacher_eval_20261102.py'
SHARED = ROOT / 'outputs/02_eval_runs/unified_paper'


def process(pid):
    try:
        p = Path(f'/proc/{pid}')
        argv = [v.decode() for v in (p / 'cmdline').read_bytes().split(b'\0') if v]
        stat = (p / 'stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=int(pid), argv=argv, state=stat[0], start_ticks=stat[19])
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def own_workers(out):
    found = {}
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        p = process(path.parent.name)
        if not p: continue
        a = p['argv']
        if str(RUNNER) in a and '--worker' in a and '--campaign' in a and a[a.index('--campaign') + 1] == str(out) and '--slot' in a:
            found[a[a.index('--slot') + 1]] = p
    return found


def reap_own_dead_claims(out, host, tasks):
    """Only same-host, confirmed exited owners; never signal or remove a live claim."""
    reaped = []
    for job in tasks:
        guard = SHARED / 'locks' / f"execution_{job['key']}.claimdir"
        try:
            raw = os.readlink(guard)
            owner = json.loads(raw)
            p = process(owner['pid'])
            if owner.get('host') == host and owner.get('task') == job['key'] and (
                    p is None or p['start_ticks'] != owner.get('start_ticks')):
                if os.readlink(guard) == raw:
                    guard.unlink()
                    reaped.append(str(guard))
        except (FileNotFoundError, OSError, ValueError, KeyError): pass
        claim = out / 'locks' / f"{job['claim_key']}.claimdir"
        try:
            owner = read(claim / 'owner.json')
            if owner.get('host') != host or owner.get('task') != job['key']: continue
            parent = process(owner['pid'])
            child = process(owner.get('child_pid', -1))
            # Parent claims predate start-tick support. Conservatively keep any
            # live PID, even if reused, rather than guessing it is safe to remove.
            if parent is None and child is None:
                shutil.rmtree(claim)
                reaped.append(str(claim))
        except (FileNotFoundError, ValueError, KeyError): pass
    return reaped


def task_complete(job, evidence, single_seed=False):
    path = Path(job['result'])
    try:
        value = read(path)
        if value.get('model') != job['model']: return False
        if job['task'] == 'segmentation_cache_recovery':
            recipe = path.parent / 'unified_recipe.json'
            return (value.get('dataset') == job['dataset']
                    and value.get('recipe_sha256') == sha(recipe)
                    and value.get('split') == read(recipe)['split'])
        if job['task'] == 'retrieval_clustering':
            return (value['retrieval_result'] in evidence
                    and len(value['clustering_results']) == (1 if single_seed else 5)
                    and all(p in evidence for p in value['clustering_results']))
        return str(path) in evidence
    except (OSError, ValueError, KeyError, TypeError):
        return False


def fmid_status(out, tasks):
    """Validate seed0 outputs and report execution coverage without a partial ranking."""
    evidence, valid = set(), {}
    for task in tasks:
        path = Path(task['result'])
        try:
            value = read(path)
            if value.get('model') != task['model'] or value.get('dataset') != task['dataset']:
                continue
            if task['task'] == 'segmentation_cache_recovery':
                valid[task['key']] = True
                evidence.add(str(path))
                continue
            if task['task'] == 'segmentation':
                if (value.get('budget') != task['budget'] or value.get('seed') != 0
                        or value.get('sample_manifest_status') != 'verified'
                        or value.get('_meta', {}).get('test_evaluations') != 1
                        or value.get('_meta', {}).get('selection_metric') != 'val_mIoU'):
                    continue
            if task['task'] == 'retrieval_clustering':
                if value.get('completed_clustering_seeds') != 1 or len(value.get('clustering_results', [])) != 1:
                    continue
                nested = [value.get('retrieval_result'), *value.get('clustering_results', [])]
                if any(not p or not Path(p).is_file() for p in nested):
                    continue
                for result in nested:
                    row = read(result)
                    if row.get('model') != task['model'] or row.get('dataset') != task['dataset']:
                        break
                    if row.get('task') == 'clustering' and row.get('seed') != 0:
                        break
                    prediction = row.get('prediction_path')
                    if not prediction or not Path(prediction).is_file():
                        break
                    evidence.add(str(Path(result)))
                else:
                    valid[task['key']] = True
                    evidence.add(str(path))
                continue
            prediction = value.get('prediction_path')
            manifest = value.get('sample_manifest', value.get('manifest', value.get('canonical_manifest')))
            if prediction and Path(prediction).is_file() and manifest and Path(manifest).is_file():
                valid[task['key']] = True
                evidence.add(str(path))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    models = sorted({task['model'] for task in tasks})
    summary = []
    for model in models:
        own = [task for task in tasks if task['model'] == model and task['task'] != 'segmentation_cache_recovery']
        summary.append(dict(model=model, score_jobs=len(own), validated_score_jobs=sum(valid.get(t['key'], False) for t in own),
                            cache_jobs=sum(t['model'] == model and t['task'] == 'segmentation_cache_recovery' for t in tasks),
                            validated_cache_jobs=sum(valid.get(t['key'], False) for t in tasks if t['model'] == model and t['task'] == 'segmentation_cache_recovery')))
    report = dict(time=time.time(), protocol='bio-eval-union-v4 V4-ID', seed=0,
                  scope='54 formal score jobs per model: 25 classification, 4 regression, 7 retrieval/clustering, 9 dense folds at E20/E50; detection/CTC/OOD excluded.',
                  models=summary, validated_results=sum(valid.values()), total_jobs=len(tasks),
                  note='Coverage only. No ranking or aggregate score is produced until all required tasks validate.')
    write = json.dumps(report, indent=2, ensure_ascii=False) + '\n'
    (out / 'fmid_status.json').write_text(write)
    return dict(evidence=evidence, report=report)


def launch_workers(out, host, gpus, slots, tasks):
    if (out / 'USER_EVALUATION_PAUSED.json').exists(): return []
    from unified_paper_gpu_policy import excluded, worker_disabled
    campaign_hosts = read(out / 'campaign.json').get('evaluation_hosts', {})
    if isinstance(campaign_hosts, list):
        campaign_hosts = {name: [0, 1, 2, 3] for name in campaign_hosts}
    if host not in campaign_hosts or any(int(gpu) not in campaign_hosts[host] for gpu in gpus):
        raise ValueError(f'Host/GPU set is not authorized by {out}/campaign.json')
    found = own_workers(out)
    started = []
    for gpu in gpus:
        for i in range(slots):
            slot = f'{out.name}_g{gpu}_{i}'
            ident = f'{host}_gpu{gpu}_slot{slot}'
            reserved_override = (out.name == 'joint_teacher_corrca_fmid_seed0_20261104_r6'
                                 and host in campaign_hosts
                                 and int(gpu) in campaign_hosts[host])
            if slot in found or (excluded(host, gpu, slot=slot) and not reserved_override) or worker_disabled(ident): continue
            command = [PYTHON, '-u', str(RUNNER), '--campaign', str(out), '--worker',
                       '--host-label', host, '--gpu', str(gpu), '--slot', slot,
                       '--queue-file', str(out / 'queue.json'), '--python', PYTHON]
            log = out / 'logs' / f'worker_{host}_{slot}.log'
            with log.open('a') as stream:
                proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            started.append(dict(slot=slot, pid=proc.pid))
            proc.poll()
    return started


def cleanup(out, tasks, done, active):
    removed = []
    for task in tasks:
        if not done[task['key']] or task['key'] in active: continue
        base = Path(task['result']).parent
        paths = []
        if task['runner'] == 'run_unified_paper_global': paths = list(base.glob('*_features.npz'))
        if task['task'] == 'retrieval_clustering':
            dependents = [t for t in tasks if t['model'] == task['model'] and t['dataset'] == 'lc25000' and t['task'] == 'classification']
            if task['dataset'] != 'lc25000' or all(done[t['key']] and t['key'] not in active for t in dependents):
                paths = list(base.glob('*features*.npz')) + list(base.glob('*features*.npy'))
        if task['task'] == 'segmentation_cache_recovery':
            children = [t for t in tasks if task['result'] in t.get('requires', [])]
            if children and all(done[t['key']] and t['key'] not in active for t in children): paths = [base / 'cache']
        for path in paths:
            if path.exists() and not path.is_symlink() and path.resolve().is_relative_to(out):
                if path.is_dir(): shutil.rmtree(path)
                else: path.unlink()
                removed.append(str(path))
    if removed:
        with (out / 'cleanup.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(time=time.time(), removed=removed)) + '\n')
    return removed


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--campaign', type=Path, default=OUT)
    p.add_argument('--training-dir', type=Path, default=TRAIN)
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--launch', action='store_true')
    p.add_argument('--host')
    p.add_argument('--gpus', default='')
    p.add_argument('--slots-per-gpu', type=int, default=5)
    a = p.parse_args()
    out = a.campaign.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.launch and (not a.host or not a.gpus): p.error('--launch requires authorized --host and explicit --gpus')
    if a.launch and not a.host:
        p.error('--launch requires an explicit authorized host')
    if not 1 <= a.slots_per_gpu <= 8: p.error('slots per GPU must be 1..8; shared admission remains mandatory')
    with (out / 'watch.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: return
        if a.prepare:
            initialize(out, a.training_dir)
            prepare_baselines(out)
        if not (out / 'config.json').exists(): p.error('Run --prepare first')
        campaign_meta = read(out / 'campaign.json')
        if campaign_meta.get('protocol') == 'bio-eval-union-v4' and campaign_meta.get('checkpoint_models'):
            discovery = dict(time=time.time(), added=[], pending=[],
                             status='fixed_checkpoint_set; training schedule complete')
            coverage = fmid_status(out, read(out / 'queue.json')['tasks'])
            scores = dict(evidence=[dict(path=p) for p in coverage['evidence']])
        else:
            discovery = discover(out)
            report.OUT = report.DEST = out
            scores = report.build()
        tasks = read(out / 'queue.json')['tasks']
        evidence = {v['path'] for v in scores['evidence']}
        done = {t['key']: task_complete(t, evidence, single_seed=bool(campaign_meta.get('checkpoint_models'))) for t in tasks}
        active = set()
        states = []
        for path in (out / 'states').glob('worker_*.json'):
            state = read(path)
            states.append(state)
            if state.get('status') == 'running' and time.time() - state.get('heartbeat', 0) < 120:
                active.add(state['task'])
        # Claims protect caches even if a worker heartbeat temporarily stalls.
        for task in tasks:
            if (out / 'locks' / f"{task['claim_key']}.claimdir").exists(): active.add(task['key'])
        reaped = reap_own_dead_claims(out, a.host, tasks) if a.host else []
        invalid_results = []
        for task in tasks:
            path = Path(task['result'])
            if path.exists() and not done[task['key']] and task['key'] not in active:
                # Atomic completed outputs rejected by the scientific validator
                # must not make the generic queue falsely treat a task as done.
                retained = path.with_name(path.name + f'.rejected_{time.time_ns()}')
                path.rename(retained)
                invalid_results.append(dict(task=task['key'], retained=str(retained)))
        started = launch_workers(out, a.host, [int(g) for g in a.gpus.split(',')], a.slots_per_gpu, tasks) if a.launch and not all(done.values()) else []
        removed = cleanup(out, tasks, done, active)
        failures = []
        for task in tasks:
            path = out / 'states' / f"{task['key']}_attempts.json"
            if not done[task['key']] and path.exists():
                attempt = read(path)
                if attempt.get('attempts', 0) >= 2: failures.append(dict(task=task['key'], attempt=attempt, log=task['log']))
        status = dict(time=time.time(), discovery=discovery, jobs=len(tasks),
                      validated_complete=sum(done.values()), pending=sum(not v for v in done.values()),
                      started=started, workers=states, failures=failures, reaped=reaped,
                      invalid_results=invalid_results,
                      caches_removed=removed, launching=a.launch,
                      watchdog_installed=(out / 'watchdog_install.json').exists(),
                      note='Worker slots/loading are not completed tests; GPU/RAM shared admission may keep slots waiting.')
        if a.launch:
            campaign = read(out / 'campaign.json')
            campaign.update(launch_authorized=True, execution_plan=dict(host=a.host, gpus=a.gpus,
                            slots_per_gpu=a.slots_per_gpu,
                            training_priority='CorrCA training complete; qi evaluation authorized 2026-11-05'
                            if '3090-qi' in campaign.get('evaluation_hosts', {}) else 'qi8 reserved; no qi evaluation'))
            write(out / 'campaign.json', campaign)
        if a.host:
            status['gpu_snapshot'] = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'], text=True, timeout=20)
            status['gpu_applications'] = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'], text=True, timeout=20)
            actual = []
            for line in status['gpu_applications'].splitlines():
                values = [v.strip() for v in line.split(',')]
                if len(values) != 3 or not values[1].isdigit(): continue
                identity = process(int(values[1])); argv = identity['argv'] if identity else []
                if '--campaign' not in argv or argv[argv.index('--campaign') + 1] != str(out) or '--job-key' not in argv: continue
                reservation_file = SHARED / 'gpu_reservations' / f'{values[0]}.json'
                reservations = read(reservation_file).get('reservations', {}) if reservation_file.exists() else {}
                reserved = reservations.get(values[1], {})
                active_reservation = reserved.get('start_ticks') == identity['start_ticks']
                actual.append(dict(pid=identity['pid'], start_ticks=identity['start_ticks'], gpu_uuid=values[0],
                                   used_mib=values[2], active_gpu_reservation=active_reservation,
                                   task=argv[argv.index('--job-key') + 1]))
            status['actual_gpu_jobs'] = [job for job in actual if job['active_gpu_reservation']]
            status['actual_gpu_job_count'] = len(status['actual_gpu_jobs'])
            status['cpu_postprocessing_with_cuda_context'] = [job for job in actual if not job['active_gpu_reservation']]
            status['cuda_resident_job_count'] = len(actual)
            status['host_memory'] = {line.split(':')[0]: int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:', 'MemAvailable:', 'SwapFree:'))}
            status['floor_constraint'] = ('Start with two new slots per GPU as explicitly authorized; canonical GPU0-3 '
                'admission caps combined allocation+loading peaks at55% to protect co-resident work; '
                'RAM admission retains20% and all admitted32GiB host peaks. Existing tasks/claims count; '
                'neither five tests nor60% utilization is forced over these safety bounds.')
            if a.host == '3090-qi':
                status['floor_constraint'] = ('Five worker slots per GPU; actual tests admitted only within80% GPU '
                    'allocation plus loading peaks and shared host RAM budget retaining20%. Existing workloads '
                    'and CPU postprocessing retain their reservations. Waiting slots are not active tests.')
            status['host'] = a.host
            write(out / f'status_{a.host}.json', status)
        write(out / 'status.json', status)
        print(json.dumps({k: status[k] for k in ('jobs', 'validated_complete', 'pending', 'started', 'failures')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
