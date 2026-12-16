"""Independent CorrCA queue/runner; canonical GPU and RAM reservations remain shared."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from joint_teacher_eval_20261102 import ALLOWED, OUT, ROOT, read, sha, signature, verify_sources

RUNNERS = {'run_unified_paper_' + suffix for suffix in (
    'global', 'native_detection', 'detection', 'retrieval', 'hpa_retrieval',
    'rxrx1', 'rxrx3', 'lc25000_grouped', 'biodino_segmentation_cache', 'segmentation')}
RUNNERS |= {'run_sbh_formal_retrieval_seed0', 'run_sbh_formal_hpa_retrieval_seed0',
            'run_sbh_formal_rxrx1_seed0', 'run_sbh_formal_rxrx3_seed0'}
FMID_SEED0_CAMPAIGN = 'scale_seed_fmid_single_20261104'
RUNNERS |= {'run_unified_paper_ctc','run_unified_paper_bbbc038_official'}

def output_root(out):
    return Path(read(out / 'campaign.json').get('output_root', str(out)))


def gpu_ready(gpu, job, cache=None):
    try:
        return gpu_ready_snapshot(gpu, job, cache)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
        return False, dict(limiter='gpu_query_temporarily_unavailable', gpu=int(gpu), error=str(error))


def gpu_ready_snapshot(gpu, job, cache=None):
    """Match the existing shared55% budget before holding a host reservation."""
    import unified_paper_gpu_admission as admission
    now = time.monotonic()
    if cache is None or now - cache.get('time', 0) >= 5:
        fields = subprocess.check_output(['nvidia-smi', f'--id={gpu}',
            '--query-gpu=uuid,memory.used,memory.total', '--format=csv,noheader,nounits'],
            text=True, timeout=15).strip().split(',')
        uuid, used, total = fields[0].strip(), float(fields[1]), float(fields[2])
        apps = subprocess.check_output(['nvidia-smi', f'--id={gpu}',
            '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
            text=True, timeout=15)
        memory = {}
        for line in apps.splitlines():
            values = [v.strip() for v in line.split(',')]
            if len(values) == 2 and all(v.isdigit() for v in values): memory[int(values[0])] = float(values[1])
        path = admission.OUT / 'gpu_reservations' / f'{uuid}.json'
        reservations = read(path).get('reservations', {}) if path.exists() else {}
        reservations = {k: v for k, v in reservations.items() if admission.alive(int(k), v.get('start_ticks'))}
        snapshot = dict(time=now, used=used, total=total, memory=memory, reservations=reservations)
        if cache is not None: cache.clear(); cache.update(snapshot)
    else: snapshot = cache
    expected = max(2048., float(job.get('min_free_mib', 8192)) - .20 * snapshot['total'],
                   float(job.get('expected_peak_mib', 0)))
    host = os.environ.get('JOINT_TEACHER_EVAL_HOST', '5090-zxr')
    limit = .35 if host == 'deepcad' else .80
    fits, pending = admission.admission_budget(snapshot['used'], expected, snapshot['reservations'],
                 snapshot['memory'], os.getpid(), snapshot['total'], limit)
    if host == 'deepcad' and snapshot['used'] + pending > .40 * snapshot['total']:
        fits = False
    return fits, dict(limiter='gpu_loading_peak', gpu=int(gpu), used_mib=snapshot['used'],
                     pending_mib=pending, requested_mib=expected, limit_mib=limit * snapshot['total'],
                     host=host, deepcad_total_cap_mib=.40 * snapshot['total'] if host == 'deepcad' else None)


def campaign_hosts(out):
    value = read(out / 'campaign.json').get('evaluation_hosts', {})
    if isinstance(value, list):
        return {host: [0, 1, 2, 3] for host in value}
    return value


def scoped_policy(out):
    import unified_paper_gpu_policy as policy
    previous = policy.excluded
    hosts = campaign_hosts(out)
    campaign_exception = read(out / 'campaign.json').get('campaign_scoped_gpu_exception') is True
    def excluded(host, gpu, **kwargs):
        if (out / 'USER_EVALUATION_PAUSED.json').exists() or host not in hosts:
            return True
        if int(gpu) not in hosts[host]:
            return True
        if out.name == FMID_SEED0_CAMPAIGN or campaign_exception:
            return False
        return host not in ALLOWED or previous(host, gpu, **kwargs)
    policy.excluded = excluded


def owns_scoped_claim(job, out):
    """Same parent/child/host proof as canonical admission, with our own queue lock."""
    parent = Path(f'/proc/{os.getppid()}/cmdline').read_bytes().split(b'\0')
    if b'--host-label' not in parent:
        return False
    host = parent[parent.index(b'--host-label') + 1].decode()
    path = output_root(out) / 'locks' / f"{job['claim_key']}.claimdir/owner.json"
    for _ in range(20):
        try: owner = read(path)
        except FileNotFoundError: owner = {}
        if (owner.get('child_pid') == os.getpid() and owner.get('pid') == os.getppid()
                and owner.get('task') == job['key'] and owner.get('host') == host):
            return True
        if owner.get('child_pid'): return False
        time.sleep(.1)
    return False


def main():
    original_argv = list(sys.argv)
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign', type=Path, default=OUT)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--job-key')
    args, remaining = parser.parse_known_args()
    out = args.campaign.resolve()
    os.environ.update(read(out / 'campaign.json').get('environment', {}))
    scoped_policy(out)
    hosts = campaign_hosts(out)
    # Scientific modules auto-exec their configured interpreter at import. Keep this
    # wrapper alive so its scoped output paths and shared admission cannot be lost.
    os.environ['UNIFIED_PAPER_PYTHON'] = sys.executable
    if args.worker:
        if '--host-label' not in remaining or remaining[remaining.index('--host-label') + 1] not in hosts:
            parser.error('Host is not authorized by this campaign')
        host = remaining[remaining.index('--host-label') + 1]
        if '--queue-file' not in remaining or Path(remaining[remaining.index('--queue-file') + 1]).resolve() != out / 'queue.json':
            parser.error('Worker must use this campaign queue')
        import scale_seed_single_queue_20261104 as queue
        import unified_paper_host_admission as host_admission
        gpu = int(remaining[remaining.index('--gpu') + 1])
        if gpu not in hosts[host]: parser.error('GPU is not authorized by this campaign')
        os.environ['JOINT_TEACHER_EVAL_HOST'] = host
        original_ready, cached_gpu = host_admission.launch_ready, {}
        def joint_ready(job, pid=0):
            fits, details = original_ready(job, pid)
            if not fits: return fits, details
            fits, gpu_details = gpu_ready(gpu, job, cached_gpu)
            return fits, details if fits else dict(**details, gpu_admission=gpu_details)
        host_admission.launch_ready = joint_ready
        queue.OUT = output_root(out)
        sources = [Path(__file__).resolve(), Path(queue.__file__).resolve()]
        loaded_hashes = {str(source): sha(source) for source in sources}
        last_check = [0.]
        def reload_idle(lock):
            if time.monotonic() - last_check[0] < 5: return
            last_check[0] = time.monotonic()
            if all(sha(source) == loaded_hashes[str(source)] for source in sources): return
            for source in sources: compile(source.read_text(), str(source), 'exec')
            fd = lock.fileno(); os.set_inheritable(fd, True)
            env = os.environ.copy(); env[queue.LOCK_FD_ENV] = str(fd)
            os.execve(sys.executable, [sys.executable, '-u', str(ROOT / 'scripts/run_scale_seed_single_20261104.py'), *original_argv[1:]], env)
        queue.reload_if_changed = reload_idle
        sys.argv = [sys.argv[0], *remaining]
        queue.main()
        return
    if not args.job_key or remaining:
        parser.error('Specify --job-key or --worker with queue arguments')
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(75))
    job = next(t for t in read(out / 'queue.json')['tasks'] if t['key'] == args.job_key)
    if job['runner'] not in RUNNERS or not Path(job['result']).resolve().is_relative_to(output_root(out).resolve()):
        raise ValueError('Runner or output lies outside the declared campaign')
    verify_sources(out)
    spec = next(m for m in read(out / 'config.json')['models'] if m['model'] == job['model'])
    if sha(spec['train_config']) != spec['train_config_sha256']:
        raise ValueError('Registered training config changed')
    if signature(spec['checkpoint']) != spec['checkpoint_stat']:
        if sha(spec['checkpoint']) != spec['checkpoint_sha256']:
            raise ValueError('Registered checkpoint changed')
    import unified_paper_gpu_admission as admission
    admission.matching_job = lambda: job
    admission.owns_current_fit_claim = lambda current: owns_scoped_claim(current, out)
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if device.isdigit():
        fits, details = gpu_ready(int(device), job)
        if not fits:
            print('DEFER GPU BEFORE HOST RESERVATION', details, flush=True)
            raise SystemExit(75)
    def admission_timeout(*_):
        print('DEFER ADMISSION AFTER45SECONDS; no model loaded; free host/GPU claims', flush=True)
        raise SystemExit(75)
    previous_alarm = signal.signal(signal.SIGALRM, admission_timeout)
    signal.setitimer(signal.ITIMER_REAL, 45)
    try: admission.reserve_for_current_command()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_alarm)
    admission.reserve_for_current_command = lambda: None
    if job.get('allocator_limit_mib'):
        import torch
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(job['allocator_limit_mib'] * 1024 ** 2 / total, 0)
        print('RESOURCE CAP: CUDA allocator MiB', job['allocator_limit_mib'], flush=True)
    module = importlib.import_module(job['runner'])
    module.OUT = output_root(out)
    if job['runner'] == 'run_unified_paper_ctc':
        module.ROOT = output_root(out).parents[2]
    if job.get('dataset') == 'monuseg':
        index = int(job['runner_args'][job['runner_args'].index('--cell-index') + 1])
        cell = read(output_root(out) / 'biodino_segmentation_inventory.json')['cells'][index]
        recipe = read(cell['invocation'])
        template = read(recipe['template_invocation'])
        hashes = template.get('template_source_hashes', template.get('dataset', {}).get('source_hashes', {}))
        manifest = next(k for k in hashes if k.endswith('monuseg2018_train30_extra7val_test14_manifest.json'))
        os.environ.update(DINOV3_MONUSEG_MANIFEST_FILE=Path(manifest).name,
                          DINOV3_MONUSEG_MANIFEST_SHA256=hashes[manifest],
                          DINOV3_MONUSEG_COUNTS=json.dumps(recipe['expected_counts']))
    sys.argv = [str(ROOT / 'scripts' / f"{job['runner']}.py"), *job['runner_args']]
    module.main()
    if job.get('allocator_limit_mib'):
        with (out / 'resource_measurements.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(time=time.time(), job=job['key'],
                peak_allocated_mib=torch.cuda.max_memory_allocated(0)/1024**2,
                peak_reserved_mib=torch.cuda.max_memory_reserved(0)/1024**2,
                allocator_limit_mib=job['allocator_limit_mib']))+'\n')
    # This campaign's deterministic probes have no consumers of retained features.
    # Keep predictions/manifests; remove only owned, completed global feature caches.
    if job['runner'] == 'run_unified_paper_global' and 'scale_seed_fmid_single_20261104' in str(output_root(out)):
        result_path = Path(job['result'])
        result = read(result_path)
        if result.get('model') != job['model'] or result.get('dataset') != job['dataset']:
            raise ValueError('Cannot clean features without matching completed result')
        if not Path(result['prediction_path']).is_file() or not Path(result['sample_manifest']).is_file():
            raise ValueError('Cannot clean features before retained prediction/manifest exists')
        removed = []
        for feature in result_path.parent.glob('*_features.npz'):
            feature.unlink(); removed.append(str(feature))
        with (out / 'cleanup.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(time=time.time(),job=job['key'],removed=removed))+'\n')


if __name__ == '__main__':
    main()
