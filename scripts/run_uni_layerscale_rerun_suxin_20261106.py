#!/usr/bin/env python3
"""UNI LayerScale-fix rerun on suxin-8H100-1 inside a bwrap view where /mnt/huawei_deepcad is the
local mirror. Runs the unchanged canonical entrypoints; canonical queue claims are bypassed
(isolated workspace) and replaced by this scheduler's GPU/RAM admission.

  job KEY        execute one job from uni_jobs.json
  schedule       keep GPUs filled: <=80% GPU memory incl. expected peaks, <=5 jobs/GPU,
                 >=20% host RAM free; retries<=2; deletes caches once their consumers finished
"""
import argparse, json, os, runpy, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path('/mnt/huawei_deepcad/dinov3')
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
# Reusable for other campaigns on a bwrap mirror: RERUN_CAMPAIGN_NAME / RERUN_JOBS_FILE (defaults = the UNI rerun).
CAMPAIGN = ROOT / 'outputs/02_eval_runs' / os.environ.get('RERUN_CAMPAIGN_NAME', 'uni_layerscale_rerun_20261106')
JOBS = CAMPAIGN / os.environ.get('RERUN_JOBS_FILE', 'uni_jobs.json')
STATE = CAMPAIGN / 'state'
LOGS = CAMPAIGN / 'logs'
GPU_LIMIT, SLOTS, RAM_RESERVE, MAX_ATTEMPTS = 0.80, 5, 0.20, 3
DEFAULT_CAPS = {'ctc': 6}  # concurrent jobs per family; edit CAMPAIGN/caps.json to change live


def family_caps():
    try:
        return {**DEFAULT_CAPS, **read(CAMPAIGN / 'caps.json')}
    except (OSError, ValueError):
        return dict(DEFAULT_CAPS)


def read(p):
    return json.loads(Path(p).read_text())


def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + '.tmp'); t.write_text(json.dumps(v, indent=2) + '\n'); t.replace(p)


def run_job(key):
    job = next(j for j in read(JOBS)['jobs'] if j['key'] == key)
    root = Path(job.get('root', str(ROOT)))  # CTC runs from its own root so resident-input verification is not skipped
    os.environ['UNIFIED_PAPER_PYTHON'] = sys.executable
    os.environ['DINOV3_CODE_ROOT'] = str(root)
    sys.path[:0] = [str(root), str(root / 'scripts'), '/mnt/huawei_deepcad/benchmark_model']
    import unified_paper_gpu_admission as gpu_admission
    import unified_paper_host_admission as host_admission
    # Isolated workspace: no canonical queue claim exists; this scheduler did the admission.
    gpu_admission.matching_job = lambda: None
    gpu_admission.reserve_for_current_command = lambda *a, **k: None
    host_admission.reserve_for_current_command = lambda *a, **k: None
    if job.get('dataset') == 'monuseg':
        # Same admission as run_unified_paper_scale_seed_single_20261104.py: the locked
        # train30/extra7val/test14 identity manifest named by the template source hashes.
        index = int(job['args'][job['args'].index('--cell-index') + 1])
        if '--inventory-file' in job['args']:
            inventory_file = Path(job['args'][job['args'].index('--inventory-file') + 1])
        else:  # BioDINO cache/head jobs omit the flag and use the BioDINO inventory
            inventory_file = OUT / ('fm_segmentation_inventory.json' if 'fm_segmentation_cache' in job['entrypoint'] else 'biodino_segmentation_inventory.json')
        cell = read(inventory_file)['cells'][index]
        recipe = read(cell['invocation'])
        template = read(recipe['template_invocation'])
        dataset_block = template.get('dataset') if isinstance(template.get('dataset'), dict) else {}
        hashes = (recipe.get('template_source_hashes') or template.get('template_source_hashes')
                  or dataset_block.get('source_hashes') or {})
        manifest = next(k for k in hashes if k.endswith('monuseg2018_train30_extra7val_test14_manifest.json'))
        os.environ.update(DINOV3_MONUSEG_MANIFEST_FILE=Path(manifest).name,
                          DINOV3_MONUSEG_MANIFEST_SHA256=hashes[manifest],
                          DINOV3_MONUSEG_COUNTS=json.dumps(recipe['expected_counts']))
        print('MONUSEG MANIFEST', Path(manifest).name, hashes[manifest], recipe['expected_counts'], flush=True)
    script = root / 'scripts' / job['entrypoint']
    sys.argv = [str(script), *job['args']]
    print('RUN', key, sys.argv, flush=True)
    runpy.run_path(str(script), run_name='__main__')
    if not Path(job['result']).is_file():
        raise SystemExit(f'result missing after run: {job["result"]}')
    print('JOB COMPLETE', key, flush=True)


def gpu_status():
    """Per-GPU (used, total) MiB. A card that nvidia-smi cannot read (fell off the bus, driver error) is simply left out,
    so the scheduler keeps running on the remaining cards instead of crashing (2026-12-15: KeyError 5 killed lyx for 60 h)."""
    try:
        rows = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total', '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, timeout=30).stdout
    except Exception as error:
        print('nvidia-smi failed:', error, flush=True)
        return {}
    out = {}
    for line in rows.strip().splitlines():
        parts = [x.strip() for x in line.split(',')]
        try:
            out[int(parts[0])] = (float(parts[1]), float(parts[2]))
        except (ValueError, IndexError):
            continue  # e.g. "Unable to determine the device handle for GPU1 ..."
    return out


_CPU_PREV = [None]
_CPU_HISTORY = []


def cpu_utilization():
    """Real host CPU busy fraction (all users, all priorities) averaged over the last ~4 samples; iowait counts as idle."""
    fields = [int(x) for x in open('/proc/stat').readline().split()[1:]]
    idle, total = fields[3] + (fields[4] if len(fields) > 4 else 0), sum(fields[:8])
    prev, _CPU_PREV[0] = _CPU_PREV[0], (idle, total)
    if prev is not None and total > prev[1]:
        _CPU_HISTORY.append(1.0 - (idle - prev[0]) / (total - prev[1]))
        del _CPU_HISTORY[:-4]
    return sum(_CPU_HISTORY) / len(_CPU_HISTORY) if _CPU_HISTORY else 0.0


def ram_available_fraction():
    info = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
    return info['MemAvailable'] / info['MemTotal']


def cleanup(jobs, done):
    """Delete regenerable caches whose consumers are all complete (AGENTS storage rule)."""
    removed = []
    for j in jobs:
        if j['key'] not in done:
            continue
        result = Path(j['result']); folder = result.parent
        if j['family'] == 'global':
            targets = list(folder.glob('*_features*.npz'))
        elif j['family'] == 'retrieval' and j['dataset'] == 'lc25000':
            grouped = [x for x in jobs if x['entrypoint'] == 'run_unified_paper_lc25000_grouped.py']
            targets = [folder / 'features.npz', folder / 'features.pending.npz'] if all(x['key'] in done for x in grouped) else []
        elif j['family'].endswith('retrieval') or j['family'] == 'retrieval':
            targets = [folder / 'features.npz', folder / 'features.pending.npz']
        elif j['family'] == 'segmentation_cache':
            heads = [x for x in jobs if x['family'] == 'segmentation' and j['result'] in x['requires']]
            targets = [folder / 'cache'] if heads and all(x['key'] in done for x in heads) else []
        else:
            targets = []
        for t in targets:
            if t.is_dir():
                size = sum(f.stat().st_size for f in t.rglob('*') if f.is_file()); shutil.rmtree(t)
            elif t.is_file():
                size = t.stat().st_size; t.unlink()
            else:
                continue
            removed.append(dict(path=str(t), bytes=size, job=j['key'], time=time.time()))
    if removed:
        with (CAMPAIGN / 'cleanup.jsonl').open('a') as f:
            for r in removed:
                f.write(json.dumps(r) + '\n')


class Adopted:
    """A job process started by a previous scheduler instance (restart/watchdog recovery)."""
    def __init__(self, pid):
        self.pid = pid

    def poll(self):
        try:
            state = Path(f'/proc/{self.pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
        except OSError:
            return 0  # exited; success is judged by the result file
        return 0 if state == 'Z' else None


def live_job_processes():
    """Map job key -> (pid, gpu) for job runners still alive on this host."""
    found = {}
    for d in Path('/proc').glob('[0-9]*'):
        try:
            argv = [a.decode(errors='replace') for a in (d / 'cmdline').read_bytes().split(b'\0') if a]
            if len(argv) < 3 or not argv[-3].endswith(Path(__file__).name) or argv[-2] != 'job':
                continue
            if (d / 'stat').read_text().rsplit(')', 1)[1].split()[0] == 'Z':
                continue
        except (OSError, ValueError):
            continue
        key = argv[-1]
        # /proc/<pid>/environ is unreadable across bwrap user namespaces; use the GPU this
        # scheduler recorded at launch. Forked worker children share the key; keep the oldest pid.
        try:
            gpu = int(read(STATE / f'{key}.json').get('gpu', -1))
        except (OSError, ValueError):
            gpu = -1
        pid = int(d.name)
        if key not in found or pid < found[key][0]:
            found[key] = (pid, gpu)
    return found


def schedule(gpus):
    import fcntl
    CAMPAIGN.mkdir(parents=True, exist_ok=True)
    lock = open(CAMPAIGN / 'scheduler.lock', 'a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('another scheduler instance holds the lock; exiting', flush=True)
        return
    jobs = read(JOBS)['jobs']
    order = {'ctc': 0, 'segmentation_cache': 0, 'global': 1, 'retrieval': 2, 'hpa_retrieval': 2, 'rxrx1_retrieval': 2,
             'rxrx3_retrieval': 2, 'lc25000_grouped': 3, 'detection': 4, 'native_detection': 4,
             'bbbc038_official': 4, 'segmentation': 5}
    def sort_key(j):  # jobs may carry an explicit 'sort' list (e.g. [-step, tier, family_order]) to finish newest points first
        return tuple(j['sort']) + (j['key'],) if j.get('sort') else (order.get(j['family'], 9), j.get('prio', 5), j['key'])
    jobs.sort(key=sort_key)
    jobs_mtime = JOBS.stat().st_mtime
    running = {}  # key -> (Popen, gpu, expected, start)
    attempts = {j['key']: read(STATE / f"{j['key']}.json").get('attempts', 0) if (STATE / f"{j['key']}.json").exists() else 0 for j in jobs}
    LOGS.mkdir(parents=True, exist_ok=True)
    known = {j['key']: j for j in jobs}
    for key, (pid, gpu) in live_job_processes().items():
        if key in known:  # keep tracking jobs that survived a scheduler restart; never relaunch them
            running[key] = (Adopted(pid), gpu, known[key]['expected_peak_mib'], time.time() - 601)
            print('ADOPTED running job', key, 'pid', pid, 'gpu', gpu, flush=True)
    print('SCHEDULER START', time.ctime(), 'adopted', len(running), flush=True)
    while True:
        if (CAMPAIGN / 'PAUSE').exists():
            time.sleep(30); continue
        if JOBS.stat().st_mtime != jobs_mtime:  # new checkpoints register new jobs while the scheduler runs
            try:
                fresh = read(JOBS)['jobs']
                jobs_mtime = JOBS.stat().st_mtime
                jobs[:] = sorted(fresh, key=sort_key)
                known.clear(); known.update({j['key']: j for j in jobs})
                for j in jobs:
                    attempts.setdefault(j['key'], read(STATE / f"{j['key']}.json").get('attempts', 0)
                                        if (STATE / f"{j['key']}.json").exists() else 0)
                print('JOB LIST RELOADED', len(jobs), flush=True)
            except (OSError, ValueError) as error:  # half-written file; retry next loop
                print('job list reload deferred', error, flush=True)
        for key, (proc, gpu, expected, start) in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            del running[key]
            job = next(j for j in jobs if j['key'] == key)
            ok = code == 0 and Path(job['result']).is_file()
            if code == 75:  # entrypoint deferral: not a scientific failure, do not consume retries
                attempts[key] -= 1
            write(STATE / f'{key}.json', dict(status='complete' if ok else 'failed', exit=code, attempts=attempts[key],
                                             gpu=gpu, seconds=time.time() - start, time=time.time()))
        done = {j['key'] for j in jobs if Path(j['result']).is_file()}
        cleanup(jobs, done)
        pending = [j for j in jobs if j['key'] not in done and j['key'] not in running and not j.get('disabled')
                   and attempts[j['key']] < MAX_ATTEMPTS and all(Path(r).is_file() for r in j['requires'])]
        status = gpu_status(); launched = False
        usable = [g for g in gpus if g in status]
        if not usable:
            print('no readable GPU; waiting', flush=True)
        for g in gpus:
            if g not in status:
                status[g] = (1e12, 1.0)  # unreadable card: never admit work on it
        caps = family_caps()
        by_family = {}
        for key in running:
            fam = known[key]['family']; by_family[fam] = by_family.get(fam, 0) + 1
        cores = os.cpu_count() or 1
        load1 = os.getloadavg()[0]
        util = cpu_utilization()
        # user rule 2026-11-09: suxin CPU may reach ~90% but never 100% -> hold new launches above _max_cpu_util
        too_busy = (util > float(caps.get('_max_cpu_util', 0.88)) or load1 > float(caps.get('_max_load_frac', 0.5)) * cores
                    or len(running) >= int(caps.get('_max_jobs', 40)))
        for job in pending:
            if too_busy:  # CPU is shared with other users: do not add work while the host is loaded
                break
            if ram_available_fraction() < RAM_RESERVE:
                break
            # 2026-12-15: a 7B job needs ~41-48 GB of anonymous RAM while its weights load (first minutes), far above the
            # few GB it holds afterwards, and MemAvailable only drops once the load has happened. Many simultaneous cold
            # starts caused a global OOM on lyx (3 jobs killed). Limit how many jobs are still ramping up at once.
            ramping = sum(1 for r in running.values() if time.time() - r[3] < float(caps.get('_ramp_seconds', 300)))
            if ramping >= int(caps.get('_max_ramping', 99)):
                break
            if job['family'] in caps and by_family.get(job['family'], 0) >= caps[job['family']]:
                continue
            # least-loaded card first (fewest running jobs, then lowest memory), so work spreads over all 8 GPUs
            for gpu in sorted(gpus, key=lambda g: (sum(1 for r in running.values() if r[1] == g), status[g][0])):
                used, total = status[gpu]
                mine = [r for r in running.values() if r[1] == gpu]
                # Count expected peaks of jobs still ramping up (first 10 minutes) on top of nvidia-smi usage.
                ramp = sum(r[2] for r in mine if time.time() - r[3] < 600)
                if len(mine) >= int(caps.get('_slots', SLOTS)) or used + ramp + job['expected_peak_mib'] > GPU_LIMIT * total:
                    continue
                attempts[job['key']] += 1
                threads = str(int(caps.get('_threads', 2)))  # BLAS/OpenMP otherwise default to every core of the host
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1', OMP_WAIT_POLICY='PASSIVE',
                           **{k: threads for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                                   'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')})
                log = open(LOGS / f"{job['key']}.log", 'a')
                proc = subprocess.Popen([sys.executable, '-u', __file__, 'job', job['key']], env=env,
                                        stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT),
                                        preexec_fn=lambda: os.nice(int(caps.get('_nice', 15))))  # shared host: always yield to others
                running[job['key']] = (proc, gpu, job['expected_peak_mib'], time.time())
                write(STATE / f"{job['key']}.json", dict(status='running', pid=proc.pid, gpu=gpu,
                                                         attempts=attempts[job['key']], time=time.time()))
                launched = True
                break
            if launched:
                break  # re-read GPU status before the next placement
        failed = [k for k in attempts if attempts[k] >= MAX_ATTEMPTS and k not in done and k not in running]
        write(CAMPAIGN / 'status.json', dict(time=time.time(), total=len(jobs), complete=len(done),
              running={k: dict(gpu=v[1], pid=v[0].pid, seconds=int(time.time() - v[3])) for k, v in running.items()},
              waiting=len(pending), failed_exhausted=failed,
              gpu_used_mib={g: status[g][0] for g in usable}, unreadable_gpus=[g for g in gpus if g not in usable], ram_available_fraction=round(ram_available_fraction(), 3),
              load1=round(load1, 1), cpu_util=round(util, 3), cores=cores, held_back_by_load=too_busy))
        # Stay alive while any incomplete job can still run (including jobs waiting on inputs);
        # exit only when everything is done or the remainder is exhausted / depends on exhausted jobs.
        exhausted_results = {known[k]['result'] for k in failed}
        alive = [j for j in jobs if j['key'] not in done and attempts[j['key']] < MAX_ATTEMPTS
                 and not exhausted_results.intersection(j['requires'])]
        if (CAMPAIGN / 'KEEP_ALIVE').exists():  # continuous campaigns (e.g. H+ checkpoints keep arriving)
            time.sleep(5 if launched else 20)
            continue
        if len(done) == len(jobs) or (not running and not alive):
            print('SCHEDULER EXIT', len(done), 'of', len(jobs), 'failed', failed, flush=True)
            write(CAMPAIGN / 'SCHEDULER_FINISHED.json', dict(time=time.time(), complete=len(done), total=len(jobs), failed=failed))
            return
        time.sleep(5 if launched else 20)


def main():
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['job', 'schedule']); p.add_argument('key', nargs='?')
    p.add_argument('--gpus', default='0,1,2,3,4,5,6,7'); a = p.parse_args()
    if a.mode == 'job':
        run_job(a.key)
    else:
        schedule([int(g) for g in a.gpus.split(',')])


if __name__ == '__main__':
    main()
