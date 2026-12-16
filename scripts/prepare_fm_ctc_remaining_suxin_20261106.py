#!/usr/bin/env python3
"""Add every still-unfinished, unclaimed 17-FM native CTC job to the suxin rerun job list.

- Source of truth for "unfinished": execution_jobs.csv (cell_tracking, required_for_current_protocol) and
  the FM workspace claim directory. A job already claimed by a live qi/zxr worker is left to that worker
  (killing in-flight work only wastes it); everything else moves to suxin.
- Reservation: a claim symlink with the FM worker's own format and host label 'suxin-8H100-1'. worker.alive()
  returns None for unknown hosts and claim() treats `alive is not False` as live, so qi workers never steal it.
- UNI is excluded here (all 25 UNI CTC jobs are already in the list after the LayerScale fix).
Usage: prepare (writes jobs) | claim (creates reservations) | release KEY... | status
"""
import csv, json, os, sys, time
from pathlib import Path

ROOT = Path('/mnt/huawei_deepcad/dinov3')
MASTER = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924'
CAMPAIGN = ROOT / 'outputs/02_eval_runs/uni_layerscale_rerun_20261106'
JOBS = CAMPAIGN / 'stage/uni_jobs.json'
FM = Path('/mnt/liyixin22/fm')
CLAIMS = FM / 'queue/claims'
HOST = 'suxin-8H100-1'
CTC_ROOT = '/data_2/suxin/runs/fm_uni_layerscale_rerun_20261106/ctcroot'


def remaining():
    fms = [m['model'] for m in json.loads((FM / 'config.json').read_text())['models'] if m['kind'] == 'fm']
    rows = [r for r in csv.DictReader((MASTER / 'execution_jobs.csv').open())
            if r['task'] == 'cell_tracking' and r['model'] in fms and r['model'] != 'uni'
            and r['required_for_current_protocol'] == 'True' and r['metric_run_complete'] != 'True']
    queue = {t['key']: t for t in json.loads((ROOT / 'outputs/02_eval_runs/unified_paper/ctc_queue.json').read_text())['tasks']}
    # Re-runnable: a claim that is already ours (host == HOST) counts as 'taken by suxin', not as someone else's.
    claimed = {}
    for p in (CLAIMS.iterdir() if CLAIMS.is_dir() else []):
        try:
            claimed[p.name] = json.loads(os.readlink(p)).get('host')
        except (OSError, ValueError):
            claimed[p.name] = 'unknown'
    take, skipped = [], []
    for r in rows:
        key = r['task_key']
        (skipped if claimed.get(key, HOST) != HOST else take).append(key)
    return rows, queue, take, skipped


def prepare():
    rows, queue, take, skipped = remaining()
    data = json.loads(JOBS.read_text())
    jobs = [j for j in data['jobs'] if not (j['family'] == 'ctc' and not j['key'].startswith('uni__'))]
    seen_model = set()
    for key in sorted(take, key=lambda k: (queue[k]['seed'], queue[k]['fold'], k)):
        t = queue[key]
        # one cheap job per model first, so a loader problem surfaces before 150 attempts are spent
        prio = 0 if t['model'] not in seen_model else 2
        seen_model.add(t['model'])
        jobs.append(dict(key=key, family='ctc', task='cell_tracking', dataset='ctc', fold=t['fold'], seed=t['seed'],
                         entrypoint=t['entrypoint'], args=t['args'], root=CTC_ROOT, prio=prio,
                         result=f"{CTC_ROOT}/outputs/02_eval_runs/unified_paper/results/{t['model']}/ctc/fold{t['fold']}/seed{t['seed']}/component_result.json",
                         requires=[str(CAMPAIGN / 'CTC_READY')], expected_peak_mib=8000))
    for j in jobs:
        if j['key'].startswith('uni__') and j['family'] == 'ctc':
            j['prio'] = 1
    # Jobs claimed by qi/zxr workers for far longer than a fold takes on suxin (fold2 ~1.7 h) are treated as
    # stuck: run a duplicate here. The other owners' processes/claims are NOT touched; whichever finishes
    # first is used and the merge step must record which copy was used.
    stale_hours = float(os.environ.get('STALE_HOURS', '6'))
    stale = []
    for key in skipped:
        try:
            owner = json.loads(os.readlink(CLAIMS / key))
        except OSError:
            continue
        if owner.get('host') != HOST and (time.time() - owner.get('claimed', time.time())) / 3600 > stale_hours:
            t = queue[key]; stale.append(key)
            jobs.append(dict(key=key, family='ctc', task='cell_tracking', dataset='ctc', fold=t['fold'], seed=t['seed'],
                             entrypoint=t['entrypoint'], args=t['args'], root=CTC_ROOT, prio=3, duplicate_of_inflight=owner,
                             result=f"{CTC_ROOT}/outputs/02_eval_runs/unified_paper/results/{t['model']}/ctc/fold{t['fold']}/seed{t['seed']}/component_result.json",
                             requires=[str(CAMPAIGN / 'CTC_READY')], expected_peak_mib=8000))
    data['jobs'] = jobs
    JOBS.write_text(json.dumps(data, indent=2) + '\n')
    (CAMPAIGN / 'fm_ctc_remaining_plan.json').write_text(json.dumps(dict(
        created=time.time(), taken_by_suxin=sorted(take), left_to_in_flight_owner=sorted(skipped),
        duplicated_on_suxin_because_stale=sorted(stale)), indent=2) + '\n')
    print(json.dumps(dict(incomplete_non_uni=len(rows), taken=len(take), left_in_flight=len(skipped), duplicated_stale=len(stale), total_jobs=len(jobs))))


def claim():
    plan = json.loads((CAMPAIGN / 'fm_ctc_remaining_plan.json').read_text())
    made = skipped = 0
    for key in plan['taken_by_suxin']:
        owner = dict(host=HOST, pid=1, start_ticks='suxin-reservation', task=key, claimed=time.time(),
                     note='reserved for the suxin rerun scheduler; release when the job finishes or is abandoned')
        try:
            os.symlink(json.dumps(owner), CLAIMS / key)
            made += 1
        except FileExistsError:
            skipped += 1
    print(f'claims created={made} already_present={skipped}')


def release(keys):
    for key in keys:
        p = CLAIMS / key
        if p.is_symlink() and json.loads(os.readlink(p)).get('host') == HOST:
            p.unlink(); print('released', key)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'prepare'
    {'prepare': prepare, 'claim': claim}.get(cmd, lambda: release(sys.argv[2:]))()
