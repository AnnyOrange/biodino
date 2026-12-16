#!/usr/bin/env python3
"""Main-side controller: keep suxin supplied with H+ checkpoints from hxw (newest first, older ones as backfill).

Every 3 minutes:
  * list the exports on hxw on the 3904-step grid (7807 + 3904k);
  * read suxin's per-point progress; if fewer than MAX_OPEN points are still unfinished (and no push is running,
    and suxin has disk), start the push of the newest not-yet-pushed point.
lyx was dropped (2026-11-09, it is needed by a colleague). Cadence decided by the user: one point per 3904 steps counted back from 27327 (7807, 11711, 15615, 19519, 23423, 27327, 31231, ...). Control traffic only: weights go hxw -> suxin directly through the
write-only rrsync key (see AGENTS.md).  PAUSE file: outputs/02_eval_runs/hplus_fmid_suxin_20261109/PAUSE
"""
import json, subprocess, sys, time
from pathlib import Path

ROOT = Path('/mnt/huawei_deepcad/dinov3')
CAMP = ROOT / 'outputs/02_eval_runs/hplus_fmid_suxin_20261109'
LOG = CAMP / 'controller.log'
STATE = CAMP / 'controller_state.json'
MAX_OPEN = 6            # points whose NON-CTC jobs are unfinished + staged markers (CTC is slow, runs in the background)
PUSH_BATCH = 3          # push up to this many points per invocation when the queue is shallow
LOOP_SECONDS = 180
MIN_FREE_GIB = 120
FIRST, OFFSET, INTERVAL = 5855, 976, 1952
SUXIN_BASE = '/data_2/suxin/runs/hplus_fmid_20261109'
HXW_EXPORTS = '/data/xzj_checkpoint_offload/biodino_hs6_weights/20TB/Hplus/continuation_8gpu_hxw/training_run/eval'


def log(msg):
    CAMP.mkdir(parents=True, exist_ok=True)
    with LOG.open('a') as f:
        f.write(f"{time.strftime('%FT%TZ', time.gmtime())} {msg}\n")


def ssh(host, command, timeout=120):
    return subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', host, command],
                          capture_output=True, text=True, timeout=timeout)


def hxw_state():
    code = f'''python3 - <<EOF
import glob,os,json,time,subprocess
E="{HXW_EXPORTS}"
steps=[]
for p in glob.glob(E+"/training_*/teacher_checkpoint.pth"):
    s=int(os.path.basename(os.path.dirname(p)).split("_")[1])
    if os.path.getsize(p)>3e9 and time.time()-os.path.getmtime(p)>600 and s>{FIRST} and ((s-7807)%3904==0 and s>=7807 or s in (16591,17567,21471)): steps.append(s)  # user decision 2026-11-09: one point per 3904 steps (7807, 11711, ..., 27327, 31231, ...)
push=subprocess.run("pgrep -fc 'python3 push_hplus_to_suxin[.]py'",shell=True,capture_output=True,text=True).stdout.strip()
pushed=[]
try:
    for l in open(os.path.expanduser("~/hplus_suxin_relay_20261109/push.log")):
        if " pushed in " in l: pushed.append(int(l.split("step ")[1].split()[0]))
except OSError: pass
print(json.dumps(dict(steps=sorted(steps),pushing=int(push or 0)>0,pushed=pushed)))
EOF'''
    r = ssh('5090-hxw-xzj', code)
    return json.loads(r.stdout.strip().splitlines()[-1])


def suxin_state():
    r = ssh('suxin-8H100-1', f'cd {SUXIN_BASE} && ./bw.sh /mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python -u '
                              '/mnt/huawei_deepcad/dinov3/scripts/hplus_suxin_20261109.py status')
    return json.loads(r.stdout.strip().splitlines()[-1])


def step_once():
    if (CAMP / 'PAUSE').exists():
        return
    hx, sx = hxw_state(), suxin_state()
    registered = {int(k): v for k, v in sx['points'].items()}
    unfinished = [s for s, v in registered.items() if v['tier1_done'] < v['tier1_total']]  # CTC (tier 3) must not hold the queue shut
    staged = sx['staged_markers']
    already = set(registered) | set(staged) | set(hx['pushed'])
    todo = sorted((s for s in hx['steps'] if s not in already), reverse=True)  # newest first, older = backfill
    open_points = len(unfinished) + len(staged)
    state = dict(time=time.time(), hxw_grid_steps=hx['steps'], pushing=hx['pushing'], registered=sorted(registered),
                 unfinished=sorted(unfinished), staged=staged, todo=todo, free_gib=sx['free_gib'])
    STATE.write_text(json.dumps(state, indent=2) + '\n')
    if hx['pushing'] or not todo or open_points >= MAX_OPEN or sx['free_gib'] < MIN_FREE_GIB:
        return
    batch = todo[:max(1, min(PUSH_BATCH, MAX_OPEN - open_points))]
    steps = ' '.join(str(x) for x in batch)
    r = ssh('5090-hxw-xzj', f'cd ~/hplus_suxin_relay_20261109 && (nohup setsid python3 push_hplus_to_suxin.py {steps} '
                            f'>> push.stdout 2>&1 < /dev/null &) ; sleep 1; echo started')
    log(f'started push of steps {steps} (open_points={open_points}, free={sx["free_gib"]}GiB): {r.stdout.strip()} {r.stderr.strip()[:100]}')


def main():
    log('controller start')
    while True:
        try:
            step_once()
        except Exception as e:  # network blips must not kill the loop
            log(f'iteration error: {e!r}'[:300])
        time.sleep(LOOP_SECONDS)


if __name__ == '__main__':
    step_once() if len(sys.argv) > 1 and sys.argv[1] == 'once' else main()
