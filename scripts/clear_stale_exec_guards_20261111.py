#!/usr/bin/env python3
"""Clear STALE execution guards of the S+/B - scale-order - H+ arm FM-ID campaign (incident 2026-11-11).

A task's execution guard is a symlink  locks/execution_<task>.claimdir -> {"host","child_pid","start_ticks",...}.
If the owning process is SIGKILLed the guard is never released and every later contender exits with
"DEFER DUPLICATE TASK" forever (F 18639 produced 0 results for 3.5 h this way).

Rules (conservative): only guards of tasks that are in splus_b_fmid_queue.json, still have NO result file, whose owner
(pid + start_ticks) is verified DEAD on its host (local /proc, or ssh for qi/cpu nodes) in two checks 60 s apart.
Every removal is appended to incidents/stale_execution_guards_20261111/removed.jsonl first.  Unreachable host -> keep.
"""
import glob, json, os, subprocess, sys, time
from pathlib import Path

REPO = Path('/mnt/liyixin22/20tb_splus_b_fmid_20261102/repo/outputs/02_eval_runs/unified_paper')
LOCKS, QUEUE = REPO / 'locks', REPO / 'splus_b_fmid_queue.json'
AUDIT = REPO / 'incidents/stale_execution_guards_20261111/removed.jsonl'
LOCAL_HOST = '5090-zxr'


def start_ticks_local(pid):
    try:
        return open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()[19]
    except OSError:
        return None


def start_ticks_remote(host, pids):
    cmd = ('for p in %s; do [ -r /proc/$p/stat ] && echo "$p $(sed "s/.*) //" /proc/$p/stat | awk \'{print $20}\')"; done'
           % ' '.join(map(str, pids)))
    r = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', host, cmd], capture_output=True, text=True, timeout=45)
    if r.returncode not in (0, 1):
        raise RuntimeError(r.stderr[-200:])
    return {int(a.split()[0]): a.split()[1] for a in r.stdout.splitlines() if len(a.split()) == 2}


def candidates():
    pending = {t['key'] for t in json.loads(QUEUE.read_text())['tasks'] if not Path(t['result']).is_file()}
    out = []
    for f in glob.glob(str(LOCKS / 'execution_*.claimdir')):
        try:
            raw = os.readlink(f)
            o = json.loads(raw)
        except (OSError, ValueError):
            continue
        if o.get('task') in pending:
            out.append((f, raw, o))
    return out


def dead(cands):
    by = {}
    for f, raw, o in cands:
        by.setdefault(o['host'], []).append((f, raw, o))
    res = []
    for host, lst in by.items():
        try:
            if host == LOCAL_HOST:
                live = {o['child_pid']: start_ticks_local(o['child_pid']) for _, _, o in lst}
            else:
                live = start_ticks_remote(host, [o['child_pid'] for _, _, o in lst])
        except Exception as e:
            print('host check failed, keeping', host, e, flush=True)
            continue
        for f, raw, o in lst:
            if str(live.get(o['child_pid'])) != str(o['start_ticks']):
                res.append((f, raw, o))
    return res


def once():
    first = dead(candidates())
    if not first:
        return 0
    time.sleep(60)
    second = {f for f, _, _ in dead(candidates())}
    removed = 0
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    for f, raw, o in first:
        if f not in second:
            continue
        try:
            if os.readlink(f) != raw:
                continue          # replaced by a new live owner meanwhile
            with AUDIT.open('a') as a:
                a.write(json.dumps(dict(time=time.time(), file=os.path.basename(f), raw=o)) + '\n')
            os.unlink(f)
            removed += 1
        except OSError as e:
            print('unlink failed', f, e, flush=True)
    if removed:
        print(time.strftime('%FT%TZ', time.gmtime()), 'removed stale execution guards:', removed, flush=True)
    return removed


if __name__ == '__main__':
    if '--once' in sys.argv:
        once()
    else:
        while True:
            try:
                once()
            except Exception as e:
                print('error', e, flush=True)
            time.sleep(300)
