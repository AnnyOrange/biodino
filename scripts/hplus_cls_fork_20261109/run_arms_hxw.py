#!/usr/bin/env python3
"""hxw supervisor for the four H+ CLS global-recovery arms (user plan 2026-11-09/10).

* Two GPU groups (0-3, 4-7). Queue: A then B on 0-3, C then D on 4-7. An arm is complete when its final
  DCP state (fork + 2048) exists. A crashed arm is restarted from its latest full DCP state (max 3 failures).
* Every EMA export (eval/training_<step>/teacher_checkpoint.pth, every 1024 updates) is SHA256-hashed and pushed
  to suxin through the existing write-only rrsync key as  arm_<arm>__training_<step>.pth, then a
  arm_<arm>__training_<step>.done.json marker LAST. (Names do not match the H+ ingest glob training_*.marker.json.)
* STOP file in the work dir: no new launches (running arms continue).
Never deletes any checkpoint (user requirement: keep all full states).
"""
import hashlib, json, os, subprocess, time
from pathlib import Path

W = Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/20TB/Hplus/cls_fork_20261109')
PLAN = json.loads((W / 'arms_plan.json').read_text())
FORK = int(PLAN['fork'])
FINAL = FORK + 2048
# user 2026-11-10: B -> pure cooldown, D -> exact lw5 recipe (cooldown + official H+ cls+patch distillation)
# user 2026-11-11: A finished (18639); D moved to 5090-zxr; C continues from 18639 at constant LR to 22735 on all 8 GPUs
GROUPS = {'0,1,2,3,4,5,6,7': ['C_cls_official_hplus_hoptimus0']}
PORTS = {'0,1,2,3,4,5,6,7': 29923}
FINAL_OF = {'C_cls_official_hplus_hoptimus0': 22735}   # last update (train.max_updates 22736 is exclusive)
KEY = Path.home() / '.ssh/hplus_to_suxin_20261109_ed25519'
DEST = 'suxin@120.48.126.4:./'
STATE = W / 'supervisor_state.json'
LOG = W / 'supervisor.log'


def log(msg):
    with LOG.open('a') as f:
        f.write(f"{time.strftime('%FT%TZ', time.gmtime())} {msg}\n")


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()


def rsync(src, name):
    ssh = f"ssh -i {KEY} -o IdentitiesOnly=yes -o BatchMode=yes -o ServerAliveInterval=30 -p 19182"
    for attempt in range(1, 6):
        r = subprocess.run(['rsync', '-a', '--partial', '--partial-dir=.rsync-partial', '--bwlimit=20000',
                            '-e', ssh, str(src), DEST + name], capture_output=True, text=True)
        if r.returncode == 0:
            return True
        log(f'rsync {name} attempt {attempt} rc={r.returncode} {r.stderr.strip()[:200]}')
        time.sleep(30)
    return False


def full_states(arm):
    d = W / 'arms' / arm / 'ckpt'
    return sorted(int(p.name) for p in d.glob('*') if p.name.isdigit() and (p / '.metadata').is_file()) if d.exists() else []


class Adopted:
    """An arm launched by an earlier supervisor instance (its own session, so it survived our restart)."""
    def __init__(self, pid):
        self.pid, self.returncode = pid, None

    def poll(self):
        if Path(f'/proc/{self.pid}').exists():
            return None
        self.returncode = 'unknown(adopted)'
        return self.returncode


def adopt():
    """Find running torchrun launchers of our arms: '--output-dir <W>/arms/<arm>' on their command line."""
    found = {}
    for d in Path('/proc').glob('[0-9]*'):
        try:
            argv = (d / 'cmdline').read_bytes().split(b'\0')
        except OSError:
            continue
        argv = [x.decode(errors='replace') for x in argv]
        if 'torch.distributed.run' not in argv or '--output-dir' not in argv:
            continue
        out = argv[argv.index('--output-dir') + 1]
        for group, arms in GROUPS.items():
            for arm in arms:
                if out == str(W / 'arms' / arm):
                    found[group] = (arm, Adopted(int(d.name)))
    return found


def main():
    state = json.loads(STATE.read_text()) if STATE.exists() else dict(procs={}, failures={}, pushed=[])
    procs = adopt()  # group -> (arm, Popen | Adopted)
    for group, (arm, p) in procs.items():
        log(f'adopted running {arm} on GPUs {group} pid={p.pid}')
    while True:
        for group, arms in GROUPS.items():
            if group in procs:
                arm, p = procs[group]
                if p.poll() is None:
                    continue
                done = FINAL_OF.get(arm, FINAL) in full_states(arm)
                log(f'{arm} exited rc={p.returncode} complete={done} states={full_states(arm)}')
                if not done:
                    state['failures'][arm] = state['failures'].get(arm, 0) + 1
                del procs[group]
            if (W / 'STOP').exists():
                continue
            todo = [a for a in arms if FINAL_OF.get(a, FINAL) not in full_states(a) and state['failures'].get(a, 0) < 3]
            if not todo:
                continue
            arm = todo[0]
            out = W / 'arms' / arm
            first = full_states(arm) in ([], [FORK])
            cmd = [str(W / 'code/launch_arm.sh'), str(out), group, str(PORTS[group]), str(FORK)]
            env = dict(os.environ, EXPECT_FORK_START='1' if first else '0')
            logf = open(out / f'attempt_{int(time.time())}.log', 'w')
            p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            procs[group] = (arm, p)
            state['procs'][group] = dict(arm=arm, pid=p.pid, started=time.time(), resume_from=max(full_states(arm) or [FORK]))
            log(f'started {arm} on GPUs {group} pid={p.pid} from {state["procs"][group]["resume_from"]}')
        # push finished EMA exports (written > 5 min ago) to suxin
        for arm in [a for arms in GROUPS.values() for a in arms]:
            for wt in sorted((W / 'arms' / arm / 'eval').glob('training_*/teacher_checkpoint.pth')):
                step = int(wt.parent.name.split('_')[1])
                tag = f'{arm}__training_{step}'
                if tag in state['pushed'] or step == FORK or time.time() - wt.stat().st_mtime < 300:
                    continue
                sha = digest(wt)
                cfg = W / 'arms' / arm / 'config.yaml'
                if rsync(wt, f'arm_{tag}.pth') and rsync(cfg, f'arm_{tag}.config.yaml'):
                    m = W / f'.marker_{tag}.json'
                    m.write_text(json.dumps(dict(arm=arm, step=step, sha256=sha, bytes=wt.stat().st_size,
                                                 config_sha256=digest(cfg), source=str(wt))) + '\n')
                    if rsync(m, f'arm_{tag}.done.json'):
                        state['pushed'].append(tag)
                        log(f'pushed {tag} sha={sha[:12]}')
        STATE.write_text(json.dumps(state, indent=2) + '\n')
        time.sleep(60)


if __name__ == '__main__':
    main()
