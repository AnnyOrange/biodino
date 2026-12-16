#!/usr/bin/env python3
"""Stop each HXW S+/B/H+ training after its requested checkpoint is complete."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import time
import zipfile

from supervise_sbh_20tb_hxw_20261027 import identity, read, run_processes, write


def complete_archive(path):
    if not path.is_file() or path.stat().st_size < 1_000_000:
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            return bool(archive.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


def verified_launcher(pid, start_ticks, output):
    if not pid or identity(pid) != start_ticks:
        return False
    args = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
    return (b'torch.distributed.run' in args and b'--output-dir' in args and
            args[args.index(b'--output-dir') + 1].decode() == output and
            os.getpgid(pid) == pid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    args = parser.parse_args()
    root = args.campaign
    with (root / 'stop_after_target.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        request = read(root / 'STOP_AFTER_TARGET_CHECKPOINTS.json', {})
        targets = request.get('targets', {})
        if not targets:
            return
        plan = read(root / 'plan.json')
        status = read(root / 'status.json', {})
        if time.time() - status.get('updated', 0) > 90:
            raise RuntimeError('Training supervisor status is stale')
        models = {model['name']: model for model in plan['models']}
        if set(targets) != set(models):
            raise ValueError('Stop request must identify all three training models')
        record_path = root / 'stop_after_target_status.json'
        records = read(record_path, {})
        for name, target in targets.items():
            model = models[name]
            output = Path(model['output'])
            row = status['models'][name]
            event = records.setdefault(name, {'target_checkpoint': target})
            own = run_processes(str(output))
            if event.get('signal_sent_at'):
                if not own:
                    event['stopped_at'] = event.get('stopped_at', time.time())
                elif time.time() - event['signal_sent_at'] >= 60:
                    # Only the verified original process group is eligible for a retry.
                    pid = event['launcher_pid']
                    if verified_launcher(pid, event['launcher_start_ticks'], str(output)):
                        os.killpg(pid, signal.SIGKILL)
                        event['kill_retry_at'] = time.time()
                continue
            if row.get('checkpoint_updates', 0) < target + 1:
                continue
            full = output / 'ckpt' / str(target) / 'checkpoint.pth'
            ema = output / 'eval' / f'training_{target}' / 'teacher_checkpoint.pth'
            if not complete_archive(full) or not complete_archive(ema):
                continue
            signature = [full.stat().st_size, full.stat().st_mtime_ns,
                         ema.stat().st_size, ema.stat().st_mtime_ns]
            if event.get('observed_files') != signature:
                event['observed_files'] = signature
                event['first_observed_at'] = time.time()
                continue
            if time.time() - event['first_observed_at'] < 15:
                continue
            launcher = row.get('train_pid')
            start_ticks = identity(launcher)
            if not own or not verified_launcher(launcher, start_ticks, str(output)):
                raise RuntimeError(f'{name}: original training process identity changed')
            # The existing watchdog checks this marker before any restart.
            stop_marker = root / 'STOP_NEW_TRAINING'
            if not stop_marker.exists():
                write(stop_marker, {'requested_at': request.get('requested_at'),
                                    'reason': 'Stop S+/B/H+ after requested checkpoints for data transfer',
                                    'targets': targets})
            event.update(full_checkpoint=str(full), ema_checkpoint=str(ema),
                         checkpoint_updates=row['checkpoint_updates'],
                         launcher_pid=launcher, launcher_start_ticks=start_ticks,
                         signal_sent_at=time.time())
            write(record_path, records)
            os.killpg(launcher, signal.SIGTERM)
        write(record_path, records)
        if all(records[name].get('stopped_at') for name in targets):
            supervisor = status.get('supervisor_pid')
            if identity(supervisor) == status.get('start_ticks'):
                args = (Path('/proc') / str(supervisor) / 'cmdline').read_bytes().split(b'\0')
                if (b'supervise_sbh_20tb_hxw_20261027.py' in
                        b' '.join(args) and str(root).encode() in args):
                    os.kill(supervisor, signal.SIGTERM)


if __name__ == '__main__':
    main()
