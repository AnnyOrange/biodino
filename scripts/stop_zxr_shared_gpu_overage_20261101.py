"""Stop only verified evaluation workers that keep shared GPUs above 60%."""
import argparse
import ctypes
import json
import os
import platform
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'outputs/02_eval_runs/unified_paper/audits/scale_seed_id_20261031'
TARGETS = {
    4: (2167851, 'run_unified_paper_ctc.py', 'biodino_100tb_seed3_ck5999'),
    6: (2061946, 'run_unified_paper_ctc.py', 'biodino_1pb_seed2_ck3499'),
    7: (2704232, 'run_unified_paper_rsna.py', 'biodino_1pb_seed1_ck4999'),
}
LIBC = ctypes.CDLL(None, use_errno=True)


def pidfd_open(pid):
    if hasattr(os, 'pidfd_open'):
        return os.pidfd_open(pid)
    if platform.machine() != 'x86_64':
        raise RuntimeError('pidfd syscall number unknown on this architecture')
    fd = LIBC.syscall(434, pid, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    return fd


def pidfd_signal(fd, sig):
    if hasattr(signal, 'pidfd_send_signal'):
        signal.pidfd_send_signal(fd, sig)
        return
    if platform.machine() != 'x86_64':
        raise RuntimeError('pidfd syscall number unknown on this architecture')
    if LIBC.syscall(424, fd, sig, 0, 0) < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))


def command(pid):
    return [os.fsdecode(item) for item in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if item]


def gpu_rows():
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total',
                             '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True)
    return {index: (used, total) for index, used, total in
            ([int(part.strip()) for part in line.split(',')] for line in result.stdout.splitlines())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    rows = gpu_rows()
    actions = []
    for gpu, (child, entry, model) in TARGETS.items():
        used, total = rows[gpu]
        item = dict(gpu=gpu, used_mib=used, total_mib=total, child_pid=child)
        try:
            child_fd = pidfd_open(child)
            child_cmd = command(child)
            parent = int(Path(f'/proc/{child}/stat').read_text().rsplit(')', 1)[1].split()[1])
            parent_fd = pidfd_open(parent)
            parent_cmd = command(parent)
            if (entry not in ' '.join(child_cmd) or model not in child_cmd or
                    'unified_paper_queue.py' not in ' '.join(parent_cmd) or
                    f'--gpu {gpu}' not in ' '.join(parent_cmd) or
                    int(Path(f'/proc/{child}/stat').read_text().rsplit(')', 1)[1].split()[1]) != parent):
                raise ValueError('process identity changed')
            item.update(parent_pid=parent, child_command=child_cmd, parent_command=parent_cmd)
            if used > .60 * total and args.apply:
                pidfd_signal(parent_fd, signal.SIGTERM)
                item['action'] = 'parent_sigterm'
            else:
                item['action'] = 'dry_run' if not args.apply else 'below_limit'
            os.close(parent_fd)
            os.close(child_fd)
        except (OSError, ValueError, RuntimeError) as error:
            item['action'] = 'skipped'
            item['error'] = str(error)
        actions.append(item)
    if args.apply:
        AUDIT.mkdir(parents=True, exist_ok=True)
        path = AUDIT / 'shared_gpu_overage_stop_20261101.json'
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(time=time.time(), actions=actions), indent=2) + '\n')
        temp.replace(path)
    print(json.dumps(actions))


if __name__ == '__main__':
    main()
