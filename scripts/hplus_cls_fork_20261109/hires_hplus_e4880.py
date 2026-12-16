#!/usr/bin/env python3
"""[2026-11-16 copy: base = E4880 21471 (75.03, best H+), user: "HR 改成从 E4880 的 21471 开始"; layout auto: 8 GPUs x 32 x 4 if zxr comes back with 8 GPUs, else 4 x 64 x 4]
High-resolution stage for the current best H+ (user 2026-11-13): "在现有数据集上直接开 384 和 512，像 DINO 一样，还是跑 20TB，
在目前的 H+ best 上继续跑，直接 8 卡".

Base: E_mt3_lw5weights full DCP state 18639 (three-teacher lw5 cooldown, 74.59 six-family E20 = best tested H+ point).
Recipe = the E arm config with only these changes:
  * crops: global [384, 512] at ratio [0.5, 0.5] (DINOv3 high-res adaptation style, mixed per batch), local 112, no Gram;
    same 20TB shards (512x512 tiles), same global/local scale ranges and augmentation;
  * pure SSL (DINO + iBOT + KoLeo): external distillation off (teachers are fixed-resolution);
  * schedule: optim.lr 1e-5 (base schedule value at 18640 = ~1e-5, no warm-up, cf. official 1.25e-5), then the usual
    cooldown override from 18640 over 4880 updates: lr -> 1e-6 linearly, momentum -> 1, teacher temperature frozen;
  * layout 8 GPUs x 32 x accumulation 4 = 1024, 256 images per micro-step (= E); full activation checkpointing for the 4x tokens.
    If the first attempt OOMs before any state past the fork is saved, the micro-batch is halved (accumulation doubled) once more
    down to 8; never after a save (that would change the Sinkhorn/KoLeo groups mid-run).
  * full state + EMA export every 976 updates (19615, 20591, 21567, 22543, 23519); all states kept (max_to_keep null).

Waits until E4880 and F4880 are both complete and every GPU has >= MIN_FREE MiB free.  STOP file: no (re)launch.
Never restarts after SIGKILL/SIGTERM (user kill) and never deletes a checkpoint.
"""
import fcntl, json, os, subprocess, time
from pathlib import Path

from omegaconf import OmegaConf

WS = Path('/mnt/huawei_deepcad/dinov3/outputs/01_training_runs/hplus_cls_fork_20261109')
BASE_CFG = WS / 'arms/E4880_mt3_lw5weights/arm_config.yaml'
SRC_STATE = WS / 'arms/E4880_mt3_lw5weights/ckpt/21471'
ARM = 'HR_E4880_21471_g384_512'
OUT = WS / 'arms' / ARM
FORK, LENGTH, PERIOD = 21471, 4880, 976
FINAL = FORK + LENGTH                      # last update index 23519
PY = '/home/lxy/miniconda3/envs/dinov3/bin/python'
PORT, MIN_FREE = 29976, 29000
# 2026-11-16: one zxr GPU fell off the bus at 2026-11-13 19:39 (Xid / RmInitAdapter failed) during attempt 1 -> 7 GPUs left;
# run on 4 GPUs x 64 x 4 (still 256 images per micro-step = E); OOM before the first save halves the micro-batch (min 16)
NGPU, GPU_LIST = 4, '0,1,2,3'


BAD_BUS = '0000:5A:00.0'   # this card fell off the PCIe bus twice (2026-11-13 19:39, 2026-11-16 04:22, NVRM RmInitAdapter failed); never use it


def healthy_gpus():
    """[(uuid, index)] of all GPUs except the bad bus id; empty if nvidia-smi fails."""
    r = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id', '--format=csv,noheader'], capture_output=True, text=True)
    out = []
    for l in r.stdout.splitlines():
        i, u, b = [x.strip() for x in l.split(',')]
        if b.upper().endswith(BAD_BUS[4:]):
            continue
        out.append((u, int(i)))
    return out


def choose_layout():
    """8 healthy GPUs -> 8 x 32; otherwise the first 4 healthy ones (by UUID) -> 4 x 64; both give 256 images per micro-step."""
    global NGPU, GPU_LIST
    h = healthy_gpus()
    if len(h) >= 8:
        NGPU, GPU_LIST = 8, ','.join(u for u, _ in h[:8]); return 32
    NGPU, GPU_LIST = 4, ','.join(u for u, _ in h[:4])
    return 64


LOG, STATE = WS / 'supervisor_zxr_HR2.log', WS / 'supervisor_zxr_HR2_state.json'


def log(m):
    with LOG.open('a') as f:
        f.write(f"{time.strftime('%FT%TZ', time.gmtime())} {m}\n")


def make_config(mb):
    cfg = OmegaConf.load(BASE_CFG)
    cfg.train.output_dir = str(OUT)
    cfg.train.batch_size_per_gpu = mb
    cfg.optim.gradient_accumulation_steps = 1024 // (NGPU * mb)
    assert NGPU * mb * cfg.optim.gradient_accumulation_steps == 1024
    cfg.train.checkpointing = True
    cfg.train.checkpointing_full = True
    cfg.train.max_updates = FINAL + 1
    cfg.crops.global_crops_size = [384, 512]
    cfg.crops.local_crops_size = [112, 112]
    cfg.crops.global_local_crop_pairs_ratios = [0.5, 0.5]
    cfg.crops.gram_teacher_crops_size = [None, None]
    cfg.external_distill = OmegaConf.create(dict(enabled=False))
    if 'joint_teacher' in cfg:
        cfg.joint_teacher.enabled = False
    cfg.optim.lr = 1.0e-5
    cfg.optim.cooldown = OmegaConf.create(dict(enabled=True, start_iteration=FORK + 1, length=LENGTH, shape='linear',
                                               lr_final=None, momentum_final=None, wd_mode='continue', teacher_temp_mode='freeze'))
    cfg.checkpointing.period = PERIOD
    cfg.checkpointing.max_to_keep = None
    cfg.checkpointing.sharded = True
    cfg.checkpointing.save_final = True
    cfg.checkpointing.period_origin_iteration = FORK
    cfg.evaluation.eval_period_iterations = PERIOD
    OUT.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, OUT / 'arm_config.yaml')
    return cfg


def states():
    d = OUT / 'ckpt'
    return sorted(int(p.name) for p in d.iterdir() if p.name.isdigit()) if d.is_dir() else []


def complete(arm, final):
    d = WS / 'arms' / arm / 'ckpt'
    return d.is_dir() and (d / str(final)).is_dir()


def gpus_free():
    r = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True)
    free = [int(x) for x in r.stdout.split()]
    idx = {u: i for u, i in healthy_gpus()}
    use = [free[idx[u]] for u in GPU_LIST.split(',') if u in idx and idx[u] < len(free)]
    return len(use) == NGPU and min(use) >= MIN_FREE, free


def link_fork():
    dst = OUT / 'ckpt' / str(FORK)
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['cp', '-rl', str(SRC_STATE), str(dst)], check=True)       # NFS: hard links, no copy
    for f in SRC_STATE.iterdir():
        assert os.stat(f).st_ino == os.stat(dst / f.name).st_ino, f


def launch(attempt):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU_LIST, PYTHONPATH=str(WS / 'code'), PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MALLOC_ARENA_MAX='4',
               PYTORCH_ALLOC_CONF='expandable_segments:True', TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
    cmd = [PY, '-m', 'torch.distributed.run', '--nnodes=1', f'--nproc_per_node={NGPU}', '--master_addr=127.0.0.1', f'--master_port={PORT}',
           'dinov3/train/train.py', '--config-file', str(OUT / 'arm_config.yaml'), '--output-dir', str(OUT), '--seed', '0']
    if states() == [FORK]:
        cmd += ['--expected-start-iteration', str(FORK + 1)]
    logf = (OUT / f'attempt_{attempt}.log').open('a')
    p = subprocess.Popen(cmd, cwd=str(WS / 'code'), env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    return p, OUT / f'attempt_{attempt}.log'


def main():
    lock = open(WS / 'supervisor_zxr_HR2.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    st = json.loads(STATE.read_text()) if STATE.exists() else dict(mb=None, ngpu=None, attempts=0, failures=0)
    log(f'supervisor start state={st}')
    waiting_logged = False
    while True:
        if (WS / 'STOP_HR2').exists():
            log('STOP_HR2 present: exit'); return
        if complete(ARM, FINAL):
            log('complete'); return
        ready = complete('E4880_mt3_lw5weights', 21471) and complete('F4880_mt3_phis_w0p6', 21471)
        data_ok = all(Path(d).is_dir() and any(Path(d).iterdir()) for d in
                      ('/mnt/huawei_blm/DATA/15TB_from_20TB', '/mnt/huawei_blm/DATA/4TB', '/mnt/huawei_blm/DATA/webds_micro_100k_by_channel_patched_shuffle'))
        if not data_ok:      # NFS is not in fstab on purpose; after a reboot it has to be mounted by hand
            if not waiting_logged:
                log('waiting: /mnt/huawei_blm/DATA is not mounted'); waiting_logged = True
            time.sleep(120); continue
        choose_layout()      # GPU_LIST must hold the healthy UUIDs before gpus_free() looks at them (was a startup deadlock)
        ok, free = gpus_free()
        if ok and subprocess.run([PY, '-c', 'import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count() >= 4 else 1)'],
                                 capture_output=True).returncode != 0:
            ok, free = False, f'{free} (CUDA not usable, e.g. before the reboot)'
        if not (ready and ok):
            if not waiting_logged:
                log(f'waiting: E4880/F4880 complete={ready} free={free}'); waiting_logged = True
            time.sleep(120); continue
        waiting_logged = False
        if st.get('ngpu') is None or states() == [FORK] and st['attempts'] == 0:
            mb0 = choose_layout(); st['ngpu'] = NGPU
            st['mb'] = st['mb'] or mb0
        else:
            global_ngpu = st['ngpu']
            choose_layout()   # same healthy-GPU rule every restart (UUIDs, bad card excluded)
        make_config(st['mb'])
        link_fork()
        st['attempts'] += 1
        STATE.write_text(json.dumps(st))
        p, lf = launch(st['attempts'])
        log(f"started attempt {st['attempts']} pid={p.pid} mb={st['mb']} from {max(states())}")
        rc = p.wait()
        text = lf.read_text(errors='ignore')
        log(f"attempt {st['attempts']} exited rc={rc} states={states()}")
        if rc == 0 and complete(ARM, FINAL):
            log('complete'); return
        if rc in (-9, -15, 137, 143) or 'got signal: 15' in text or 'got signal: 9' in text:
            log('killed by a signal (user?): not restarting'); return
        if 'OutOfMemoryError' in text:
            if states() == [FORK] and st['mb'] > 16:
                st['mb'] //= 2; STATE.write_text(json.dumps(st))
                log(f"OOM before any save: micro-batch -> {st['mb']} (accumulation {1024 // (NGPU * st['mb'])})"); continue
            log('OOM after a save (or at mb 8): not restarting'); return
        st['failures'] += 1; STATE.write_text(json.dumps(st))
        if st['failures'] >= 3:
            log('3 failures: giving up'); return
        time.sleep(120)


if __name__ == '__main__':
    main()
