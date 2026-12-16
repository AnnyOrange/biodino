#!/usr/bin/env python3
"""Pull one consolidated 7B ld094 EMA teacher from suxin to the main building (user approved 2026-12-04).

Chunked, parallel and resumable: each chunk is fetched with dd over its own ssh connection, retried
until its size is right, then the chunks are concatenated and the SHA256 is compared with the export
receipt written on suxin. Nothing is placed at the final path unless the digest matches.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOST = "suxin-8H100-1"
REMOTE = "/data_2/suxin/biodino_eval_weights/7b_ld094_suxin_20261204"
LOCAL = Path("/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/7b_ld094_zxr_20261204/weights")
CHUNK_MIB = 256


def ssh(*command, **kw):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=20",
                           "-o", "ServerAliveCountMax=3", HOST, *command], **kw)


def fetch(remote, part, index, size):
    while not (part.is_file() and part.stat().st_size == size):
        with part.open("wb") as out:
            ssh(f"dd if={remote} bs=1M skip={index * CHUNK_MIB} count={CHUNK_MIB} iflag=fullblock status=none", stdout=out)
        if part.stat().st_size != size:
            time.sleep(15)
    return index


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", type=int)
    p.add_argument("--streams", type=int, default=16)
    a = p.parse_args()
    remote = f"{REMOTE}/{a.step}/teacher_checkpoint.pth"
    receipt = json.loads(ssh("cat", f"{REMOTE}/{a.step}/teacher_checkpoint.export.json", check=True,
                             capture_output=True, text=True).stdout)
    assert receipt["tensor_roundtrip_exact"]
    dest = LOCAL / str(a.step)
    final = dest / "teacher_checkpoint.pth"
    if final.is_file():
        print("already present", final)
        return
    parts = dest / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    total = receipt["bytes"]
    chunk = CHUNK_MIB * 2**20
    count = -(-total // chunk)
    sizes = [min(chunk, total - i * chunk) for i in range(count)]
    began = time.time()
    with ThreadPoolExecutor(a.streams) as pool:
        futures = [pool.submit(fetch, remote, parts / f"{i:05d}", i, s) for i, s in enumerate(sizes)]
        for n, f in enumerate(futures):
            f.result()
            if n % 8 == 0:
                done = sum((parts / f"{i:05d}").stat().st_size for i in range(count) if (parts / f"{i:05d}").is_file())
                print(f"{time.strftime('%F %T')} {done / 2**30:.1f}/{total / 2**30:.1f} GiB", flush=True)
    partial = dest / "teacher_checkpoint.partial"
    digest = hashlib.sha256()
    with partial.open("wb") as out:
        for i in range(count):
            data = (parts / f"{i:05d}").read_bytes()
            digest.update(data)
            out.write(data)
    if digest.hexdigest() != receipt["sha256"] or partial.stat().st_size != total:
        sys.exit(f"SHA256 mismatch for update {a.step}; parts kept in {parts}")
    partial.replace(final)
    receipt.update(pulled_from=f"{HOST}:{remote}", pulled_unix=time.time(), pull_seconds=round(time.time() - began))
    (dest / "teacher_checkpoint.export.json").write_text(json.dumps(receipt, indent=2) + "\n")
    for i in range(count):
        (parts / f"{i:05d}").unlink()
    parts.rmdir()
    print("verified", final, receipt["sha256"], flush=True)


if __name__ == "__main__":
    main()
