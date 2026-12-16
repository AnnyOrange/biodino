#!/usr/bin/env python3
"""Run shell commands (one per line, '{gpu}' placeholder) with one job per GPU slot; skip lines whose SKIPIF path exists.
Line format:  <skip_if_exists_path> ||| <command>"""
import subprocess, sys, time
lines = [l.rstrip('\n') for l in open(sys.argv[1]) if l.strip()]
gpus = [int(x) for x in sys.argv[2].split(',')]
import os
jobs = []
for l in lines:
    skip, cmd = l.split('|||', 1)
    if skip.strip() and os.path.exists(skip.strip()):
        continue
    jobs.append(cmd.strip())
free = list(gpus); run = {}
print(f'{len(jobs)} jobs', flush=True)
while jobs or run:
    while jobs and free:
        g = free.pop(0); cmd = jobs.pop(0).replace('{gpu}', str(g))
        run[subprocess.Popen(cmd, shell=True)] = (g, cmd); print(time.strftime('%H:%M:%S'), 'start gpu', g, cmd[:160], flush=True)
    time.sleep(5)
    for p in list(run):
        if p.poll() is not None:
            g, cmd = run.pop(p); free.append(g); print(time.strftime('%H:%M:%S'), 'end rc', p.returncode, 'gpu', g, cmd[:120], flush=True)
