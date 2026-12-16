#!/usr/bin/env python3
"""Launch the isolated H100 campaign after its input and checkpoint gates pass."""
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = 'suxin-8H100-1'
REPO = '/data_2/suxin/runs/fmid_multiseed_20261105/repo'
OUT = f'{REPO}/outputs/02_eval_runs/unified_paper'
SOURCE_OUT = f'{REPO}/outputs/02_eval_runs/fmid_multiseed_source_20261105'
CAMPAIGN = f'{REPO}/outputs/02_eval_runs/fmid_multiseed_20261105'
ACTIVE = '/data_2/suxin/output_checkpoints/training/runs/scale_seed_fmid_single_20261104/repo'
PY = '/data_2/suxin/eval_envs/hs6_protocol_v2/bin/python'
BENCHMARK = '/data_2/suxin/test-dataset'


def remote(script, timeout=300):
    return subprocess.run(['ssh', '-o', 'BatchMode=yes', HOST, 'bash', '-s'],
                          input=script, text=True, capture_output=True,
                          timeout=timeout, check=False)


def wait(message, seconds=60):
    print(f'{time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())} {message}', flush=True)
    time.sleep(seconds)


def file_count():
    result = remote(f"find {OUT}/prepared_inputs/bbbc038_official -type f -name '*.npy' ! -path '*/.rsync-partial/*' | wc -l")
    return int(result.stdout.strip()) if result.returncode == 0 else -1


def run_preflight():
    return remote(f'''set -e
cd {REPO}
export PYTHONPATH={REPO}:/data_2/suxin/benchmark_model
{PY} scripts/prepare_splus_b_fmid_resident_inputs_suxin_20261105.py \\
  --output-root {OUT} --benchmark-root {BENCHMARK} \\
  --source-validation-root {ACTIVE}/outputs/02_eval_runs/scale_seed_fmid_single_20261104/validation \\
  --source-native-bccd-proof {ACTIVE}/outputs/02_eval_runs/unified_paper/validation/ai_native_bccd_resident.json
''', timeout=7200)


def preflight_passes():
    result = remote(f'''{PY} -c "import json,pathlib; p=pathlib.Path({OUT!r})/'validation/input_preflight.json'; print(json.loads(p.read_text()).get('status') if p.exists() else 'MISSING')"''')
    return result.returncode == 0 and result.stdout.strip().splitlines()[-1] == 'PASS'


def code_hashes():
    spec = importlib.util.spec_from_file_location(
        'campaign_builder', ROOT / 'scripts/prepare_splus_b_fmid_multiseed_suxin_20261105.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hashes = module.code_hashes(ROOT)
    local = {str(Path(path).relative_to(ROOT)): value for path, value in hashes.items()}
    remote_paths = [f'{REPO}/{name}' for name in local]
    result = remote('sha256sum ' + ' '.join(remote_paths))
    if result.returncode:
        return False, result.stderr.strip()
    actual = {line.split(None, 1)[1].removeprefix(REPO + '/'): line.split()[0]
              for line in result.stdout.splitlines()}
    for name, expected in local.items():
        if actual.get(name) != expected:
            return False, f'code hash mismatch for {name}'
    return True, 'all test code hashes match'


def checkpoint_ready(model_name):
    source = Path('/mnt/liyixin22/20tb_splus_b_fmid_20261102/repo/outputs/02_eval_runs/unified_paper/config.json')
    models = {row['model']: row for row in json.loads(source.read_text())['models']}
    model_id = {'splus': 'biodino_20tb_splus_main_ck22935',
                'b': 'biodino_20tb_b_main_ck15127'}[model_name]
    filename = 'splus_22935.pth' if model_name == 'splus' else 'b_15127.pth'
    model = models[model_id]
    target = f'{REPO}/checkpoints/{filename}'
    size = remote(f"test -f {target} && stat -c %s {target}")
    if size.returncode or size.stdout.strip().splitlines()[-1] != str(model['checkpoint_bytes']):
        return False, f'{filename} transfer incomplete'
    digest = remote(f'sha256sum {target}')
    if digest.returncode or digest.stdout.split()[0] != model['checkpoint_sha256']:
        return False, f'{filename} SHA256 mismatch'
    yaml_name = filename.removesuffix('.pth') + '.yaml'
    config = remote(f'sha256sum {REPO}/checkpoints/{yaml_name}')
    if config.returncode or config.stdout.split()[0] != model['train_config_sha256']:
        return False, f'{yaml_name} SHA256 mismatch'
    return True, f'{model_name} checkpoint and config hashes match'


def source_audit(path):
    result = subprocess.run([sys.executable,
        str(ROOT / 'scripts/audit_splus_b_fmid_multiseed_sources_20261105.py'),
        '--output', str(path)], text=True, capture_output=True, timeout=1800, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    report = json.loads(path.read_text())
    blocked = sum(any(row[field] for field in ('result_exists', 'claim_exists', 'fm_claim_exists'))
                  for row in report.get('tasks', []))
    clear = len(report.get('tasks', [])) == 224 and blocked == 0
    return clear, len(report.get('tasks', [])), blocked


def start_campaign(audit_path, model_name, launch_watcher):
    sync = subprocess.run(['rsync', '-a', str(audit_path), f'{HOST}:{SOURCE_OUT}/source_audit.json'],
                          text=True, capture_output=True, timeout=300, check=False)
    if sync.returncode:
        raise RuntimeError(sync.stderr.strip())
    build = remote(f'''set -e
cd {REPO}
{PY} scripts/prepare_splus_b_fmid_multiseed_suxin_20261105.py \\
 --output-root {OUT} --campaign-root {CAMPAIGN} \\
 --checkpoint-dir {REPO}/checkpoints --source-out {SOURCE_OUT} \\
 --source-audit {SOURCE_OUT}/source_audit.json \\
 --shared-gpu-state-root {ACTIVE}/outputs/02_eval_runs/scale_seed_fmid_single_20261104 \\
 --benchmark-root {BENCHMARK} --host {HOST} --gpus 4,5,6,7 --models {model_name}
''', timeout=1800)
    if build.returncode:
        raise RuntimeError(f'Campaign build failed: {build.stderr.strip()}\n{build.stdout.strip()}')
    print(build.stdout.strip(), flush=True)
    if not launch_watcher:
        return
    launch = remote(f'''set -e
root={CAMPAIGN}
mkdir -p "$root/logs"
test ! -f "$root/launcher_started.json"
if pgrep -af '{REPO}/scripts/watch_splus_b_fmid_multiseed_suxin_20261105.py' >/dev/null; then exit 42; fi
nohup {PY} -u {REPO}/scripts/watch_splus_b_fmid_multiseed_suxin_20261105.py \\
 --ctc-campaign "$root/ctc" --cache-campaign "$root/cache" --main-campaign "$root/main" \\
 --host {HOST} --python {PY} --cache-slots-per-gpu 1 --main-slots-per-gpu 5 --loop \\
 >"$root/logs/watch.log" 2>&1 </dev/null &
pid=$!
printf '%s\\n' "$pid" > "$root/watcher.pid"
touch "$root/launcher_started.json"
printf 'watcher_pid=%s\\n' "$pid"
''')
    if launch.returncode:
        raise RuntimeError(f'Watcher launch failed: {launch.stderr.strip()}')
    print(launch.stdout.strip(), flush=True)


def main():
    audit_path = Path('/tmp/splus_b_fmid_multiseed_suxin_20261106_prelaunch_audit.json')
    while not preflight_passes():
        count = file_count()
        if count >= 841:
            wait(f'ID files ready ({count}/841); running full input preflight')
            result = run_preflight()
            if result.returncode:
                wait('input preflight did not pass: ' + (result.stderr.strip() or result.stdout.strip())[-1200:], 300)
                continue
            print(result.stdout.strip(), flush=True)
        else:
            wait(f'waiting for official BBBC038 inputs: {count}/841 files')
    launch_state = remote(f'test -f {CAMPAIGN}/launcher_started.json')
    launched = launch_state.returncode == 0
    if not launched:
        ok, detail = code_hashes()
        if not ok: raise RuntimeError(detail)
        while True:
            ready, detail = checkpoint_ready('splus')
            if ready: break
            wait(detail)
        clear, count, blocked = source_audit(audit_path)
        if not clear:
            raise RuntimeError(f'fresh source audit not clear: tasks={count} blocked={blocked}')
        wait(f'{detail}; source audit cleared {count} seed1-4 jobs')
        start_campaign(audit_path, 'splus', True)
        launched = True
    while True:
        ok, detail = code_hashes()
        if not ok: raise RuntimeError(detail)
        ready, detail = checkpoint_ready('b')
        if not ready:
            wait(detail)
            continue
        clear, count, blocked = source_audit(audit_path)
        if not clear:
            wait(f'fresh source audit not clear before B append: tasks={count} blocked={blocked}')
            continue
        wait(f'{detail}; source audit cleared {count} seed1-4 jobs; adding B to the live queues')
        start_campaign(audit_path, 'b', False)
        return


if __name__ == '__main__':
    main()
