#!/usr/bin/env python3
"""Release individual official 7B evaluation jobs once their frozen input manifests verify."""
import argparse
import hashlib
import json
from pathlib import Path

from unified_ood_task_protocol import OUT, ROOT, TASKS, admit


CAMPAIGN = ROOT / 'outputs/02_eval_runs/official_7b_missing_20261125'
BENCHMARK = Path('/mnt/huawei_deepcad/benchmark')
MODEL = 'dinov3_official_7b_fp8off_ck0'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_nucls():
    config_file = OUT / 'nucls_native_config.json'
    config = json.loads(config_file.read_text())
    manifest_file = Path(config['manifest'])
    proof = json.loads((CAMPAIGN / 'ai_native_nucls_qc_canonical.json').read_text())
    assert digest(config_file) == proof['config_sha256']
    assert digest(manifest_file) == proof['manifest_sha256'] == config['manifest_sha256']
    records = json.loads(manifest_file.read_text())['records']
    assert len(records) == proof['n_records'] == 1744
    files = proof['canonical_files']
    assert set(files) == {str(Path(row['path']).relative_to(BENCHMARK)) for row in records}
    for path, expected in files.items():
        assert digest(BENCHMARK / path) == expected, path
    return 'NUCLS_INPUTS_READY.json', dict(n_records=len(records), manifest_sha256=proof['manifest_sha256'])


def verify_ood(task):
    evidence = admit(task, MODEL)
    if task in ('rsna_bone_age_test', 'rsna_pneumonia_detection', 'bbbc041_detection'):
        data = json.loads(Path(evidence['manifest']).read_text())
        missing = [row['path'] for row in data['records'] if not Path(row['path']).is_file()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} missing source images, e.g. {missing[0]}')
        evidence['source_paths_present'] = len(data['records'])
    return f'{task}.ready.json', evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks', nargs='+', choices=('nucls', *TASKS))
    args = parser.parse_args()
    failed = False
    for task in args.tasks:
        try:
            filename, evidence = verify_nucls() if task == 'nucls' else verify_ood(task)
        except (OSError, AssertionError, RuntimeError, ValueError) as error:
            print(f'{task} waiting for inputs: {type(error).__name__}: {error}', flush=True)
            failed = True
            continue
        marker = CAMPAIGN / filename
        temporary = marker.with_suffix('.tmp')
        temporary.write_text(json.dumps(evidence, indent=2) + '\n')
        temporary.replace(marker)
        print(f'{task} inputs ready', flush=True)
    return failed


if __name__ == '__main__':
    raise SystemExit(main())
