#!/usr/bin/env python3
"""Verify and merge completed same-protocol suxin results into the Main11 table."""
import argparse
import csv
import fcntl
import io
import json
import math
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = Path('outputs/02_eval_runs/main11_external_gaps_20261130')
LOCAL = ROOT / CAMPAIGN
REMOTE = 'suxin-8H100-1:/data_2/suxin/runs/fm_uni_layerscale_rerun_20261106/hd/dinov3' / CAMPAIGN
MODELS = ('chief', 'musk', 'uni', 'virchow', 'gpfm', 'deepcellmorpho', 'dinov3_official_7b_fp8off_ck0')
DETECTION = ('bbbc041', 'bbox_ap_50_95', 'unified-native-box-primary-last-v1',
             '65da709d0711119eb94527fe92e8ebc107a1ae9910696550d6fe4e42c99b250f')
BONE = ('xray_bone', 'mae', 'rsna-bone-age-official-validation-ridge-v1',
        '2d2142a38622e1b21672784c22112ad3c566dd690fad91532040649a5d6dce5b')


def read_json(path):
    return json.loads(path.read_text())


def verified_rows():
    for model in MODELS:
        for definition, subdir in ((DETECTION, 'native_box/bbbc041/seed0'), (BONE, 'bone_age')):
            path = LOCAL / 'results' / model / subdir / 'component_result.json'
            if not path.is_file():
                continue
            dataset, metric, protocol, sha = definition
            result = read_json(path)
            identity = tuple(result[k] for k in ('model', 'dataset', 'protocol', 'manifest_sha256'))
            if identity != (model, dataset, protocol, sha):
                raise ValueError(f'Unexpected result identity in {path}: {identity}')
            if dataset == 'bbbc041':
                if result['seed'] != 0 or result['fold'] != 'fixed' or result['epochs'] != 10:
                    raise ValueError(f'Unexpected detector fitting recipe in {path}')
                if result['metrics']['evaluated_images'] != 120:
                    raise ValueError(f'Unexpected detector test image count in {path}')
            elif (result['n_train'], result['n_test'], result['evaluation_cohort'], result['solver_precision']) != (
                    12611, 1425, 'official_validation', 'float64'):
                raise ValueError(f'Unexpected bone age cohort or solver in {path}')
            value = float(result['metrics'][metric])
            if not math.isfinite(value) or value < 0 or (dataset == 'bbbc041' and value > 1):
                raise ValueError(f'Invalid score in {path}: {value}')
            fold = 'fixed' if dataset == 'bbbc041' else 'official_validation'
            yield [model, dataset, fold, 0, metric, value, protocol, sha, str(path)]


def sync():
    subprocess.run(['rsync', '-rt', '--timeout=45', '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=8',
                    '--include=/status.json', '--include=/SCHEDULER_FINISHED.json',
                    '--include=/results/', '--include=/results/**/',
                    '--include=component_result.json', '--exclude=*',
                    f'{REMOTE}/', f'{LOCAL}/'], cwd='/', check=True)
    rows = list(verified_rows())
    scores = LOCAL / 'verified_scores.csv'
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer)
    writer.writerow(['model', 'dataset', 'fold', 'seed', 'metric', 'value', 'protocol', 'manifest_sha256', 'source'])
    writer.writerows(rows)
    csv_text = buffer.getvalue()
    marker = LOCAL / 'merged_scores.csv'
    if rows and (not marker.is_file() or marker.read_bytes() != csv_text.encode()):
        tmp = scores.with_suffix('.tmp')
        tmp.write_bytes(csv_text.encode())
        tmp.replace(scores)
        subprocess.run([sys.executable, str(ROOT / 'scripts/build_main11_biodino7b_csv_20261127.py')], check=True)
        tmp.write_bytes(csv_text.encode())
        tmp.replace(marker)
        print(f'Merged {len(rows)}/{2 * len(MODELS)} external scores', flush=True)
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / 'pull.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                complete = sync()
            except subprocess.CalledProcessError as error:
                if args.once:
                    raise
                print(error, flush=True)
            else:
                if complete == 2 * len(MODELS):
                    return
                terminal = LOCAL / 'SCHEDULER_FINISHED.json'
                if terminal.is_file():
                    raise RuntimeError(f'{complete} verified scores, scheduler finished with {read_json(terminal)}')
                if args.once:
                    return
            time.sleep(60)


if __name__ == '__main__':
    main()
