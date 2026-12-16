#!/usr/bin/env python3
"""Remove OpenPath/PCam diagnostic features after its retained result is safe."""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
DIRECTORY = OUT / 'diagnostics/openpath_pcam_pretraining_overlap'
RESULT = DIRECTORY / 'component_result.json'
CLAIM = OUT / 'locks/openpath__pcam__pretraining_overlap_diagnostic.claimdir'


def main():
    while not RESULT.is_file() or CLAIM.exists():
        time.sleep(60)
    row = json.loads(RESULT.read_text())
    assert row['model'] == 'openpath' and row['dataset'] == 'pcam'
    assert row['result_scope'] == 'pipeline_diagnostic_only'
    assert row['pretraining_test_overlap'] and not row['independent_generalization']
    prediction = Path(row['prediction_path'])
    manifest = Path(row['sample_manifest'])
    assert prediction.is_file() and manifest.is_file()
    members = json.loads(manifest.read_text())
    with np.load(prediction, allow_pickle=False) as data:
        assert len(data['sample_id']) == len(members['test']) > 0
    removed = []
    for name in ('train_features.npz', 'test_features.npz'):
        path = DIRECTORY / name
        if path.is_file():
            removed.append({'path': str(path), 'bytes': path.stat().st_size})
            path.unlink()
    audit = {'result': str(RESULT), 'prediction': str(prediction),
             'manifest': str(manifest), 'removed': removed, 'time': time.time()}
    (DIRECTORY / 'cache_cleanup.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
