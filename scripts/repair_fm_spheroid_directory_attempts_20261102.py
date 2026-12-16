"""Restore retries consumed by the FM checkpoint-directory hashing bug."""
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
models = {m['model'] for m in json.loads((OUT / 'config.json').read_text())['models'] if m['kind'] == 'fm'}
repaired = []
for model in sorted(models):
    key = f'{model}__spheroid_official__bundled0to4'
    result = OUT / 'results' / model / 'spheroid_lsfm' / 'component_result.json'
    attempt = OUT / 'states' / f'{key}_attempts.json'
    log = OUT / 'logs' / f'{key}.log'
    if result.exists() or not attempt.exists() or not log.exists():
        continue
    record = json.loads(attempt.read_text())
    if record.get('attempts', 0) == 0 or 'IsADirectoryError' not in log.read_text():
        continue
    repaired.append({'key': key, 'previous': record})
    record['attempts'] = 0
    record['retry_repair'] = '2026-11-02 FM directory hashing bug; result absent'
    temporary = attempt.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(attempt)

audit = OUT / 'audits' / 'fm_spheroid_directory_attempts_20261102.json'
audit.write_text(json.dumps({'time': datetime.now(timezone.utc).isoformat(), 'repaired': repaired}, indent=2) + '\n')
print(f'Restored {len(repaired)} FM Spheroid retry counters')
