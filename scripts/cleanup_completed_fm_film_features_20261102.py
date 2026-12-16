"""Remove FM Film Age feature arrays after five validated fits are retained."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
models = {m['model'] for m in json.loads((OUT / 'config.json').read_text())['models'] if m['kind'] == 'fm'}
removed = []
for model in sorted(models):
    folder = OUT / 'results' / model / 'film_age'
    aggregate = folder / 'component_result.json'
    if not aggregate.is_file():
        continue
    payload = json.loads(aggregate.read_text())
    if payload.get('completed_seeds') != 5 or len(payload.get('seeds', [])) != 5:
        continue
    children = [folder / f'seed{seed}' / 'component_result.json' for seed in range(5)]
    if not all(path.is_file() and Path(json.loads(path.read_text())['prediction_path']).is_file()
               for path in children):
        continue
    if (OUT / 'locks' / f'{model}__film_age__fixed5.claimdir').exists():
        continue
    cache = folder / 'features.npy'
    if cache.is_file():
        removed.append({'model': model, 'path': str(cache), 'bytes': cache.stat().st_size,
                        'result_sha256': hashlib.sha256(aggregate.read_bytes()).hexdigest()})
        cache.unlink()

audit = OUT / 'audits' / 'completed_fm_film_feature_cleanup_20261102.json'
audit.write_text(json.dumps({'time': datetime.now(timezone.utc).isoformat(), 'removed': removed}, indent=2) + '\n')
print(f'Removed {len(removed)} completed FM Film Age feature arrays')
