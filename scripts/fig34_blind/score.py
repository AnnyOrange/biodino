"""Offline scoring by the blinded experiment's custodian after all arms finish."""
import argparse
import hashlib
import json
from pathlib import Path


def score(root, predictions, selected_arms=None):
    key = json.loads((root/'private/key.json').read_text())
    raw = (root/'public/plan.json').read_bytes()
    spec = json.loads((predictions/'spec.json').read_text())
    if not hashlib.sha256(raw).hexdigest() == spec['plan_sha256'] == key['plan_sha256']:
        raise ValueError('Wrong test set')
    plan = json.loads(raw)
    labels, gold = key['labels'], key['gold']
    arms = [arm for arm in plan['arms'] if selected_arms is None or arm in selected_arms]
    expected = {(arm, name) for arm in arms for name in gold}
    rows = {}
    for path in predictions.glob('*.json'):
        if path.name == 'spec.json':
            continue
        row = json.loads(path.read_text())
        k = (row['arm'], row['query'])
        if k not in expected:
            continue
        if k in rows or row['label'] not in labels:
            raise ValueError('Invalid, extraneous or duplicate prediction')
        rows[k] = row
    if set(rows) != expected or list(predictions.glob('*.pending')):
        raise ValueError(f'Incomplete run ({len(rows)}/{len(expected)}). No scores released.')
    if len({r['model'] for r in rows.values()}) != 1:
        raise ValueError('Mixed models')
    results = {}
    for arm in arms:
        m = [[0]*len(labels) for _ in labels]
        for name, true in gold.items():
            pred = rows[arm, name]['label']
            m[labels.index(true)][labels.index(pred)] += 1
        recall = [r[i]/sum(r) for i, r in enumerate(m)]
        f1 = [2*r[i]/(sum(r)+sum(col[i] for col in m)) for i, r in enumerate(m)]
        results[arm] = dict(n=len(gold), balanced_accuracy=sum(recall)/len(labels),
                            macro_f1=sum(f1)/len(labels), confusion_true_by_pred=m)
    return dict(task=plan['task'], arms=arms, labels=labels, model=next(iter(rows.values()))['model'],
                primary='balanced_accuracy' if plan['task']=='blood' else 'macro_f1', results=results)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('bundle', type=Path)
    p.add_argument('predictions', type=Path)
    p.add_argument('--arms', nargs='+', default=None)
    a = p.parse_args()
    print(json.dumps(score(a.bundle, a.predictions, a.arms), indent=2))
