#!/usr/bin/env python3
"""Audit historical screening coverage against the distinct formal V4-ID scope."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


FAMILIES = ('classification', 'regression', 'retrieval', 'segmentation')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    protocol = json.loads(args.protocol.read_text())
    manifest = json.loads((campaign / 'campaign_manifest.json').read_text())
    formal = {
        family: set(protocol['tier_a'].get(family, []))
        | set(protocol['tier_b'].get(family, []))
        | set(protocol['union_extension'].get(family, []))
        for family in FAMILIES
    }
    formal['retrieval'] |= set(protocol['tier_a']['retrieval']) | set(protocol['tier_b']['retrieval'])
    by_point = defaultdict(lambda: defaultdict(Counter))
    datasets = defaultdict(set)
    invalid = []
    for task in manifest['tasks']:
        family, dataset, key = task['family'], task['dataset'], task['key']
        point = f"{task['arm']}/{task['checkpoint']}"
        datasets[family].add(dataset)
        row = by_point[point][family]
        row['screening_total'] += 1
        done = campaign / '_state/done' / f'{key}.json'
        failure = campaign / '_state/failures' / f'{key}.json'
        if done.exists():
            record = json.loads(done.read_text())
            valid = record.get('status') == 'VALID_COMPLETE'
            for relative, expected in record.get('result_files', {}).items():
                path = campaign / relative
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                    valid = False
                    invalid.append(key)
                    break
            if not record.get('result_files'):
                valid = False
                invalid.append(key)
            row['screening_valid' if valid else 'screening_invalid'] += 1
        elif failure.exists():
            row['screening_failed'] += 1
        else:
            row['screening_pending'] += 1
        if dataset in formal[family]:
            row['formal_dataset_overlap'] += 1
        else:
            row['screening_only_dataset'] += 1
    formal_execution_per_point = sum(len(items) for items in formal.values())
    dense_folds = sum(3 if dataset == 'pannuke' else 1
                      for dataset in formal['segmentation'])
    formal_seed0_jobs_per_point = (len(formal['classification']) + len(formal['regression'])
                                   + len(formal['retrieval']) + dense_folds * 2)
    points = sorted(by_point)
    report = {
        'protocol_id': protocol['protocol_id'],
        'historical_campaign': str(campaign),
        'historical_scope': 'screening45 E50/B16/seed0/last-epoch validation for segmentation',
        'formal_scope': 'V4-ID, including corrected Multimodal; protocol-specific splits and fitted outputs',
        'formal_execution_cells_per_checkpoint': formal_execution_per_point,
        'checkpoint_count': len(points),
        'formal_execution_cells_total': len(points) * formal_execution_per_point,
        'formal_seed0_jobs_per_checkpoint': formal_seed0_jobs_per_point,
        'formal_seed0_jobs_total': len(points) * formal_seed0_jobs_per_point,
        'dense_fold_count': dense_folds,
        'dense_budgets': [20, 50],
        'screening_valid_total': sum(v['screening_valid'] for families in by_point.values() for v in families.values()),
        'screening_failed_total': sum(v['screening_failed'] for families in by_point.values() for v in families.values()),
        'screening_invalid_keys': invalid,
        'formal_results_credited': 0,
        'credit_reason': 'Screening command and result provenance do not establish formal V4 split, prediction, and segmentation budget/selection contracts.',
        'datasets': {family: {
            'formal': sorted(formal[family]),
            'historical': sorted(datasets[family]),
            'formal_only': sorted(formal[family] - datasets[family]),
            'historical_only': sorted(datasets[family] - formal[family]),
        } for family in FAMILIES},
        'points': {point: {family: dict(counts) for family, counts in families.items()}
                   for point, families in sorted(by_point.items())},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in (
        'checkpoint_count', 'formal_execution_cells_per_checkpoint',
        'formal_execution_cells_total', 'screening_valid_total',
        'screening_failed_total', 'formal_results_credited')}))


if __name__ == '__main__':
    main()
