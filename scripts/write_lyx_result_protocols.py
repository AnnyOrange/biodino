#!/usr/bin/env python3
"""Label the lyx result archive without inferring protocols from folder names."""

from pathlib import Path


ROOT = Path('/data/xuzijing/result')
NOTES = {
    'fm_id_seed0': (
        'FM-ID single seed (seed 0), unified-paper queue. This is a partial '
        'archive; queue membership is not proof that every subtask completed. '
        'The retained audit also contains historical OOD entries, which must '
        'not be counted as FM-ID.'
    ),
    'rebalanced_fm_eval': (
        'Historical unified-paper evaluation of the 20TB L rebalanced model. '
        'The result tree mixes formal ID subtasks and separately named OOD or '
        'native extension subtasks. Read each result manifest before aggregation.'
    ),
    'residual_fm_eval': (
        'Historical unified-paper evaluation of the 20TB L residual model. '
        'The result tree mixes formal ID subtasks and separately named OOD or '
        'native extension subtasks. Read each result manifest before aggregation.'
    ),
    'selected29_historical': (
        'Historical selected29/screening evaluation. This is neither the '
        'complete FM-ID queue nor a complete V4-ID result. Use the campaign '
        'manifest and per-cell validation reports. Cells now reside under '
        '../domain/selected29_historical, '
        '../complement_bio5tb/selected29_historical, and '
        '../distill_lw5/selected29_historical; paths embedded in the original '
        'campaign manifest are historical.'
    ),
    'domain': (
        'Historical selected29/screening cells for the 20TB L domain-routing '
        'method. These cells are not a complete FM-ID evaluation. Consult '
        '../selected29_historical/campaign/campaign_manifest.json.'
    ),
    'complement_bio5tb': (
        'Historical selected29/screening cells for the 20TB L bio-complement '
        'method. These cells are not a complete FM-ID evaluation. Consult '
        '../selected29_historical/campaign/campaign_manifest.json.'
    ),
    'distill_lw5': (
        'Historical selected29/screening cells for the 20TB L late-distillation '
        'method. These cells are not a complete FM-ID evaluation. Consult '
        '../selected29_historical/campaign/campaign_manifest.json.'
    ),
    'monuseg_train30_val7': (
        'MoNuSeg train30/val7 evaluation, with official held-out test images. '
        'Individual cells record their exact split and formal-static-v1 '
        'settings; do not combine these scores with a different MoNuSeg split.'
    ),
    'v2_recovery': (
        'Historical 5TB L recovery evaluation. Multiple method variants and '
        'checkpoint points are present; each child retains its original '
        'manifest. Protocol equivalence to FM-ID has not been established.'
    ),
}


def main():
    for size in ('1tb', '5tb', '20tb'):
        for model in ('s+', 'b', 'l', 'h+'):
            model_dir = ROOT / size / model
            if not model_dir.is_dir():
                continue
            for method_dir in model_dir.iterdir():
                if not method_dir.is_dir():
                    continue
                note = NOTES.get(method_dir.name, (
                    'Historical evaluation archive. Exact protocol and '
                    'completion must be established from the retained source '
                    'manifest and per-task validation report; this folder '
                    'alone is not an FM-ID completion claim.'
                ))
                readme = method_dir / 'README.md'
                if not readme.exists() or method_dir.name in NOTES:
                    readme.write_text(
                        f'# {size.upper()} / {model} / {method_dir.name}\n\n'
                        f'Evaluation protocol: {note}\n'
                    )
    (ROOT / 'README.md').write_text(
        '# Evaluation results\n\n'
        'Organized by pretraining data size, model size, and method. '
        'Each method directory states its protocol or the limits of its '
        'provenance. `unclassified` retains historical material whose '
        'training scale or model cannot be established reliably. '
        'Checkpoints are stored separately in `/data/xuzijing/checkpoints`; '
        'test datasets are under `/data/xuzijing/benchmark`.\n'
    )


if __name__ == '__main__':
    main()
