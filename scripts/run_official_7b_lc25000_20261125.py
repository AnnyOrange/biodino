#!/usr/bin/env python3
"""Regenerate the frozen LC25000 feature bank and run the shared grouped classifier."""
import argparse
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

import run_unified_paper_lc25000_grouped as grouped
from dinov3.eval.bio_frozen_eval.encoder import Dinov3CkptEncoder, extract_features
from dinov3.eval.bio_frozen_eval.retrieval_clustering import build_retrieval_dataset
from unified_paper_resident_retrieval_inputs import CanonicalImageIds, canonical_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--stage', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)

    canonical_out = grouped.OUT
    config = canonical_out / 'config.json'
    spec = next(m for m in json.loads(config.read_text())['models'] if m['model'] == args.model)
    model_out = canonical_out / 'results' / args.model
    result = model_out / 'global/lc25000/component_result.json'
    if result.is_file():
        return
    stage = args.stage
    stage_model = stage / 'results' / args.model
    bank = stage_model / 'retrieval_clustering/lc25000'
    bank.mkdir(parents=True, exist_ok=True)
    for link, target in ((stage / 'config.json', config), (stage_model / 'global', model_out / 'global')):
        if not link.exists():
            link.symlink_to(target)
        assert link.resolve() == target.resolve()

    features = bank / 'features.npz'
    receipt = bank / 'component_result.json'
    if not (features.is_file() and receipt.is_file()):
        manifest = json.loads((grouped.INPUT / 'lc25000_retrieval_manifest.json').read_text())
        root = os.environ.get('UNIFIED_PAPER_BENCHMARK_ROOT', '/mnt/huawei_deepcad/benchmark')
        dataset, _ = build_retrieval_dataset('lc25000', benchmark_root=root)
        assert len(dataset.samples) == len(manifest['records']) == 25000
        for (path, label), expected in zip(dataset.samples, manifest['records']):
            assert (canonical_path(path), label, grouped.sha(path)) == (
                expected['sample_id'], expected['label'], expected['image_sha256'],
            ), path
        encoder = Dinov3CkptEncoder(
            checkpoint=Path(spec['checkpoint']), train_config=Path(spec['train_config']), device='cuda:0',
            n_last_blocks=1, use_avgpool=True, autocast_dtype=torch.bfloat16,
            image_size=224, resize_size=256, channel_policy='auto',
        )
        encode = encoder.encode_images
        encoder.encode_images = lambda images: np.concatenate([encode(images[i:i + 16]) for i in range(0, len(images), 16)])
        pending = bank / 'features.pending.npz'
        extract_features(CanonicalImageIds(dataset), encoder, pending, 64, 2, True, args.model,
                         save_features=True, save_paths=True)
        pending.replace(features)
        del encoder, encode
        gc.collect()
        torch.cuda.empty_cache()
        grouped.save(receipt, dict(
            model=args.model, checkpoint=spec['checkpoint'], feature_cache=str(features),
            feature_sha256=grouped.sha(features), feature_readout='final CLS + patch mean', image_size=224, resize_size=256,
        ))
    grouped.OUT = stage
    sys.argv = [grouped.__file__, '--model', args.model]
    grouped.main()
    assert result.is_file()
    features.unlink()


if __name__ == '__main__':
    main()
