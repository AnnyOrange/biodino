#!/usr/bin/env python3
"""Verify resident FM-ID inputs and create root-specific admission proofs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path):
    return json.loads(path.read_text())


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def sha(path: Path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def signature(path: Path):
    stat = path.stat()
    return dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                ctime_ns=stat.st_ctime_ns, inode=stat.st_ino)


def verify_global_and_retrieval(source_validation: Path, benchmark_root: Path,
                                source_code_root: Path):
    global_summary = read(source_validation / 'global_resident_comparison.json')
    if len(global_summary) != 29:
        raise ValueError(f'Expected 29 global input proofs, got {len(global_summary)}')
    global_files = 0
    for dataset, summary in global_summary.items():
        if summary.get('status') != 'PASS' or not all(summary.get('matched', {}).values()):
            raise ValueError(f'Global input proof is not PASS: {dataset}')
        proof = read(Path(summary['resident_proof']))
        if (proof.get('dataset') != dataset or
                proof.get('membership_sha256') != summary['membership_sha256']):
            raise ValueError(f'Global input proof identity differs: {dataset}')
        fingerprints = proof['source_fingerprints']
        stats = proof['source_stats']
        if set(fingerprints) != set(stats):
            raise ValueError(f'Global input proof inventory differs: {dataset}')
        for name, expected in fingerprints.items():
            path = Path(name)
            if not (path.is_relative_to(benchmark_root) or
                    path.is_relative_to(source_code_root)):
                raise ValueError(f'Global input is outside the locked roots: {path}')
            if signature(path) != stats[name] and sha(path) != expected:
                raise ValueError(f'Global input bytes differ: {path}')
        global_files += len(fingerprints)

    retrieval = read(source_validation / 'retrieval_inputs_verified.json')
    if len(retrieval) != 7 or any(row.get('status') != 'PASS' for row in retrieval.values()):
        raise ValueError('All seven retrieval/clustering input proofs must be PASS')
    return dict(global_datasets=len(global_summary), global_files=global_files,
                retrieval_tasks=len(retrieval), retrieval_source_units={
                    name: row['verified_source_units'] for name, row in retrieval.items()})


def verify_segmentation(benchmark_root: Path, source_validation: Path):
    identities = read(source_validation / 'segmentation_input_identities.json')
    cache = read(source_validation / 'segmentation_source_hash_cache.json')
    checked = 0
    for name, entry in identities.items():
        payload = entry['payload']
        identity = hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if identity != entry['identity_sha256']:
            raise ValueError(f'Source identity record changed: {name}')
        for relative, expected in payload['source_sha256'].items():
            path = benchmark_root / 'segmentation' / relative
            current = signature(path)
            cached = cache.get(str(path), {})
            if all(cached.get(key) == value for key, value in current.items()):
                actual = cached.get('sha256')
            else:
                actual = sha(path)
            if actual != expected:
                raise ValueError(f'Segmentation source bytes differ: {path}')
            checked += 1
    expected_names = {
        'cellpose__formal-static-v1',
        'conic__official-baseline-fold0-nested-v1',
        'livecell__formal-static-v1',
        'monuseg__formal-static-v1',
        'multimodal_cellseg__neurips22-author-public52-v2',
        'tissuenet__formal-static-v1',
        'bbbc038__formal-static-v1',
        'pannuke__pannuke-fold1-train-fold2-val-fold3-test',
        'pannuke__pannuke-fold2-train-fold1-val-fold3-test',
        'pannuke__pannuke-fold3-train-fold2-val-fold1-test',
    }
    if set(identities) != expected_names:
        raise ValueError(f'Unexpected segmentation identity scope: {sorted(identities)}')
    return dict(protocols=len(identities), source_files=checked,
                identity_manifest_sha256=sha(source_validation / 'segmentation_input_identities.json'))


def prepare_bccd(root: Path, output_root: Path, benchmark_root: Path, source_proof: Path,
                 source_benchmark_root: Path):
    manifest_path = root / 'outputs/02_eval_inputs/formal_v4/bccd_native_manifest.json'
    manifest = read(manifest_path)
    source = read(source_proof)
    if source['manifest_sha256'] != sha(manifest_path) or source['n_records'] != len(manifest['records']):
        raise ValueError('Existing BCCD source proof does not match the locked manifest')
    from dinov3.eval.bio_detection.native import resolve_source_image

    fingerprints = {}
    stats = {}
    for record in manifest['records']:
        source_key = next(
            path for path in source['source_fingerprints']
            if Path(path).name == Path(record['path']).name)
        source_path = Path(source_key)
        relative = source_path.relative_to(source_benchmark_root)
        target = benchmark_root / relative
        actual = sha(target)
        if actual != source['source_fingerprints'][source_key]:
            raise ValueError(f'BCCD source bytes differ: {target}')
        resolved = resolve_source_image(record['path'])
        if resolved != target:
            raise ValueError(f'BCCD protocol path mismatch: {resolved} != {target}')
        fingerprints[str(target)] = actual
        stats[str(target)] = signature(target)
    proof = dict(manifest_sha256=sha(manifest_path), n_records=len(manifest['records']),
                 source_fingerprints=fingerprints, source_stats=stats)
    write(output_root / 'validation/ai_native_bccd_resident.json', proof)
    from unified_paper_resident_native_inputs import verify_resident_inputs
    verify_resident_inputs('bccd', manifest_path, manifest)
    return dict(records=len(fingerprints), manifest_sha256=proof['manifest_sha256'])


def prepare_bbbc038_proxy(root: Path, output_root: Path, benchmark_root: Path,
                          identities_path: Path):
    from dinov3.eval.bio_detection import center_probe

    benchmark = str(benchmark_root)
    manifests = {}
    files = set()
    for split in ('train', 'val', 'test'):
        images, masks = center_probe.get_bbbc038_paths(
            str(benchmark_root / 'segmentation/bbbc038/extracted'), split=split)
        rows = []
        for image, mask in zip(images, masks):
            rows.append(dict(
                sample_id=Path(image).stem,
                group_id=Path(image).stem,
                image_path=image.replace(benchmark, '/mnt/huawei_deepcad/benchmark', 1),
                mask_path=mask.replace(benchmark, '/mnt/huawei_deepcad/benchmark', 1),
            ))
            files.add(Path(image))
            files.update(path for path in Path(mask).glob('*') if path.is_file())
        manifests[split] = rows
    if {key: len(rows) for key, rows in manifests.items()} != dict(train=470, val=100, test=100):
        raise ValueError('Unexpected BBBC038 detection-proxy membership')

    source = read(identities_path)['bbbc038__formal-static-v1']['payload']['source_sha256']
    fingerprints = {}
    stats = {}
    for path in sorted(files):
        relative = path.relative_to(benchmark_root / 'segmentation').as_posix()
        actual = sha(path)
        if source.get(relative) != actual:
            raise ValueError(f'BBBC038 source bytes differ: {path}')
        fingerprints[str(path)] = actual
        stats[str(path)] = signature(path)
    membership = hashlib.sha256(json.dumps(manifests, sort_keys=True).encode()).hexdigest()
    proof = dict(membership_sha256=membership,
                 counts={key: len(rows) for key, rows in manifests.items()},
                 source_fingerprints=fingerprints, source_stats=stats)
    write(output_root / 'validation/ai_bbbc038_resident.json', proof)
    return dict(records=sum(map(len, manifests.values())), files=len(fingerprints),
                membership_sha256=membership)


def verify_bbbc038_official(root: Path, benchmark_root: Path, output_root: Path):
    from dinov3.eval.bio_segmentation.datasets.bbbc038_official import resolve_path

    manifest_path = root / 'outputs/02_eval_inputs/formal_v4/bbbc038_official_manifest.json'
    manifest = read(manifest_path)
    counts = {key: len(rows) for key, rows in manifest['splits'].items()}
    if counts != dict(train=670, stage1=65, stage2=106):
        raise ValueError(f'Unexpected BBBC038 official split counts: {counts}')
    for rows in manifest['splits'].values():
        for record in rows:
            for key in ('image', 'instances'):
                path = resolve_path(record[key])
                if sha(path) != record[f'{key}_sha256']:
                    raise ValueError(f'BBBC038 official source bytes differ: {path}')
    return dict(split_counts=counts, manifest_sha256=sha(manifest_path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--benchmark-root', type=Path, required=True)
    parser.add_argument('--source-validation-root', type=Path, required=True)
    parser.add_argument('--source-native-bccd-proof', type=Path, required=True)
    parser.add_argument('--source-benchmark-root', type=Path,
                        default=Path('/data_2/suxin/runs/scale_seed_fmid_single_20261104/benchmark'))
    args = parser.parse_args()
    root = ROOT.resolve()
    output_root = args.output_root.resolve()
    benchmark_root = args.benchmark_root.resolve()
    os.environ.update(
        UNIFIED_PAPER_BENCHMARK_ROOT=str(benchmark_root),
        UNIFIED_PAPER_CANONICAL_BENCHMARK_ROOT='/mnt/huawei_deepcad/benchmark',
        DINOV3_CODE_ROOT=str(root),
    )
    segmentation = verify_segmentation(benchmark_root, args.source_validation_root.resolve())
    global_retrieval = verify_global_and_retrieval(
        args.source_validation_root.resolve(), benchmark_root,
        args.source_validation_root.resolve().parents[3])
    bccd = prepare_bccd(root, output_root, benchmark_root,
                        args.source_native_bccd_proof.resolve(),
                        args.source_benchmark_root)
    identities_path = args.source_validation_root.resolve() / 'segmentation_input_identities.json'
    bbbc_proxy = prepare_bbbc038_proxy(root, output_root, benchmark_root, identities_path)
    bbbc_official = verify_bbbc038_official(root, benchmark_root, output_root)
    from unified_paper_ctc_runner import verify_resident_inputs
    verify_resident_inputs()
    report = dict(
        status='PASS', benchmark_root=str(benchmark_root),
        global_and_retrieval=global_retrieval,
        segmentation=segmentation, native_bccd=bccd,
        bbbc038_detection_proxy=bbbc_proxy,
        bbbc038_official=bbbc_official,
        ctc=dict(status='PASS',
                 proof_sha256=sha(output_root / 'validation/ai_ctc_inputs_complete.json')),
    )
    write(output_root / 'validation/input_preflight.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
