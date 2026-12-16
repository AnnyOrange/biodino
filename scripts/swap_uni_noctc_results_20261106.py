#!/usr/bin/env python3
"""Swap the re-run UNI non-CTC results (LayerScale fix) into the canonical results tree.

1. Verify every staged file against the SHA256 manifest written on suxin (head weights *.pth and feature caches
   were deliberately not transferred; they stay on / were deleted from suxin).
2. Per family: rename canonical results/uni/<family> -> results/uni/legacy_layerscale_bug_20261106/<family>
   (kept, not deleted), then move the verified staged copy into place.
3. Record what was NOT re-run (film_age, nucls_qc, ood*, rsna_pneumonia, spheroid_lsfm, bone_age) so nobody
   mistakes those old UNI results for valid ones.
"""
import hashlib, json, subprocess, sys, time
from pathlib import Path

ROOT = Path('/mnt/huawei_deepcad/dinov3')
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
CAMP = ROOT / 'outputs/02_eval_runs/uni_layerscale_rerun_20261106'
STAGE = CAMP / 'results_stage'
UNI = OUT / 'results/uni'
LEGACY = UNI / 'legacy_layerscale_bug_20261106'
FAMILIES = ['bbbc038_official', 'detection_proxy', 'global', 'native_box', 'retrieval_clustering',
            'segmentation', 'segmentation_refit']
NOT_RERUN = ['film_age', 'nucls_qc', 'ood', 'ood_groupfix_v3', 'ood_inputfix_v2', 'rsna_pneumonia',
             'spheroid_lsfm', 'bone_age']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def main():
    families = sys.argv[1:] or FAMILIES  # swap in batches: python swap_uni_noctc_results_20261106.py global retrieval_clustering ...
    assert set(families) <= set(FAMILIES), families
    manifest = CAMP / 'uni_noctc_manifest.sha256'
    subprocess.run(['scp', '-q', 'suxin-8H100-1:/data_2/suxin/runs/fm_uni_layerscale_rerun_20261106/hd/dinov3/'
                    'outputs/02_eval_runs/unified_paper/results/uni_noctc_manifest.sha256', str(manifest)], check=True)
    entries = [e for e in (line.rstrip('\n').split('  ', 1) for line in manifest.open())
               if e[1].split('/')[1] in families]
    bad, missing = [], []
    for digest, rel in entries:
        p = STAGE / rel[2:]  # './family/...'
        if not p.is_file():
            missing.append(rel)
        elif sha(p) != digest:
            bad.append(rel)
    extra = [str(p.relative_to(STAGE)) for p in STAGE.rglob('*')
             if p.is_file() and not p.name.endswith('.log') and '.rsync-partial' not in p.parts
             and p.relative_to(STAGE).parts[0] in families
             and './' + str(p.relative_to(STAGE)) not in {r for _, r in entries}]
    print(json.dumps(dict(manifest_files=len(entries), missing=len(missing), mismatched=len(bad), extra_files=len(extra))))
    if missing or bad:
        print('NOT SWAPPING; first problems:', (missing + bad)[:5]); sys.exit(1)
    LEGACY.mkdir(parents=True, exist_ok=True)
    moved = []
    for family in families:
        old, new = UNI / family, STAGE / family
        if old.is_dir():
            old.rename(LEGACY / family)
        new.rename(old)
        moved.append(family)
    note_path = UNI / 'UNI_RERUN_NOTE_20261106.json'
    earlier = json.loads(note_path.read_text()).get('swapped_families', []) if note_path.exists() else []
    note = dict(time=time.time(), swapped_families=sorted(set(earlier) | set(moved)),
                legacy_dir=str(LEGACY),
                reason='UNI timm load dropped 48 LayerScale gammas; all pre-2026-11-06 UNI results are invalid',
                head_weights='not transferred (*.pth stay on suxin-8H100-1 under the rerun workspace)',
                still_from_broken_loader_not_rerun=[f for f in NOT_RERUN if (UNI / f).exists()],
                manifest=str(manifest))
    note_path.write_text(json.dumps(note, indent=2) + '\n')
    print(json.dumps(note, indent=2))


if __name__ == '__main__':
    main()
