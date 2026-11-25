"""Check that a locally prepared EmbryoNet input matches ours before any training.

    python check_inputs.py --work $WORK                 # manifests + crops (default: both)
    python check_inputs.py --work $WORK manifests       # rows, labels, splits vs ../data/*.json.gz
    python check_inputs.py --work $WORK crops           # 54 reference crops vs ../reference/crop_reference_sha256.json
    python check_inputs.py --work $WORK --crops $CROPS remap
        # fallback only: write <work>/<species>_manifest.json = our shipped manifest with crop_path
        # pointing into $CROPS (use if `manifests` reports a split/label difference you cannot fix;
        # say so when you send results back)

`manifests` compares every row field except crop_path (which is host-specific), in order.
`crops` compares the decoded pixels (cv2.imread, BGR uint8); the PNG file SHA256 is reported too
but may differ with another libpng/zlib even when the pixels are identical.
Exit code 0 only if everything checked matches.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

SPECIES = ('medaka', 'stickleback')


def load(path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as f:
            return json.load(f)
    return json.loads(path.read_text())


def strip(row):
    return {k: v for k, v in row.items() if k != 'crop_path'}


def check_manifests(work):
    all_ok = True
    for s in SPECIES:
        ok = True
        ours = load(paths.SHIPPED_DATA / f'{s}_manifest.json.gz')
        mine_path = work / f'{s}_manifest.json'
        if not mine_path.exists():
            print(f'[{s}] MISSING {mine_path}')
            all_ok = False
            continue
        mine = load(mine_path)
        for key in ('classes', 'counts', 'label_counts', 'embryos', 'exclusions'):
            if mine.get(key) != ours.get(key):
                print(f'[{s}] {key} differs:\n  yours {mine.get(key)}\n  ours  {ours.get(key)}')
                ok = False
        a, b = mine['rows'], ours['rows']
        if len(a) != len(b):
            print(f'[{s}] row count {len(a)} vs ours {len(b)}')
            ok = False
        bad = [i for i, (x, y) in enumerate(zip(a, b)) if strip(x) != strip(y)]
        if bad:
            i = bad[0]
            diff = {k: (a[i].get(k), b[i].get(k)) for k in set(strip(a[i])) | set(strip(b[i]))
                    if a[i].get(k) != b[i].get(k)}
            print(f'[{s}] {len(bad)} rows differ; first index {i}: {diff}')
            ok = False
        missing = sum(not Path(r['crop_path']).is_file() for r in a)
        if missing:
            print(f'[{s}] {missing} crop files listed in your manifest do not exist')
            ok = False
        all_ok &= ok
        if ok:
            print(f'[{s}] manifest OK: {len(a)} rows, splits {mine["counts"]}')
    return all_ok


def check_crops(work):
    import cv2
    import numpy as np
    ref = json.loads((paths.SHIPPED_REFERENCE / 'crop_reference_sha256.json').read_text())
    where = {}
    for s in SPECIES:
        path = work / f'{s}_manifest.json'
        if path.exists():
            where.update({r['sample_id']: r['crop_path'] for r in load(path)['rows']})
    pixel_ok = file_ok = 0
    for r in ref['rows']:
        path = where.get(r['sample_id'])
        if path is None or not Path(path).is_file():
            print('MISSING', r['species'], r['split'], r['sample_id'])
            continue
        data = Path(path).read_bytes()
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        pix = hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest() if img is not None else None
        pixel_ok += pix == r['pixel_sha256_bgr_uint8']
        file_ok += hashlib.sha256(data).hexdigest() == r['file_sha256']
        if pix != r['pixel_sha256_bgr_uint8']:
            mean = float(img.mean()) if img is not None else None
            print('PIXEL MISMATCH', r['species'], r['split'], r['sample_id'], 'mean', mean,
                  'ours', round(r['pixel_mean'], 4), 'shape', None if img is None else img.shape)
    n = len(ref['rows'])
    print(f'crops: pixels identical {pixel_ok}/{n}; PNG bytes identical {file_ok}/{n} '
          f'(ours: cv2 {ref["computed_with"]["cv2"]}, yours: cv2 {cv2.__version__})')
    return pixel_ok == n


def remap(work, crops):
    for s in SPECIES:
        ours = load(paths.SHIPPED_DATA / f'{s}_manifest.json.gz')
        missing = 0
        for r in ours['rows']:
            r['crop_path'] = str(crops / s / r['official_split'] / f'{r["sample_id"]}.png')
            missing += not Path(r['crop_path']).is_file()
        if missing:
            raise SystemExit(f'{s}: {missing} crops missing under {crops / s}; run prepare_v2.py first')
        out = work / f'{s}_manifest.json'
        if out.exists():
            out.rename(out.with_name(out.name + '.own_prepare'))
        out.write_text(json.dumps(ours))
        print(f'[{s}] wrote {out} from the shipped manifest ({len(ours["rows"])} rows)')


def main():
    paths.apply_cli()
    p = argparse.ArgumentParser()
    p.add_argument('what', nargs='?', default='all', choices=['all', 'manifests', 'crops', 'remap'])
    a = p.parse_args()
    work = paths.work()
    if a.what == 'remap':
        remap(work, paths.crops())
        return
    ok = True
    if a.what in ('all', 'manifests'):
        ok &= check_manifests(work)
    if a.what in ('all', 'crops'):
        ok &= check_crops(work)
    print('ALL INPUT CHECKS PASSED' if ok else 'INPUT CHECK FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
