"""Make per-frame objects with independent raster IDs. Keep evaluation truth separate."""
import io, sys, zipfile, pickle, hashlib
from pathlib import Path
import numpy as np
import tifffile
from trackastra.data.wrfeat import WRFeatures
from trackastra.utils import normalize


def relabel(mask):
    ids, first = np.unique(mask, return_index=True)
    assert ids[0] == 0
    original = ids[1:][np.argsort(first[1:])]
    lut = np.zeros(int(ids[-1]) + 1, dtype=np.int32)
    lut[original] = np.arange(1, len(original) + 1)
    return lut[mask], original


def prepare(d, seq):
    dest = Path('objects') / f'{d}_{seq}'
    dest.parent.mkdir(exist_ok=True)
    assert not dest.with_suffix('.pkl').exists()
    frames, keys = [], []
    with open(f'data/{d}.zip','rb') as inp:
        sha = hashlib.file_digest(inp, 'sha256').hexdigest()
    assert sha == Path(f'expected/{d}.sha256').read_text().split()[0]
    with zipfile.ZipFile(f'data/{d}.zip') as z:
        paths = sorted(p for p in z.namelist() if p.startswith(f'{d}/{seq}/t') and p.endswith('.tif'))
        tracks = np.loadtxt(io.BytesIO(z.read(f'{d}/{seq}_GT/TRA/man_track.txt')), dtype=int, ndmin=2)
        for t, path in enumerate(paths):
            suffix = path.rsplit('/t', 1)[1]
            assert int(suffix[:-4]) == t
            img = tifffile.imread(io.BytesIO(z.read(path))).squeeze()
            mask = tifffile.imread(io.BytesIO(z.read(f'{d}/{seq}_GT/TRA/man_track{suffix}'))).squeeze()
            assert mask.shape == img.shape and img.ndim == 2
            mask, old = relabel(mask)
            f = WRFeatures.from_mask_img(mask[None], normalize(img)[None], t_start=t)
            assert np.array_equal(f.labels, np.arange(1, len(old)+1))
            assert f.features_stacked.shape == (len(old), 7) and np.isfinite(f.features_stacked).all()
            frames.append(f)
            keys.extend((t, k) for k in old)
    assert len(frames) >= 6
    expected = {(t, k) for k, a, b, _ in tracks for t in range(a,b+1)}
    assert set(keys) == expected, (len(keys),len(expected))
    np.savez(dest.with_suffix('.truth.npz'), tracks=tracks, keys=np.asarray(keys), archive_sha=sha)
    with dest.with_suffix('.tmp').open('wb') as fp:
        pickle.dump(frames, fp, protocol=5)
    dest.with_suffix('.tmp').replace(dest.with_suffix('.pkl'))
    print(d,seq,len(frames),len(keys),len(tracks),'validated')

if __name__ == '__main__':
    for dataset in sys.argv[1:]:
        for split in ('02','01'):
            prepare(dataset, split)
