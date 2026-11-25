"""Paper-convention manifests for EmbryoNet Fig. 4f/g (Capek et al., Nat Methods 2023).

Official train/test archives are kept unchanged (medaka 35/34, stickleback 32/33).

Medaka (paper Methods): the classification transition point is set to timepoint 1, so
the Unknown class is not used. Released `matvey_relabel_json` marks frames <=250 as
UNKNOWN and later frames NORMAL/NODAL; those UNKNOWN entries are mapped to the well's
treatment class (Normal/ -> NORMAL, Nodal/ -> NODAL). BOOM is kept as released.

Stickleback (standard EmbryoNet, Unknown before the transition): `relabeled_json` is the
reference. `D_json` and `Classified_result_1_json_corrected` mark (nearly) every frame
UNKNOWN, including late Nodal-treated embryos, i.e. unannotated defaults; from those
sources only BOOM is kept, UNKNOWN is masked. `relabeled_json_old` is an older version of
the same positions and is not used.

Time = frame number / number of files in the image folder (released C++ findAge()).
Detections with confidence == False are excluded and counted.

Handoff copy: identical to our prepare_v2.py except that the paths come from paths.py
(--data-root, --crops, --work or the EMBRYONET_* environment variables). Output:
<work>/<species>_{train,test}.json, <work>/<species>_manifest.json, crops <crops>/<species>/<split>/<sample_id>.png.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tarfile
import zipfile

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
paths.apply_cli()
from archives import Archive  # noqa: E402

V2 = paths.work()
SCRATCH = paths.crops()
DOIS = {'medaka': (35, 34), 'stickleback': (32, 33)}
CLASSES = {'medaka': ['NORMAL', 'NODAL', 'BOOM'],
           'stickleback': ['NORMAL', 'NODAL', 'BOOM', 'UNKNOWN']}
IMAGE_SUFFIX = {'.jpg', '.jpeg', '.tif', '.tiff', '.png'}


def folders_for(species, split):
    if species == 'medaka':
        return ('matvey_relabel_json',)
    if split == 'test':
        return ('relabeled_json',)
    return ('relabeled_json', 'D_json', 'Classified_result_1_json_corrected')


def position_key(position):
    """Date/experiment folder + XY/well, independent of the Normal/ Nodal/ prefix."""
    return '/'.join(Path(position).parts[-2:])


def label_for(species, folder, position, name):
    if species == 'medaka':
        if name == 'UNKNOWN':
            parts = Path(position).parts
            if 'Normal' in parts:
                return 'NORMAL', 'treatment_from_timepoint_1'
            if 'Nodal' in parts:
                return 'NODAL', 'treatment_from_timepoint_1'
            return None, 'unknown_without_treatment'
        return (name, 'released') if name in CLASSES[species] else (None, 'out_of_space')
    if folder != 'relabeled_json' and name != 'BOOM':
        return None, f'masked_{name.lower()}_{folder}'
    return (name, 'released') if name in CLASSES[species] else (None, 'out_of_space')


def labels_for(package, species, split):
    folders = folders_for(species, split)
    selected, images = {}, {}
    file_count = Counter()
    pattern = re.compile(r'--LO(\d+)(?=--)' if species == 'medaka' else r'(?:^|_)T(\d+)(?=_|\.)')
    for info in package.infolist():
        name = info.filename
        if '__MACOSX' in name or info.is_dir():
            continue
        p = Path(name)
        folder = p.parent.name
        if folder.lower() in {'images', 'image'}:
            file_count[str(p.parent.parent)] += 1
            if p.suffix.lower() not in IMAGE_SUFFIX:
                continue
            match = pattern.search(p.name)
            if match:
                key = str(p.parent.parent), p.stem
                if key not in images or p.suffix.lower() == '.jpg':
                    images[key] = (info, int(match[1]))
        elif p.suffix == '.json' and folder in folders:
            key = str(p.parent.parent), p.stem
            priority = folders.index(folder)
            if key not in selected or priority < selected[key][0]:
                selected[key] = (priority, info)
    counts = Counter()
    grouped = defaultdict(list)
    classes = CLASSES[species]
    for key, (_, info) in selected.items():
        if key not in images:
            counts['missing_image'] += 1
            continue
        image, frame = images[key]
        folder = Path(info.filename).parent.name
        doc = json.loads(package.read(info))
        for item in doc.get('detection_list', ()):
            name = str(item.get('className', '')).upper()
            if item.get('confidence') is False:
                counts[f'confidence_false_{name.lower()}'] += 1
                continue
            label, how = label_for(species, folder, key[0], name)
            if label is None:
                counts[how] += 1
                continue
            if 'id' not in item:
                counts['missing_id'] += 1
                continue
            counts[f'used_{how}_{folder}'] += 1
            grouped[image.filename].append(dict(
                label=classes.index(label), label_name=label, label_rule=how,
                released_class=name, frame=frame, time=frame / file_count[key[0]],
                time_denominator=file_count[key[0]], group=position_key(key[0]),
                position=str(key[0]), embryo=str(item['id']), source_image=image.filename,
                annotation=info.filename, box=[int(item[k]) for k in ('tlx', 'tly', 'brx', 'bry')],
                official_split=split, split=split))
    return grouped, counts


def prepare(species, split):
    doi = DOIS[species][split == 'test']
    output = V2 / f'{species}_{split}.json'
    if output.exists():
        return json.loads(output.read_text())
    cache = SCRATCH / species / split
    cache.mkdir(parents=True, exist_ok=True)
    with Archive(doi) as archive, tarfile.open(fileobj=archive) as tar:
        member = next(m for m in tar if m.isfile() and m.name.endswith('.zip'))
        with zipfile.ZipFile(tar.extractfile(member)) as package:
            grouped, counts = labels_for(package, species, split)
            print(species, split, 'frames', len(grouped), dict(counts), flush=True)
            rows = []
            keys = sorted(grouped, key=lambda k: package.getinfo(k).header_offset)
            for index, key in enumerate(keys):
                for row in grouped[key]:
                    row['sample_id'] = hashlib.sha256(f'{key}:{row["embryo"]}'.encode()).hexdigest()[:24]
                    row['crop_path'] = str(cache / f'{row["sample_id"]}.png')
                if all(Path(r['crop_path']).is_file() for r in grouped[key]):
                    rows.extend(grouped[key])
                    continue
                try:
                    data = package.read(key)
                    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
                    if image is None:
                        with Image.open(io.BytesIO(data)) as source:
                            image = np.asarray(source.convert('RGB'))[:, :, ::-1].copy()
                except (OSError, ValueError, cv2.error, zipfile.BadZipFile) as exc:
                    counts['unreadable_image'] += len(grouped[key])
                    print('UNREADABLE', key, repr(exc), flush=True)
                    continue
                h, w = image.shape[:2]
                for row in grouped[key]:
                    x0, y0, x1, y1 = row['box']
                    crop = image[max(0, y0):min(y1, h), max(0, x0):min(x1, w)]
                    if not crop.size:
                        counts['invalid_box'] += 1
                        continue
                    path = Path(row['crop_path'])
                    if not path.exists():
                        crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)
                        tmp = path.with_suffix('.tmp.png')
                        if not cv2.imwrite(str(tmp), crop, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                            raise IOError(path)
                        tmp.replace(path)
                    rows.append(row)
                if index % 3000 == 0:
                    print(species, split, index, len(keys), flush=True)
    if len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError(f'Duplicate frame and embryo IDs in {species}/{split}')
    payload = dict(rows=rows, exclusions=dict(counts), classes=CLASSES[species])
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload))
    tmp.replace(output)
    return payload


def combine(species):
    from sklearn.model_selection import GroupShuffleSplit
    train, test = [json.loads((V2 / f'{species}_{s}.json').read_text()) for s in ('train', 'test')]
    rows = train['rows']
    if {r['sample_id'] for r in rows} & {r['sample_id'] for r in test['rows']}:
        raise ValueError('Shared sample ID between official splits')
    shared = {r['group'] for r in rows} & {r['group'] for r in test['rows']}
    if shared:
        raise ValueError(f'Shared acquisition position between official splits: {sorted(shared)[:5]}')
    if {r['source_image'].split('/', 1)[1] for r in rows} & {r['source_image'].split('/', 1)[1] for r in test['rows']}:
        raise ValueError('Shared source image path between official splits')
    groups = [r['group'] for r in rows]
    labels = np.asarray([r['label'] for r in rows])
    n = len(set(labels))
    for fit, val in GroupShuffleSplit(n_splits=128, test_size=.18, random_state=17).split(rows, labels, groups):
        if len(set(labels[fit])) == len(set(labels[val])) == n:
            break
    else:
        raise ValueError('No group split preserves training class coverage')
    for i in val:
        rows[i]['split'] = 'validation'
    out = dict(classes=CLASSES[species], rows=rows + test['rows'],
               exclusions=dict(train=train['exclusions'], test=test['exclusions']),
               counts=dict(Counter(r['split'] for r in rows + test['rows'])),
               label_counts={s: dict(Counter(r['label_name'] for r in rows + test['rows'] if r['split'] == s))
                             for s in ('train', 'validation', 'test')},
               embryos={s: len({(r['group'], r['embryo']) for r in rows + test['rows'] if r['split'] == s})
                        for s in ('train', 'validation', 'test')})
    path = V2 / f'{species}_manifest.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(out))
    tmp.replace(path)
    print(species, out['counts'], out['label_counts'], out['embryos'], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('species', choices=DOIS)
    parser.add_argument('split', choices=['train', 'test', 'combine'])
    a = parser.parse_args()
    cv2.setNumThreads(1)
    V2.mkdir(parents=True, exist_ok=True)
    if a.split == 'combine':
        combine(a.species)
    else:
        prepare(a.species, a.split)


if __name__ == '__main__':
    main()
