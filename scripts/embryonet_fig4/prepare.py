"""Create paired single-embryo crops and manifests from the released labels."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import zipfile

import cv2
import numpy as np
from PIL import Image

from archives import Archive, WORK

SCRATCH = Path('/data_2/suxin/runs/embryonet_fig4_crops')
DOIS = {'medaka': (35, 34), 'stickleback': (32, 33)}
SOURCES = {
    'medaka': ('matvey_relabel_json', 'D2_json', 'D_json'),
    'stickleback': ('relabeled_json', 'D_json', 'Classified_result_1_json_corrected'),
}


def labels_for(package, species, split, classes):
    folders = SOURCES[species]
    if species == 'stickleback' and split == 'test':
        folders = ('relabeled_json',)
    selected, images = {}, {}
    last = defaultdict(int)
    pattern = re.compile(r'--LO(\d+)(?=--)' if species == 'medaka' else r'(?:^|_)T(\d+)(?=_|\.)')
    for info in package.infolist():
        name = info.filename
        if '__MACOSX' in name or info.is_dir():
            continue
        p = Path(name)
        folder = p.parent.name
        if p.suffix.lower() in {'.jpg', '.jpeg', '.tif', '.tiff', '.png'}:
            if folder.lower() not in {'images', 'image'}:
                continue
            key = str(p.parent.parent), p.stem
            match = pattern.search(p.name)
            if match:
                frame = int(match[1])
                if key not in images or p.suffix.lower() == '.jpg':
                    images[key] = (info, frame)
                last[key[0]] = max(last[key[0]], frame)
        elif p.suffix == '.json' and folder in folders:
            key = str(p.parent.parent), p.stem
            priority = folders.index(folder)
            if key not in selected or priority < selected[key][0]:
                selected[key] = (priority, info)
    counts = Counter()
    grouped = defaultdict(list)
    for key, (_, info) in selected.items():
        if key not in images:
            counts['missing_image'] += 1
            continue
        image, frame = images[key]
        doc = json.loads(package.read(info))
        for item in doc.get('detection_list', ()):
            name = str(item.get('className', '')).upper()
            if name not in classes or item.get('confidence') is False:
                counts['unscored_label'] += 1
                continue
            if 'id' not in item:
                counts['missing_id'] += 1
                continue
            box = [int(item[k]) for k in ('tlx', 'tly', 'brx', 'bry')]
            row = dict(label=classes.index(name), frame=frame, time=frame / last[key[0]],
                       group='/'.join(Path(key[0]).parts[1:]), embryo=str(item['id']),
                       source_image=image.filename, annotation=info.filename, box=box,
                       official_split=split, split=split)
            grouped[image.filename].append(row)
    return grouped, counts


def prepare(species, split, doi, classes):
    cache = SCRATCH / species / split
    cache.mkdir(parents=True, exist_ok=True)
    output = WORK / f'{species}_{split}.json'
    if output.exists():
        return json.loads(output.read_text())
    with Archive(doi) as archive, tarfile.open(fileobj=archive) as tar:
        archive.verify()
        member = next(m for m in tar if m.isfile() and m.name.endswith('.zip'))
        with zipfile.ZipFile(tar.extractfile(member)) as package:
            grouped, counts = labels_for(package, species, split, classes)
            print(species, split, 'candidate frames', len(grouped), 'exclusions', counts, flush=True)
            if not grouped:
                raise ValueError(f'No labeled frames for {species}/{split}')
            rows = []
            for index, key in enumerate(sorted(grouped, key=lambda key: package.getinfo(key).header_offset)):
                for row in grouped[key]:
                    sample = hashlib.sha256(f'{key}:{row["embryo"]}'.encode()).hexdigest()[:24]
                    row['sample_id'] = sample
                    row['crop_path'] = str(cache / f'{sample}.png')
                if all(Path(row['crop_path']).is_file() for row in grouped[key]):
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
                for row in grouped[key]:
                    x0, y0, x1, y1 = row['box']
                    h, w = image.shape[:2]
                    crop = image[max(0, y0):min(y1, h), max(0, x0):min(x1, w)]
                    if not crop.size:
                        counts['invalid_box'] += 1
                        continue
                    path = Path(row['crop_path'])
                    if not path.exists():
                        crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)
                        if not cv2.imwrite(str(path), crop, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                            raise IOError(path)
                    rows.append(row)
                if index % 3000 == 0:
                    print(species, split, index, len(grouped), flush=True)
    if len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError(f'Duplicate frame and embryo IDs in {species}/{split}')
    payload = dict(rows=rows, exclusions=counts, classes=classes)
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload))
    tmp.replace(output)
    return payload


def main():
    from sklearn.model_selection import GroupShuffleSplit
    parser = argparse.ArgumentParser()
    parser.add_argument('species', choices=DOIS)
    parser.add_argument('split', choices=['train', 'test', 'combine'])
    a = parser.parse_args()
    cv2.setNumThreads(1)
    classes = ['NORMAL', 'NODAL', 'BOOM'] + (['UNKNOWN'] if a.species == 'stickleback' else [])
    if a.split != 'combine':
        prepare(a.species, a.split, DOIS[a.species][a.split == 'test'], classes)
        return
    train, test = [json.loads((WORK / f'{a.species}_{split}.json').read_text())
                   for split in ('train', 'test')]
    rows = train['rows']
    groups = [r['group'] for r in rows]
    labels = np.asarray([r['label'] for r in rows])
    if {r['sample_id'] for r in rows} & {r['sample_id'] for r in test['rows']}:
        raise ValueError('Shared sample ID between official splits')
    if set(groups) & {r['group'] for r in test['rows']}:
        raise ValueError('Shared acquisition position between official splits')
    n = len(set(labels))
    for fit, val in GroupShuffleSplit(n_splits=128, test_size=.18, random_state=17).split(rows, labels, groups):
        if len(set(labels[fit])) == len(set(labels[val])) == n:
            break
    else:
        raise ValueError('No group split preserves training class coverage')
    for i in val:
        rows[i]['split'] = 'validation'
    output = dict(classes=classes, rows=rows + test['rows'],
                  exclusions={k: v['exclusions'] for k, v in [('train', train), ('test', test)]},
                  counts=dict(Counter(r['split'] for r in rows + test['rows'])))
    path = WORK / f'{a.species}_manifest.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(output))
    tmp.replace(path)
    print(a.species, output['counts'], flush=True)


if __name__ == '__main__':
    main()
