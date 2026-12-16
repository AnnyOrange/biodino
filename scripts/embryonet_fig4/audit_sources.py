"""Audit archive provenance, scoring coverage and medaka label versions."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import tarfile
import zipfile

import numpy as np

from archives import Archive, WORK

OUT = WORK / 'results' / 'protocol_audit'
DS = {'medaka': {'train': 35, 'test': 34}, 'stickleback': {'train': 32, 'test': 33}}


def save(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit():
    OUT.mkdir(exist_ok=True)
    coverage, provenance, review, errors = [], [], [], []
    for species, dois in DS.items():
        manifest = json.loads((WORK / f'{species}_manifest.json').read_text())
        classes = manifest['classes']
        all_rows = manifest['rows']
        test = [r for r in all_rows if r['split'] == 'test']
        with np.load(WORK / 'results' / species / 'official/predictions.npz') as predictions:
            assert predictions['sample_id'].tolist() == [r['sample_id'] for r in test]
            compare = dict(zip(predictions['sample_id'].tolist(), predictions['probability'].argmax(1).tolist()))
        print(species, 'split positions / source paths')
        keys = {}
        for split in ('train', 'validation', 'test'):
            rows = [r for r in all_rows if r['split'] == split]
            keys[split] = ({r['group'] for r in rows}, {r['source_image'].split('/', 1)[1] for r in rows})
        for x, y in (('train', 'test'), ('validation', 'test'), ('train', 'validation')):
            print(x, y, [len(a & b) for a, b in zip(keys[x], keys[y])], flush=True)
        for split, doi in dois.items():
            rows = [r for r in all_rows if ('test' if r['split'] == 'test' else 'train') == split]
            by_group = defaultdict(list)
            for row in rows:
                assert row['official_split'] == split
                by_group[row['group']].append(row)
                provenance.append(dict(species=species, doi=f'10.48606/{doi}', official_split=split,
                    split=row['split'], position=row['group'], embryo=row['embryo'], frame=row['frame'],
                    sample_id=row['sample_id'], time=row['time'], image=row['source_image'],
                    annotation=row['annotation'], label=classes[row['label']]))
            with Archive(doi) as a, tarfile.open(fileobj=a) as tar:
                member = next(m for m in tar if m.isfile() and m.name.endswith('.zip'))
                with zipfile.ZipFile(tar.extractfile(member)) as pack:
                    names = set(pack.namelist())
                    assert all(r['source_image'] in names and r['annotation'] in names for r in rows)
                    if split != 'test':
                        continue
                    image_names, labels = defaultdict(set), defaultdict(Counter)
                    for name in names:
                        p = Path(name)
                        if '__MACOSX' in name:
                            continue
                        group = '/'.join(p.parts[1:-2])
                        if p.parent.name.lower() in ('images', 'image') and p.suffix.lower() in ('.jpg','.tif','.tiff','.jpeg','.png'):
                            image_names[group].add(p.stem)
                        if p.suffix == '.json':
                            labels[group][p.parent.name] += 1
                    for group, images in sorted(image_names.items()):
                        chosen = by_group[group]
                        coverage.append(dict(species=species, doi=doi, position=group, source_frames=len(images),
                            scored_source_frames=len({r['source_image'] for r in chosen}),
                            scored_crops=len(chosen), scored_tracks=len({r['embryo'] for r in chosen}),
                            annotation_folders=json.dumps(dict(sorted(labels[group].items()))),
                            reason='eligible released reference available' if chosen else
                            'no eligible reference selected by the current label policy'))
                    if species != 'medaka':
                        continue
                    cache = {}
                    for r in test:
                        p = Path(r['annotation'])
                        if p not in cache:
                            both = {}
                            for folder in ('D2_json', 'D_json', 'matvey_relabel_json'):
                                label_path = str(p.parent.parent / folder / p.name)
                                if label_path in names:
                                    doc = json.loads(pack.read(label_path))
                                    both[folder] = (label_path, {str(e['id']): e for e in doc['detection_list']})
                            cache[p] = both
                        both = cache[p]
                        new = both['matvey_relabel_json'][1][r['embryo']]
                        old, old_path = {}, ''
                        for folder in ('D2_json', 'D_json'):
                            if folder in both and r['embryo'] in both[folder][1]:
                                old_path, lookup = both[folder]
                                old = lookup[r['embryo']]
                                break
                        actual = classes[r['label']]
                        assert actual == new['className']
                        assert r['box'] == [new[k] for k in ('tlx', 'tly', 'brx', 'bry')]
                        prediction = classes[compare[r['sample_id']]]
                        review.append(dict(sample_id=r['sample_id'], position=r['group'], embryo=r['embryo'],
                            frame=r['frame'], time=r['time'], original_path=old_path,
                            original_name=old.get('className'), original_id=old.get('classId'),
                            original_prob=json.dumps(old.get('prob')), relabel_path=r['annotation'],
                            relabel_name=new['className'], relabel_id=new.get('classId'),
                            relabel_prob=json.dumps(new.get('prob')), scored_label=actual, official_prediction=prediction))
                    bins = Counter((r['scored_label'],r['official_prediction'],r['position'],r['embryo'],
                                    min(9, int(float(r['time'])*10))) for r in review)
                    for (c,p,g,e,t), n in sorted(bins.items()):
                        errors.append(dict(truth=c, prediction=p, position=g, embryo=e, relative_time_decile=t, count=n))
    save('sample_provenance.csv', provenance)
    save('test_coverage.csv', coverage)
    save('medaka_label_versions.csv', review)
    save('medaka_errors_by_track_time.csv', errors)
    print('medaka className crosswalk', dict(Counter((r['original_name'],r['relabel_name']) for r in review)))
    for s in DS:
        v=[r for r in coverage if r['species']==s]
        print(s, 'positions',len(v),'scored',sum(bool(r['scored_crops']) for r in v),
              'source frames',sum(r['source_frames'] for r in v),'scored frames',sum(r['scored_source_frames'] for r in v))


if __name__ == '__main__':
    audit()
