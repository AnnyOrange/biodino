"""Trusted side only. Prepare two classification pilots from the project splits."""
import argparse
import hashlib
import io
import json
import math
import random
import secrets
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
QPI = ROOT.parent / 'xuzijing/data/fig4_ood_20261113/MorphoGenie/QPI/ProcessedDatasets'
LABELS = {
    'blood': ['basophil', 'eosinophil', 'erythroblast', 'immature granulocyte',
              'lymphocyte', 'monocyte', 'neutrophil', 'platelet'],
    'qpi': ['H1975', 'H2170', 'H526'],
}


def load(task):
    if task == 'blood':
        path = ROOT.parent / 'benchmark/Classification/MedMNIST/bloodmnist.npz'
        with np.load(path, allow_pickle=False) as z:
            for split in ('train', 'test'):
                for i, (x, y) in enumerate(zip(z[split+'_images'], z[split+'_labels'].ravel(), strict=True)):
                    yield split, i, int(y), Image.fromarray(x)
    else:
        meta = json.loads((ROOT / 'outputs/00_reports/fig4/qpi/scores/LC_split.json').read_text())
        for split in ('train', 'test'):
            for i, rel in enumerate(meta[split+'_paths']):
                with Image.open(QPI / rel) as im:
                    yield split, i, LABELS[task].index(rel.split('/')[2]), im.convert('L')


def clean(im):
    return Image.frombytes(im.mode, im.size, im.tobytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pack(images, size):
    # References have constant tile size across budgets. Pad only the last row.
    cols = min(len(images), 768 // size)
    rows = math.ceil(len(images) / cols)
    canvas = Image.new(images[0].mode, (cols*size, rows*size))
    for i, im in enumerate(images):
        canvas.paste(im, (i % cols * size, i // cols * size))
    return canvas


def prepare(task, out, per_class, shots, seed, support_seed=None):
    support_seed = seed if support_seed is None else support_seed
    rng = random.Random(seed)
    labels = LABELS[task]
    tile = 28 if task == 'blood' else 96
    train = [[] for _ in labels]
    test = [[] for _ in labels]
    train_pixels, seen, excluded = set(), set(), []
    for split, index, y, im in load(task):
        sample = clean(im.resize((tile, tile), Image.Resampling.LANCZOS))
        h = digest(sample.tobytes())
        if split == 'train':
            train_pixels.add(h)
            train[y].append((index, sample))
        elif h in train_pixels or h in seen:
            excluded.append([index, 'train overlap' if h in train_pixels else 'test repeat'])
        else:
            seen.add(h)
            test[y].append((index, sample))
    if min(map(len, train)) < max(shots) or min(map(len, test)) < max(1, per_class):
        raise ValueError('Insufficient examples in at least one class')
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    public = out / 'public'
    public.mkdir()
    private = out / 'private'
    private.mkdir(mode=0o700)
    hashes = {}

    def save(im):
        buf = io.BytesIO()
        clean(im).save(buf, format='PNG')
        name = secrets.token_hex(12) + '.png'
        (public / name).write_bytes(buf.getvalue())
        hashes[name] = digest(buf.getvalue())
        return name

    # Preserve the pilot's RNG sequence for test selection across support draws.
    for group in train:
        rng.shuffle(group)
    if support_seed != seed:
        support_rng = random.Random(support_seed)
        for group in train:
            group.sort(key=lambda pair: pair[0])
            support_rng.shuffle(group)
    selected = []
    for y, group in enumerate(test):
        rng.shuffle(group)
        selected.extend((i, y, im) for i, im in group[:per_class or None])
    rng.shuffle(selected)
    gold, indices = {}, {}
    for i, y, im in selected:
        name = save(im)
        gold[name] = labels[y]
        indices[name] = i
    order = list(range(len(labels)))
    rng.shuffle(order)
    arms = {'zero': []}
    capacity = (768 // tile)**2
    for k in [*sorted(set(shots)), None]:
        sheets = []
        for y in order:
            examples = [im for _, im in train[y][:k]]
            for off in range(0, len(examples), capacity):
                chunk = examples[off:off+capacity]
                sheets.append([labels[y], len(chunk), save(pack(chunk, tile))])
        arms['full' if k is None else 'few'+str(k)] = sheets
    plan = dict(task=task, labels=labels, tile=tile, arms=arms, queries=list(gold), hashes=hashes)
    raw = json.dumps(plan, indent=2).encode()
    (public/'plan.json').write_bytes(raw)
    report = dict(task=task, train=sum(map(len, train)), clean_pool=len(seen),
                  excluded=len(excluded), selected=len(gold),
                  support={a: sum(r[1] for r in v) for a, v in arms.items()})
    key = dict(plan_sha256=digest(raw), labels=labels, gold=gold, seed=seed, support_seed=support_seed, source_index=indices,
               excluded=excluded, training_order=[[i for i, _ in group] for group in train], audit=report)
    (private/'key.json').write_text(json.dumps(key, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task', choices=LABELS)
    p.add_argument('out', type=Path)
    p.add_argument('--seed', type=int, default=20261222)
    p.add_argument('--support-seed', type=int, help='Override only the training example draw')
    p.add_argument('--shots', nargs='+', type=int, default=[3])
    p.add_argument('--per-class', type=int, default=1, help='0 selects all clean test images')
    a = p.parse_args()
    if a.per_class < 0 or min(a.shots) < 1:
        p.error('Invalid sample size')
    prepare(a.task, a.out, a.per_class, a.shots, a.seed, a.support_seed)
