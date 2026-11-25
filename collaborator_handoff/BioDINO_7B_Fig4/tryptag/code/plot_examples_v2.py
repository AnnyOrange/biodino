#!/usr/bin/env python3
"""Panel 4d: original multichannel cells + model record + official record for chosen Test examples.

Examples are picked by a fixed rule from the final records (no manual cherry-picking):
  delivered & correct, delivered & wrong, not delivered (Partial/Review) - for each, the
  hash-first construct in that category among Test primary units.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HALF = 110


def stable(x):
    return int(hashlib.sha256(x.encode()).hexdigest()[:12], 16)


def cells(manifest_row, n=4):
    out = []
    with zipfile.ZipFile(manifest_row['archive']) as z:
        for name in manifest_row['fields']:
            rois = list(csv.DictReader(io.StringIO(z.read(name[:-4] + '_roisCells.txt').decode()), delimiter='\t'))
            rois = sorted(rois, key=lambda r: stable(name + ':' + r['cell']))
            with Image.open(io.BytesIO(z.read(name))) as im:
                pages = []
                for p in range(3):
                    im.seek(p); pages.append(np.asarray(im).astype(np.float32))
            ph, mg, dn = pages
            mlo = float(np.median(mg[::8, ::8])); mhi = mlo + 4500
            plo, phi = np.percentile(ph[::8, ::8], (2, 98)); dlo, dhi = np.percentile(dn[::8, ::8], (2, 99.5))
            for r in rois:
                x = int(round(float(r['xCentre']))); y = int(round(float(r['yCentre'])))
                if x - HALF < 0 or y - HALF < 0 or x + HALF > ph.shape[1] or y + HALF > ph.shape[0]:
                    continue
                s = np.s_[y - HALF:y + HALF, x - HALF:x + HALF]
                P = np.clip((ph[s] - plo) / (phi - plo), 0, 1); M = np.clip((mg[s] - mlo) / (mhi - mlo), 0, 1)
                D = np.clip((dn[s] - dlo) / (dhi - dlo), 0, 1)
                rgb = np.clip(0.45 * P[..., None] + np.stack([D * .8, M, D * .8], -1), 0, 1)
                out.append((rgb, M))
                if len(out) >= n:
                    return out
    return out


def fmt(rec):
    if rec is None:
        return '— (no template)'
    items = json.loads(rec)
    return ', '.join(t + (' [weak]' if w else '') for t, w in items)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--records', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--labels', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    R = json.load(open(a.records))['test_primary_records']
    man = {(r['gene'], r['tag']): r for r in map(json.loads, open(a.manifest))}
    lab = {(r['gene'], r['tag']): r for r in map(json.loads, open(a.labels))}
    cats = {'Complete, accepted': lambda r: r['delivered'] and r['correct'],
            'Complete, rejected': lambda r: r['delivered'] and not r['correct'],
            'Not complete (Partial/Review)': lambda r: not r['delivered']}
    picks = []
    for cat, f in cats.items():
        cand = sorted([r for r in R if f(r)], key=lambda r: stable('example-' + r['gene'] + r['tag']))
        picks += [(cat, r) for r in cand[:2]]
    fig, axs = plt.subplots(len(picks), 5, figsize=(7.2, 1.55 * len(picks)),
                            gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 2.6]))
    for row, (cat, r) in zip(np.atleast_2d(axs), picks):
        cs = cells(man[(r['gene'], r['tag'])])
        for k in range(4):
            row[k].axis('off')
            if k < len(cs):
                row[k].imshow(cs[k][0])
        off = man[(r['gene'], r['tag'])]['official_localisation']
        row[4].axis('off')
        row[4].text(0, .95, f"{cat}\n{r['gene']} ({r['tag']}-term)   conf {r['conf']:.2f}\n"
                    f"Model: {fmt(r['pred'])}\nOfficial: {off}", va='top', fontsize=6, wrap=True)
    fig.suptitle('d  Examples (fixed hash rule; phase grey, mNG green, DNA magenta)', x=0.01, ha='left', fontsize=8, fontweight='bold')
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(Path(a.out) / f'fig4d_examples.{ext}', dpi=300, bbox_inches='tight')
    json.dump([dict(category=c, **r) for c, r in picks], open(Path(a.out) / 'fig4d_examples.json', 'w'), indent=1)
    print('saved')


if __name__ == '__main__':
    main()
