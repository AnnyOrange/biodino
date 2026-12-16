#!/usr/bin/env python3
"""Read-only contact sheet from verified TrypTag processed archives."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path('/data/xuzijing/fig4_ood_20261113/TrypTag')
OUT = Path('/data/xuzijing/fig4_ood_20261113/TrypTag/inspection_20261117')
TARGETS = ('nucleoplasm', 'mitochondrion', 'axoneme', 'basal body',
           'endoplasmic reticulum', 'cytoplasm')
TILE = 260


def candidates(rows, target):
    for row in rows:
        gene = row['Gene ID']
        for terminus in ('C', 'N'):
            loc = row[f'{terminus} localisation']
            plate_well = row[f'{terminus} plate and well']
            if not loc or not plate_well or '[weak' in loc.lower():
                continue
            if target not in loc.split(',') and loc != target:
                continue
            plate = plate_well.split()[0]
            archive = ROOT / 'archives' / f'{plate}_processed.zip'
            if archive.exists() and Path(str(archive) + '.verified.json').exists():
                yield gene, terminus, loc, archive


def norm(a, low, high):
    return np.uint8(np.clip((a.astype(np.float32) - low) / max(high - low, 1), 0, 1) * 255)


def image_tiles(pages, cx, cy):
    h, w = pages[0].shape
    radius = 220
    x0, x1 = max(0, cx-radius), min(w, cx+radius)
    y0, y1 = max(0, cy-radius), min(h, cy+radius)
    phase, mng, dna = [p[y0:y1, x0:x1] for p in pages]
    ph = norm(phase, *np.percentile(phase, [2, 98]))
    # The green grayscale panel uses a fixed dynamic range after background
    # subtraction; the overlay uses channel-specific display contrast.
    mng_fixed = norm(mng, float(np.median(pages[1])), float(np.median(pages[1])) + 4500)
    mg = norm(mng, *np.percentile(mng, [2, 99.5]))
    dn = norm(dna, *np.percentile(dna, [2, 99.5]))
    rgb = np.stack((ph // 2, np.maximum(ph // 2, mg), np.maximum(ph // 2, dn)), -1)
    return [Image.fromarray(rgb).resize((TILE, TILE)),
            Image.fromarray(mng_fixed).convert('RGB').resize((TILE, TILE))]


def main():
    OUT.mkdir(exist_ok=True)
    with (ROOT / 'metadata/localisations.tsv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    canvas = Image.new('RGB', (TILE * 4, (TILE+28) * len(TARGETS)), 'white')
    draw = ImageDraw.Draw(canvas)
    manifest = []
    for ri, target in enumerate(TARGETS):
        for gene, terminus, loc, archive in candidates(rows, target):
            with zipfile.ZipFile(archive) as z:
                prefix = f'{gene}_'
                image_names = [n for n in z.namelist() if '/microscopeImagesAutoprocessed/' in n
                               and n.rsplit('/', 1)[-1].startswith(prefix)
                               and n.endswith('.tif') and not n.endswith('_thr.tif')
                               and f'_{terminus}_' in n.rsplit('/', 1)[-1]]
                if not image_names:
                    continue
                name = sorted(image_names)[0]
                roi_name = name[:-4] + '_roisCells.txt'
                if roi_name not in z.namelist():
                    continue
                with io.StringIO(z.read(roi_name).decode()) as f:
                    rois = list(csv.DictReader(f, delimiter='\t'))
                with Image.open(io.BytesIO(z.read(name))) as im:
                    pages = []
                    for i in range(3):
                        im.seek(i)
                        pages.append(np.asarray(im).copy())
                h, w = pages[0].shape
                valid = [r for r in rois if 230 < float(r['xCentre']) < w-230
                         and 230 < float(r['yCentre']) < h-230]
                if len(valid) < 2:
                    continue
                chosen = valid[:2]
                for ci, roi in enumerate(chosen):
                    tiles = image_tiles(pages, round(float(roi['xCentre'])),
                                        round(float(roi['yCentre'])))
                    for ti, tile in enumerate(tiles):
                        canvas.paste(tile, ((ci*2+ti)*TILE, ri*(TILE+28)+28))
                draw.text((4, ri*(TILE+28)+5), f'{target}: {gene} {terminus}; {loc[:85]}', fill='black')
                manifest.append(dict(target=target, gene=gene, terminus=terminus,
                                     official_localisation=loc, archive=archive.name,
                                     field=name, cell_indices=[r['cell'] for r in chosen],
                                     total_rois=len(rois)))
                print(target, gene, terminus, name, 'cells', len(rois), flush=True)
                break
        else:
            raise RuntimeError(f'No verified image found for {target}')
    canvas.save(OUT / 'contact_sheet.png')
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
