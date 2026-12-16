#!/usr/bin/env python3
"""Build the TrypTag G4_I3_IMG cell dataset (WebDataset tar shards, one per plate x split).

Cells: exactly the cells used in the BioPano evaluation (manifest fields[:8], ceil(256/n_fields) cells per field in ROI-hash
order, first 256 per construct). Each sample = raw 16-bit 256x256 crop centred on the TrypTag ROI centre (channels phase,
mNG, DNA; out-of-field area padded with round-1 fill values) stored as a lossless 16-bit PNG (RGB order = phase, mNG, DNA),
plus JSON metadata with the field statistics needed by the G4_I3 transform. Resumable per plate; host-memory guard.
"""
from __future__ import annotations
import argparse, io, json, math, os, sys, tarfile, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from extract_recipes_formal import Fields, HALF  # noqa: E402  (same crop + field-statistics code as the evaluation)

W0, W1 = HALF - 128, HALF + 128


def mem_gb():
    for l in open('/proc/meminfo'):
        if l.startswith('MemAvailable:'):
            return int(l.split()[1]) / 1048576
    return 1e9


def add(tf, name, data):
    ti = tarfile.TarInfo(name); ti.size = len(data); ti.mtime = 0; tf.addfile(ti, io.BytesIO(data))


def do_plate(args):
    plate, rows, out = args
    done = Path(out) / '_done' / f'{plate}.json'
    if done.exists():
        return plate, -1
    while mem_gb() < 150:
        time.sleep(30)
    import cv2
    tasks = [(r['archive'], f, (r['gene'], r['tag']), math.ceil(256 / len(r['fields'][:8]))) for r in rows for f in r['fields'][:8]]
    meta = {(r['gene'], r['tag']): r for r in rows}
    ds = Fields(tasks); count = {}; writers = {}; nout = {}
    try:
        for i in range(len(tasks)):
            key, name, crops, cells, stats, err = ds[i]
            if err:
                raise RuntimeError(f'{plate} {name}: {err}')
            r = meta[key]; sp = r['split']
            if sp not in writers:
                d = Path(out) / 'cells' / sp; d.mkdir(parents=True, exist_ok=True)
                writers[sp] = tarfile.open(d / f'tryptag-g4i3-{sp}-{plate}.tar.tmp', 'w'); nout[sp] = 0
            for c, cell in zip(crops, cells):
                k = count.get(key, 0)
                if k >= 256:
                    break
                count[key] = k + 1
                u16 = np.ascontiguousarray(c[:, W0:W1, W0:W1].clip(0, 65535).astype(np.uint16).transpose(1, 2, 0)[:, :, ::-1])
                ok, png = cv2.imencode('.png', u16)
                assert ok
                field_no = name.rsplit('_', 1)[1][:-4]
                sid = f"{r['gene']}_{r['tag']}_f{field_no}_c{cell}".replace('.', '-')
                j = dict(gene=r['gene'], tag=r['tag'], construct=f"{r['gene']}_{r['tag']}", split=sp, plate=r['plate'], well=r['well'],
                         field_member=name, roi_cell=str(cell), cell_index_in_construct=k,
                         field_stats=dict(phase_p2=float(stats[0]), phase_p98=float(stats[1]), mng_field_median=float(stats[2]),
                                          dna_p2=float(stats[3]), dna_p99_5=float(stats[4])),
                         channels=['phase', 'mNeonGreen', 'DNA'], dtype='uint16', size=[256, 256])
                add(writers[sp], f'{sid}.png', png.tobytes()); add(writers[sp], f'{sid}.json', json.dumps(j).encode()); nout[sp] += 1
        for sp, tf in writers.items():
            tf.close(); p = Path(out) / 'cells' / sp / f'tryptag-g4i3-{sp}-{plate}.tar.tmp'; os.replace(p, p.with_suffix(''))
        done.parent.mkdir(parents=True, exist_ok=True); done.write_text(json.dumps(dict(plate=plate, cells=nout, constructs=len(count))))
        return plate, sum(nout.values())
    except Exception as e:
        for tf in writers.values():
            tf.close()
        return plate, f'ERROR {e!r}'


def main():
    p = argparse.ArgumentParser(); p.add_argument('--manifest', required=True); p.add_argument('--out', required=True)
    p.add_argument('--procs', type=int, default=12); a = p.parse_args()
    by = {}
    for l in open(a.manifest):
        r = json.loads(l); by.setdefault(r['plate'], []).append(r)
    jobs = [(pl, rs, a.out) for pl, rs in sorted(by.items())]
    t0 = time.time(); tot = 0
    with Pool(a.procs) as pool:
        for n, (pl, k) in enumerate(pool.imap_unordered(do_plate, jobs), 1):
            if isinstance(k, int) and k > 0:
                tot += k
            print(f'{n}/{len(jobs)} {pl} {k} total={tot} sec={time.time() - t0:.0f}', flush=True)
    print('DONE', tot, flush=True)


if __name__ == '__main__':
    main()
