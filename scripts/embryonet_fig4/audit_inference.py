"""Replay the released classifier I/O with the same boxes and raw source frames."""
import argparse
import csv
import json
from pathlib import Path
import re
import tarfile
import zipfile

import cv2
import numpy as np
import onnxruntime as ort
import torch

from archives import Archive, WORK


def helper_functions():
    source = (WORK / 'source/run_model.py').read_text()
    env = dict(cv2=cv2, np=np, re=re)
    for name in ('prepare_image', 'get_timestamp', 'run_onnx_model'):
        body = re.search(rf'^def {name}\(.*?(?=^def |\Z)', source, re.M | re.S).group()
        exec(compile(body, str(WORK / 'source/run_model.py'), 'exec'), env)
    return env


def output_probabilities(values, batch, classes):
    values = values.reshape(batch, classes)[:8]
    if not np.allclose(values.sum(-1), 1, atol=.01) or values.min() < -1e-5:
        values = np.exp(values - values.max(-1, keepdims=True))
        values /= values.sum(-1, keepdims=True)
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('species', choices=('medaka', 'stickleback'))
    args = parser.parse_args()
    species = args.species
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    ort.preload_dlls()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    helper = helper_functions()
    directory = WORK / 'Models' / species.capitalize()
    cfg = json.loads((directory / 'DefaultConfigGPU.json').read_text())['Algorithm']['classifier']
    assert cfg['minus'] == [0, 0, 0] and cfg['divide'] == [1, 1, 1]
    session = ort.InferenceSession(str(directory / Path(cfg['path_to_net']).name), opts,
                                   providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    assert 'CUDAExecutionProvider' in session.get_providers()
    batch = next(x for x in session.get_inputs() if x.name == 'data').shape[0]
    docs = json.loads((WORK / f'{species}_test.json').read_text())
    classes = docs['classes']
    rows = docs['rows']
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((r['group'], r['label'], r['frame'] >= 1000), []).append(i)
    rng = np.random.default_rng(19)
    picked = sorted(int(i) for key, indices in sorted(groups.items())
                    for i in rng.choice(indices, min(len(indices), 8), replace=False))
    prefix = 'LO' if species == 'medaka' else 'T'
    out = WORK / 'results/protocol_audit'
    out.mkdir(exist_ok=True)
    with np.load(WORK / f'results/{species}/official/predictions.npz') as saved:
        assert saved['sample_id'].tolist() == [r['sample_id'] for r in rows]
        published, tta = saved['probability'], saved['tta']
    table = []
    with Archive(34 if species == 'medaka' else 33) as a, tarfile.open(fileobj=a) as tar:
        member = next(m for m in tar if m.isfile() and m.name.endswith('.zip'))
        with zipfile.ZipFile(tar.extractfile(member)) as package:
            parent_counts = {}
            for item in package.infolist():
                name = Path(item.filename)
                if not item.is_dir() and name.parent.name.lower() in ('images', 'image'):
                    key = str(name.parent)
                    parent_counts[key] = 1 + parent_counts.get(key, 0)
            for i in picked:
                r = rows[i]
                file = r['source_image']
                img = cv2.imdecode(np.frombuffer(package.read(file), np.uint8), cv2.IMREAD_COLOR)
                h, w = img.shape[:2]
                x0, y0, x1, y1 = r['box']
                # C++ clips x/y first, then applies the detector box width and height.
                x, y = max(0,x0), max(0,y0)
                roi = img[y:min(y + y1 - y0,h), x:min(x + x1 - x0,w)]
                image = cv2.resize(roi, (cfg['width'], cfg['height']))
                views = helper['prepare_image'](image, 8)
                views += [views[-1]] * (batch - 8)
                count = parent_counts[str(Path(file).parent)]
                python_time = helper['get_timestamp'](Path(file).name, prefix, count)
                match = re.search(prefix + r'\d+', Path(file).name).group()
                cpp_time = int(match[2:]) / count  # literal released C++ findAge()
                ref = output_probabilities(helper['run_onnx_model'](views, python_time, session, batch),
                                           batch, len(classes))
                native = output_probabilities(helper['run_onnx_model'](views, cpp_time, session, batch),
                                              batch, len(classes)) if cpp_time != python_time else ref
                table.append(dict(sample_id=r['sample_id'], source_image=file, position=r['group'],
                                  embryo=r['embryo'], frame=r['frame'], label=classes[r['label']],
                                  archive_files_in_position=count, current_time=r['time'],
                                  official_python_time=python_time, released_cpp_time=cpp_time,
                                  current_raw=json.dumps(published[i].tolist()), current_tta=json.dumps(tta[i].tolist()),
                                  official_python_raw=json.dumps(ref[0].tolist()),
                                  official_python_tta=json.dumps(ref.mean(0).tolist()),
                                  cpp_time_raw=json.dumps(native[0].tolist()),
                                  cpp_time_tta=json.dumps(native.mean(0).tolist())))
    with (out / f'{species}_classifier_replay.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for x, y in [('current_raw', 'official_python_raw'), ('current_tta', 'official_python_tta'),
                 ('official_python_raw', 'cpp_time_raw')]:
        scores = [np.abs(np.asarray(json.loads(r[x])) - np.asarray(json.loads(r[y]))) for r in table]
        agree = sum(np.argmax(json.loads(r[x])) == np.argmax(json.loads(r[y])) for r in table)
        print(species, x, y, 'argmax same', agree, len(table), 'mean absolute difference', float(np.mean(scores)))
    print(species, 'time same as official Python:', sum(r['current_time'] == r['official_python_time'] for r in table), len(table))


if __name__ == '__main__':
    main()
