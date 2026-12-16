"""Released EmbryoNet ONNX on the v2 (paper-convention) manifests.

The release does not fix the time scale used to train the classifier (the Python runner
takes --max_timestamp on the command line; the C++ GUI divides by the number of files in
the image folder). The native GUI scale is always reported. In addition the denominator
is selected once on the internal validation split (official train archive only), by
8-view macro-F1, and applied unchanged to the test split.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort

CAMPAIGN = Path('/home/suxin/usb_device/biodino_fig4_datasets/campaign')
sys.path.insert(0, str(CAMPAIGN))
from official_eval import views  # noqa: E402  (released 8-view order)
from train import metrics, publish  # noqa: E402

V2 = CAMPAIGN / 'v2_paper'
SCALES = (1.0, 4 / 3, 2.0, 3.0, 5.0, 10.0, 20.0)  # denominator = native file count x scale


class Runner:
    def __init__(self, species):
        model = next((CAMPAIGN / 'Models' / species.capitalize()).glob('*GPU*.onnx'))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        ort.preload_dlls()
        self.session = ort.InferenceSession(str(model), options, providers=['CUDAExecutionProvider'])
        if 'CUDAExecutionProvider' not in self.session.get_providers():
            raise RuntimeError('CUDA provider failed to initialize')
        cap = self.session.get_inputs()[0].shape[0]
        self.capacity = cap if isinstance(cap, int) else 8
        self.model = str(model)

    def __call__(self, rows, scales, classes):
        out = {s: ([], []) for s in scales}
        per = max(1, self.capacity // 8)
        for offset in range(0, len(rows), per):
            subset = rows[offset:offset + per]
            images = []
            for row in subset:
                crop = cv2.imread(row['crop_path'])
                if crop is None:
                    raise ValueError(row['crop_path'])
                images.extend(views(cv2.resize(crop, (224, 224))))
            valid = len(images)
            images.extend([images[-1]] * (self.capacity - valid))
            data = np.asarray(images, dtype=np.float32).transpose(0, 3, 1, 2).copy()
            for s in scales:
                times = [r['frame'] / (r['time_denominator'] * s) for r in subset for _ in range(8)]
                times += [times[-1]] * (self.capacity - valid)
                t = np.asarray(times, dtype=np.float32)[:, None]
                v = self.session.run(None, dict(data=data, t_for_fc=t, t_for_conv=np.broadcast_to(
                    t[:, :, None, None], (self.capacity, 1, 224, 224)).copy()))[0]
                v = v.reshape(self.capacity, classes)[:valid].reshape(len(subset), 8, classes)
                if not np.allclose(v.sum(-1), 1, atol=.01) or v.min() < -1e-5:
                    v = np.exp(v - v.max(-1, keepdims=True))
                    v /= v.sum(-1, keepdims=True)
                out[s][0].extend(v[:, 0])
                out[s][1].extend(v.mean(1))
            if offset % 2000 == 0:
                print(offset, len(rows), flush=True)
        return {s: (np.asarray(a), np.asarray(b)) for s, (a, b) in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('species', choices=['medaka', 'stickleback'])
    p.add_argument('out', type=Path)
    p.add_argument('--per-segment', type=int, default=20)
    a = p.parse_args()
    cv2.setNumThreads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((V2 / f'{a.species}_manifest.json').read_text())
    classes = manifest['classes']
    k = len(classes)
    run = Runner(a.species)
    segments = defaultdict(list)
    for r in manifest['rows']:
        if r['split'] == 'validation':
            segments[(r['group'], r['embryo'], r['label'])].append(r)
    rng = np.random.default_rng(19)
    val = [seg[i] for seg in segments.values()
           for i in sorted(rng.choice(len(seg), min(len(seg), a.per_segment), replace=False))]
    vy = np.array([r['label'] for r in val])
    vp = run(val, SCALES, k)
    selection = {str(s): metrics(vy, vp[s][1], k)['macro_f1'] for s in SCALES}
    best = max(SCALES, key=lambda s: (selection[str(s)], -abs(np.log(s))))
    print('validation 8-view macro-F1 by denominator scale', selection, 'selected', best, flush=True)
    test = [r for r in manifest['rows'] if r['split'] == 'test']
    ty = np.array([r['label'] for r in test])
    tp = run(test, sorted({1.0, best}), k)
    result = dict(model=run.model, classes=classes, validation_frames=len(val),
                  validation_selection=selection, selected_scale=best,
                  protocol='v2 paper convention; released 8-view averaging; time = frame / (files x scale)')
    for s, name in [(1.0, 'native'), (best, 'selected')]:
        single, tta = tp[s]
        np.savez_compressed(a.out / f'predictions_{name}.npz', truth=ty, probability=single, tta=tta,
                            sample_id=[r['sample_id'] for r in test], scale=s)
        result[name] = dict(scale=s, raw=metrics(ty, single, k), tta=metrics(ty, tta, k))
    publish(a.out / 'result.json', result)


if __name__ == '__main__':
    main()
