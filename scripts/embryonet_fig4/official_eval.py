"""Released EmbryoNet ONNX applied to the shared annotated boxes."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import onnxruntime as ort

from archives import WORK
from train import metrics, publish


def views(image):
    cw = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    ccw = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    horizontal = cv2.flip(image, 1)
    return [image, cv2.flip(image, 0), horizontal, cv2.flip(image, -1), cw, ccw,
            cv2.flip(ccw, 1), cv2.rotate(horizontal, cv2.ROTATE_90_COUNTERCLOCKWISE)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('species', choices=['medaka', 'stickleback'])
    p.add_argument('out', type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((WORK / f'{a.species}_test.json').read_text())
    classes = len(manifest['classes'])
    # Keep the same example order as the BioPano test manifest.
    rows = manifest['rows']
    model = next((WORK / 'Models' / a.species.capitalize()).glob('*GPU*.onnx'))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    ort.preload_dlls()
    session = ort.InferenceSession(str(model), options, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    if 'CUDAExecutionProvider' not in session.get_providers():
        raise RuntimeError('CUDA provider failed to initialize')
    image_input = next(x for x in session.get_inputs() if x.name == 'data')
    capacity = image_input.shape[0]
    capacity = capacity if isinstance(capacity, int) else 8
    per_batch = max(1, capacity // 8)
    raw, tta = [], []
    for offset in range(0, len(rows), per_batch):
        subset = rows[offset:offset + per_batch]
        images, times = [], []
        for row in subset:
            crop = cv2.imread(row['crop_path'])
            if crop is None:
                raise ValueError(row['crop_path'])
            crop = cv2.resize(crop, (224, 224))
            images.extend(views(crop))
            times.extend([row['time']] * 8)
        valid = len(images)
        images.extend([images[-1]] * (capacity - valid))
        times.extend([times[-1]] * (capacity - valid))
        time = np.asarray(times, dtype=np.float32)[:, None]
        feed = dict(data=np.asarray(images, dtype=np.float32).transpose(0, 3, 1, 2).copy(),
                    t_for_fc=time, t_for_conv=np.broadcast_to(time[:, :, None, None],
                                                            (capacity, 1, 224, 224)).copy())
        values = session.run(None, feed)[0].reshape(capacity, classes)[:valid].reshape(len(subset), 8, classes)
        if not np.allclose(values.sum(-1), 1, atol=.01) or values.min() < -1e-5:
            values = np.exp(values - values.max(-1, keepdims=True))
            values /= values.sum(-1, keepdims=True)
        raw.extend(values[:, 0])
        tta.extend(values.mean(1))
        if offset % 1000 == 0:
            print(offset, len(rows), flush=True)
    truth = np.array([r['label'] for r in rows])
    raw, tta = np.asarray(raw), np.asarray(tta)
    np.savez_compressed(a.out / 'predictions.npz', truth=truth, probability=raw, tta=tta,
                        sample_id=[r['sample_id'] for r in rows])
    publish(a.out / 'result.json', dict(protocol='Shared released annotation boxes with archived image and relative frame time',
                                         model=str(model), classes=manifest['classes'],
                                         raw=metrics(truth, raw, classes), tta=metrics(truth, tta, classes)))


if __name__ == '__main__':
    main()
