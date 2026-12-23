#!/usr/bin/env python3
"""2026-12-19: zxr GPU1 (27:00.0) fell into ERR! state and CUDA init hangs on every card, so the remaining FM11 kNN/few-shot
jobs run on CPU: identical run_global.py --cache-only, with knn_predict executed on CPU (same float32 cosine/top-k/softmax
math; only matmul rounding differs from the GPU path)."""
import os, sys
PY = '/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python'
if sys.executable != PY: os.execv(PY, [PY, '-u', __file__, *sys.argv[1:]])
os.environ['CUDA_VISIBLE_DEVICES'] = ''
R = '/mnt/huawei_deepcad/dinov3/scripts/fewshot_knn_20261130'
sys.path.insert(0, R)
import numpy as np, torch, fewshot_scores
def knn_predict(train, labels, test, classification, k=20):
    gallery = torch.nn.functional.normalize(torch.as_tensor(train, dtype=torch.float32), dim=1)
    out = []
    for o in range(0, len(test), 1024):
        q = torch.nn.functional.normalize(torch.as_tensor(test[o:o + 1024], dtype=torch.float32), dim=1)
        values, indices = (q @ gallery.T).topk(min(k, len(train)), dim=1)
        w = torch.softmax(values / 0.07, dim=1).numpy(); nb = labels[indices.numpy()]
        if classification:
            classes = np.unique(labels); votes = (w[:, :, None] * (nb[:, :, None] == classes)).sum(axis=1)
            out.append(classes[votes.argmax(axis=1)])
        else:
            out.append((w * nb).sum(axis=1))
    return np.concatenate(out)
fewshot_scores.knn_predict = knn_predict
sys.argv = [R + '/run_global.py', *sys.argv[1:]]
import run_global
run_global.main()
