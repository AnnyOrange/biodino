#!/usr/bin/env python3
"""Encode TrypTag G4_I3_IMG cells with a frozen DINOv3-style backbone (e.g. BioPano-L / BioPano-7B).

Reads the WebDataset tar shards of this dataset, applies the exact G4_I3_IMG transform (g4i3_transform.py) and stores, per
shard, the per-cell features for the protein stream [0,mNG,0] and the reference stream [phase,0,DNA]. Feature definition (as in
the BioPano evaluation): last-layer normalised CLS token concatenated with the mean of the last-layer normalised patch tokens.

IMPORTANT: the backbone config must have `student.fp8_enabled: false` (checked below).

Usage (needs the dinov3 / BioPano repository on PYTHONPATH):
  python encode_cells.py --shards 'cells/*/*.tar' --out features/ --checkpoint teacher_checkpoint.pth --config train_config.yaml
"""
import argparse, glob, io, json, os, tarfile
from pathlib import Path
import numpy as np, torch, cv2
from g4i3_transform import g4i3_streams


def load_backbone(ckpt, cfg, dev):
    from dinov3.eval.bio_segmentation.model_utils import load_dinov3_backbone
    try:
        from dinov3.eval.bio_frozen_eval.encoder import maybe_init_dist_for_dcp
        maybe_init_dist_for_dcp(Path(ckpt))
    except Exception:
        pass
    return load_dinov3_backbone(str(ckpt), str(cfg), device=dev, freeze=True).eval()


@torch.inference_mode()
def encode(bb, x, bs):
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            (patch, cls), = bb.get_intermediate_layers(x[i:i + bs], n=1, reshape=True, return_class_token=True, norm=True)
        out.append(torch.cat([cls.float(), patch.float().mean((2, 3))], 1).half().cpu())
    return torch.cat(out).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--shards', required=True); p.add_argument('--out', required=True)
    p.add_argument('--checkpoint', required=True); p.add_argument('--config', required=True)
    p.add_argument('--batch', type=int, default=128, help='images per forward pass (lower for large backbones)')
    p.add_argument('--shard-index', type=int, default=0); p.add_argument('--num-shards', type=int, default=1, help='split work across GPUs/processes')
    a = p.parse_args()
    import yaml
    if (yaml.safe_load(open(a.config)).get('student', {}) or {}).get('fp8_enabled', False):
        raise SystemExit('Refusing to run: student.fp8_enabled is true in the backbone config. Set it to false for evaluation: '
                         'features extracted under fp8 matmuls are NOT comparable (a previous 7B evaluation was void for this reason).')
    dev = torch.device('cuda'); bb = load_backbone(a.checkpoint, a.config, dev)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    tars = sorted(glob.glob(a.shards))[a.shard_index::a.num_shards]
    for t in tars:
        target = Path(a.out) / (Path(t).name[:-4] + '.npz')
        if target.exists():
            continue
        tf = tarfile.open(t); mem = {m.name: m for m in tf.getmembers()}
        sids = sorted({m[:-5] for m in mem if m.endswith('.json')})
        keys, P, R = [], [], []
        for s in range(0, len(sids), 512):
            imgs, meds = [], []
            for sid in sids[s:s + 512]:
                j = json.loads(tf.extractfile(mem[sid + '.json']).read())
                a16 = cv2.imdecode(np.frombuffer(tf.extractfile(mem[sid + '.png']).read(), np.uint8), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
                imgs.append(a16.transpose(2, 0, 1).astype(np.float32)); meds.append(j['field_stats']['mng_field_median'])
                keys.append((j['gene'], j['tag'], j['field_member'], j['roi_cell'], str(j['cell_index_in_construct'])))
            raw = torch.from_numpy(np.stack(imgs)).to(dev); prot, ref = g4i3_streams(raw, torch.tensor(meds, device=dev))
            P.append(encode(bb, prot, a.batch)); R.append(encode(bb, ref, a.batch))
        tmp = target.with_suffix('.tmp.npz')
        np.savez(tmp, keys=np.array(keys, dtype=str), protein=np.concatenate(P), reference=np.concatenate(R)); os.replace(tmp, target)
        print(target, len(keys), flush=True)


if __name__ == '__main__':
    main()
