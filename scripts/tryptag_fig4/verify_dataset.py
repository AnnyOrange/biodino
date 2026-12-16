#!/usr/bin/env python3
"""Re-encode cells from the packaged tar shards with BioPano-L + g4i3_transform; compare with the evaluation features."""
import glob, io, json, sys, tarfile
import numpy as np, torch, cv2
sys.path.insert(0, 'code'); sys.path.insert(0, '/data/xuzijing/dinov3')
from g4i3_transform import g4i3_streams
from dinov3.eval.bio_segmentation.model_utils import load_dinov3_backbone
from dinov3.eval.bio_frozen_eval.encoder import maybe_init_dist_for_dcp
CK = '/data/xuzijing/checkpoints/20tb/l/cooldown/20tb_distill_lw5/ema/training_79543/teacher_checkpoint.pth'
CF = '/data/xuzijing/result/20tb/l/cooldown/20tb_distill_lw5/source/config.yaml'
root, maxn = sys.argv[1], int(sys.argv[2])
dev = torch.device('cuda'); maybe_init_dist_for_dcp(CK); bb = load_dinov3_backbone(CK, CF, device=dev, freeze=True).eval()
tars = sorted(glob.glob(f'{root}/cells/*/*.tar'))
rng = np.random.default_rng(0); rng.shuffle(tars)
cos_p, cos_r, n = [], [], 0
for t in tars:
    plate = t.split('-')[-1][:-4]; ref = np.load(f'recipes_formal/{plate}.npz'); rk = {tuple(k): i for i, k in enumerate(ref['keys'])}
    tf = tarfile.open(t); mem = {m.name: m for m in tf.getmembers()}
    sids = sorted({m[:-5] for m in mem if m.endswith('.json')})[:64]
    imgs, meds, idx = [], [], []
    for s in sids:
        j = json.loads(tf.extractfile(mem[s + '.json']).read())
        a = cv2.imdecode(np.frombuffer(tf.extractfile(mem[s + '.png']).read(), np.uint8), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
        imgs.append(a.transpose(2, 0, 1).astype(np.float32)); meds.append(j['field_stats']['mng_field_median'])
        idx.append(rk[(j['gene'], j['tag'], j['field_member'], j['roi_cell'])])
    raw = torch.from_numpy(np.stack(imgs)).to(dev); med = torch.tensor(meds, device=dev)
    with torch.inference_mode():
        pr, rf = g4i3_streams(raw, med)
        outs = []
        for x in (pr, rf):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                (patch, cls), = bb.get_intermediate_layers(x, n=1, reshape=True, return_class_token=True, norm=True)
            outs.append(torch.cat([cls.float(), patch.float().mean((2, 3))], 1).cpu().numpy())
    for f, key, acc in ((outs[0], 'P_G4_I3_IMG', cos_p), (outs[1], 'R_G4_I2_IMG', cos_r)):
        g = ref[key][idx].astype(np.float32)
        acc.extend(((f * g).sum(1) / np.linalg.norm(f, axis=1) / np.linalg.norm(g, axis=1)).tolist())
    n += len(sids)
    if n >= maxn:
        break
cp, cr = np.array(cos_p), np.array(cos_r)
print(f'verified {n} cells from {len(tars)} shards: protein cos min {cp.min():.5f} mean {cp.mean():.5f}; reference cos min {cr.min():.5f} mean {cr.mean():.5f}')
