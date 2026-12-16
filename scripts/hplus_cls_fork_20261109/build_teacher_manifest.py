#!/usr/bin/env python3
"""Teacher manifest for the H+ CLS global-recovery arms on hxw (format of dinov3/train/joint_teacher_models.py).

Teachers (all frozen, image-only self-supervised):
  official_hplus     official DINOv3 ViT-H+/16 (lvd1689m) - the "官方 H+" teacher
  hoptimus0          H-optimus-0 (timm)
  genbio_pathfm      GenBio-PathFM (HF custom code, pinned .py files)
  history_hplus_7807 our own H+ continuation EMA export at 7807 ("前期 best", user choice 2026-11-09)
Every file is SHA256-pinned; FrozenJointTeacher re-checks each hash at load time.
usage: build_teacher_manifest.py <out.json>
"""
import hashlib, json, sys
from pathlib import Path

HPLUS = Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/20TB/Hplus/continuation_8gpu_hxw')
HPLUS_CFG = HPLUS / 'hplus_8gpu.yaml'   # architecture of both the official H+ and our H+ (vit_huge2, swiglu)
GENBIO = Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/pretrained_external/GenBio-PathFM')
HOPT = Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/pretrained_external/H_optimus_0/input_model')
# hashes of the copies on the main building (same public files), checked again here
MAIN_SHA = {
    'official_hplus': '7c1da9a54b3bdb333f5ebc42e404b7f19b1b5bed504877623c9dc87397f41488',
    'hoptimus0': 'bf47b8467403079798661601b6ab06533be789da48d3f8b510aaefe2fbc55cd3',
    'genbio_pathfm': '1bb298ba3431352ad6d7b85a2c34874b42db05ef8749079a7999fa8c37cd4461',
}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def entry(name, kind, weights, config, img_size, output_dim, provenance, **extra):
    weights, config = Path(weights).resolve(strict=True), Path(config).resolve(strict=True)
    e = dict(name=name, kind=kind, weights=str(weights), weights_sha256=sha(weights), config=str(config),
             config_sha256=sha(config), img_size=img_size, chunk_size=2, output_dim=output_dim, provenance=provenance)
    e.update(extra)
    if name in MAIN_SHA and e['weights_sha256'] != MAIN_SHA[name]:
        raise SystemExit(f'{name}: hxw copy {e["weights_sha256"]} differs from the main-building file {MAIN_SHA[name]}')
    return e


teachers = [
    entry('official_hplus', 'dinov3', '/data/weights/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth', HPLUS_CFG, 224, 2560,
          dict(training_supervision='image_only_self_supervised', method='DINO+iBOT+Gram (official DINOv3 ViT-H+/16 lvd1689m)',
               source='https://github.com/facebookresearch/dinov3')),
    entry('hoptimus0', 'timm_dir', HOPT / 'pytorch_model.bin', HOPT / 'config.json', 224, 3072,
          dict(training_supervision='image_only_self_supervised', method='DINOv2 image-only pretraining',
               source='https://huggingface.co/bioptimus/H-optimus-0')),
    entry('genbio_pathfm', 'genbio_pathfm', GENBIO / 'model.safetensors', GENBIO / 'config.json', 224, 9216,
          dict(training_supervision='image_only_self_supervised', method='JEDI: DINO then JEPA',
               source='https://huggingface.co/genbio-ai/genbio-pathfm'),
          code_sha256={str((GENBIO / f).resolve()): sha(GENBIO / f)
                       for f in ('modeling_genbio_pathfm.py', 'configuration_genbio_pathfm.py')}),
    entry('history_hplus_7807', 'dinov3', HPLUS / 'training_run/eval/training_7807/teacher_checkpoint.pth', HPLUS_CFG, 256, 2560,
          dict(training_supervision='image_only_self_supervised', method='DINO+iBOT (our H+ 20TB continuation, EMA teacher at 7807)',
               source=str(HPLUS / 'training_run/eval/training_7807/teacher_checkpoint.pth')),
          checkpoint_branch='teacher', native_preprocess='checkpoint_config'),
]
out = Path(sys.argv[1])
out.write_text(json.dumps(dict(schema='hplus_cls_global_recovery_teachers_v1', teachers=teachers), indent=2) + '\n')
print(json.dumps([(t['name'], t['weights_sha256'][:12]) for t in teachers]))
