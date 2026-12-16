#!/usr/bin/env python3
"""Teacher manifest for the zxr (main building) H+ multi-teacher PHI-S arms - main-building file paths.

Same three public teachers as the hxw arms (official H+, H-optimus-0, GenBio-PathFM); every weight / config /
code file hash must equal the hxw manifest's (the hxw copies were themselves checked against these files).
img_size: official H+ 256 (= student global crop, as the lw5 teacher), H-optimus-0 224 (patch 14 -> 16x16 grid
= student grid), GenBio 224 (its native size; 14x14 patches are bilinearly resized to 16x16, as lw5 does).
output_dim is FrozenJointTeacher's cls+patch-mean width (2 x native dim).
usage: build_teacher_manifest_main.py <out.json>
"""
import hashlib, json, sys
from pathlib import Path

WS = Path('/mnt/huawei_deepcad/dinov3/outputs/01_training_runs/hplus_cls_fork_20261109')
FM = Path('/mnt/huawei_deepcad/benchmark_model/Pathology_FM')
HXW_SHA = {  # from hxw cls_fork_20261109/teacher_manifest.json (2026-11-10)
    'official_hplus': ('7c1da9a54b3bdb333f5ebc42e404b7f19b1b5bed504877623c9dc87397f41488',
                       '6b9b4dca691fe14275945f3dbeba74f29f1dba3d1a52cb297452be5fa00d0f64'),
    'hoptimus0': ('bf47b8467403079798661601b6ab06533be789da48d3f8b510aaefe2fbc55cd3',
                  'b9322cf0dc4750e6bf94d208a5f6d682cf4673bdc3ab5b6e3aad36eafeacb15c'),
    'genbio_pathfm': ('1bb298ba3431352ad6d7b85a2c34874b42db05ef8749079a7999fa8c37cd4461',
                      'ed5f1ecf200bc3bfcef37270ac73560d2633a7dbe31ec143743c25c120705c1f'),
}
HXW_CODE = {'modeling_genbio_pathfm.py': 'c46e835b83475c86f7e87a11458d35ed55a44c0335916d3467bae57f69c9d6c5',
            'configuration_genbio_pathfm.py': '30b13fd9e13f1795f640268ed0b72600762c17e65de897489cfd69e638c2d4f0'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def entry(name, kind, weights, config, img_size, output_dim, provenance, **extra):
    weights, config = Path(weights).resolve(strict=True), Path(config).resolve(strict=True)
    e = dict(name=name, kind=kind, weights=str(weights), weights_sha256=sha(weights), config=str(config),
             config_sha256=sha(config), img_size=img_size, chunk_size=4, output_dim=output_dim, provenance=provenance)
    e.update(extra)
    if (e['weights_sha256'], e['config_sha256']) != HXW_SHA[name]:
        raise SystemExit(f'{name}: main-building files differ from the hxw teacher files')
    return e


G = FM / 'GenBio-PathFM'
code = {str((G / f).resolve()): sha(G / f) for f in HXW_CODE}
if sorted(code.values()) != sorted(HXW_CODE.values()):
    raise SystemExit('GenBio code differs from hxw')
teachers = [
    entry('official_hplus', 'dinov3', '/mnt/huawei_deepcad/weights/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth',
          WS / 'teachers/hplus_8gpu.yaml', 256, 2560,
          dict(training_supervision='image_only_self_supervised', method='DINO+iBOT+Gram (official DINOv3 ViT-H+/16 lvd1689m)',
               source='https://github.com/facebookresearch/dinov3')),
    entry('hoptimus0', 'timm_dir', FM / 'H-optimus-0/pytorch_model.bin', FM / 'H-optimus-0/config.json', 224, 3072,
          dict(training_supervision='image_only_self_supervised', method='DINOv2 image-only pretraining',
               source='https://huggingface.co/bioptimus/H-optimus-0')),
    entry('genbio_pathfm', 'genbio_pathfm', G / 'model.safetensors', G / 'config.json', 224, 9216,
          dict(training_supervision='image_only_self_supervised', method='JEDI: DINO then JEPA',
               source='https://huggingface.co/genbio-ai/genbio-pathfm'), code_sha256=code),
]
out = Path(sys.argv[1])
out.write_text(json.dumps(dict(schema='hplus_phis_multi_teacher_v1', teachers=teachers), indent=2) + '\n')
print(json.dumps([(t['name'], t['img_size'], t['weights_sha256'][:12]) for t in teachers]))
