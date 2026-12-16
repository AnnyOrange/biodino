#!/usr/bin/env python3
"""Additively wire the 2026-11-25 Nature-family FMs into the shared new-FM evaluation path.

Usage: patch_new_fm_nature_20261125.py <dinov3_root>
Every edit asserts its anchor occurs exactly once, keeps a *.before_newfm_20261125 backup and
is idempotent. Behaviour for every pre-existing model is unchanged (new branches are taken only
for names in new_fm_adapters_20261125.NEW_MODELS).
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
S = ROOT / "scripts"
TAG = "before_newfm_20261125"
NAMES = ["musk", "mstar", "chief", "virchow", "deepcellmorpho", "deepcellmorpho_xb"]
MARK = "new_fm_adapters_20261125"

EDITS = {
    "run_new_fm_v4_linear_20261016.py": [
        ('    "openpath": BENCH / "Pathology_FM/OpenPath",\n}\n',
         '    "openpath": BENCH / "Pathology_FM/OpenPath",\n}\n'
         'from new_fm_adapters_20261125 import NEW_MODELS, build_adapter  # noqa: E402  (2026-11-25 additions)\n'
         'MODELS.update(NEW_MODELS)\n'),
        ('        self.resize_size = 256\n        if name == "distillpath":\n',
         '        self.resize_size = 256\n        self.adapter = None\n'
         '        if name in NEW_MODELS:\n'
         '            self.adapter = build_adapter(name)\n'
         '            self.model = self.adapter.model\n'
         '            self.mean, self.std = self.adapter.mean, self.adapter.std\n'
         '        elif name == "distillpath":\n'),
    ],
    "unified_paper_encoders.py": [
        ("                if self.name=='morphem':\n",
         "                global_feature=None\n"
         "                if getattr(self,'adapter',None) is not None:  # new_fm_adapters_20261125\n"
         "                    feature=self.adapter.global_feature(self.adapter.preprocess(x)).float()\n"
         "                elif self.name=='morphem':\n"),
        ("                feature=torch.cat([global_feature.float(),patches.float().mean(1)],dim=1)\n",
         "                if global_feature is not None:feature=torch.cat([global_feature.float(),patches.float().mean(1)],dim=1)\n"),
    ],
    "run_new_fm_v4_detection_20261016.py": [
        ('"genbio_pathfm": 4608, "openpath": 1536}[name]\n',
         '"genbio_pathfm": 4608, "openpath": 1536}.get(name) or self.encoder.adapter.embed_dim  # new_fm_adapters_20261125\n'),
        ('        pixels = (images * std + mean).clamp(0, 1)\n        if self.name == "morphem":\n',
         '        pixels = (images * std + mean).clamp(0, 1)\n'
         '        if getattr(self.encoder, "adapter", None) is not None:  # new_fm_adapters_20261125\n'
         '            adapter = self.encoder.adapter\n'
         '            _, tokens, (grid_h, grid_w) = adapter.tokens(adapter.preprocess(pixels))\n'
         '            spatial = tokens.transpose(1, 2).reshape(len(images), -1, grid_h, grid_w)\n'
         '            target = (images.shape[-2] // self.patch_size, images.shape[-1] // self.patch_size)\n'
         '            if (grid_h, grid_w) != target:\n'
         '                spatial = torch.nn.functional.interpolate(spatial.float(), size=target, mode="bilinear", align_corners=False)\n'
         '            return [spatial.float()]\n'
         '        if self.name == "morphem":\n'),
    ],
    "run_unified_paper_fm_segmentation_cache.py": [
        ("    if model in ['distillpath','morphem','genbio_pathfm','openpath']:\n",
         "    if model in ['distillpath','morphem','genbio_pathfm','openpath','musk','mstar','chief','virchow','deepcellmorpho','deepcellmorpho_xb']:\n"),
    ],
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


record = {"root": str(ROOT), "files": {}}
for name, edits in EDITS.items():
    path = S / name
    text = path.read_text()
    before = sha(path)
    if MARK in text or "'musk','mstar'" in text:
        record["files"][name] = {"status": "already_patched", "sha256": before}
        continue
    for old, new in edits:
        count = text.count(old)
        if count != 1:
            raise SystemExit(f"{name}: anchor occurs {count} times: {old[:70]!r}")
        text = text.replace(old, new)
    backup = path.with_name(f"{path.name}.{TAG}")
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(text)
    record["files"][name] = {"status": "patched", "before_sha256": before, "after_sha256": sha(path),
                             "backup": str(backup)}
print(json.dumps(record, indent=1))
