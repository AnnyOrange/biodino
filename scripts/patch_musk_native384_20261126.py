#!/usr/bin/env python3
"""Add the controlled 'musk_native384' variant: MUSK fed real 384-px content (same field of view as the
224 pipeline), final map resampled to the common 224/16 grid. Only adapters with native_input_size set
take the new branches; every other model's code path is byte-for-byte unchanged in behaviour.
Usage: patch_musk_native384_20261126.py <dinov3_root>; idempotent, backups *.before_musk384_20261126."""
import shutil, sys
from pathlib import Path
S = Path(sys.argv[1]) / 'scripts'
E = {
 'new_fm_adapters_20261125.py': [
  ('    "deepcellmorpho_xb": BENCH / "Cell_Bioimage_FM/DeepCellMorpho",\n}\nWEIGHT_FILES = {',
   '    "deepcellmorpho_xb": BENCH / "Cell_Bioimage_FM/DeepCellMorpho",\n    "musk_native384": BENCH / "Pathology_FM/MUSK",  # control: real 384 content\n}\nWEIGHT_FILES = {'),
  ('    "musk": "model.safetensors",\n', '    "musk": "model.safetensors",\n    "musk_native384": "model.safetensors",\n'),
  ('    readout: str = "cls+patchmean"\n', '    readout: str = "cls+patchmean"\n    native_input_size: int | None = None  # set => pipeline resizes source pixels to this size\n'),
  ('        self.mean, self.std = INCEPTION\n        self.embed_dim = 1024\n',
   '        self.mean, self.std = INCEPTION\n        self.embed_dim = 1024\n        self.native_input_size = 384 if name == "musk_native384" else None\n'),
  ('    if name == "musk":\n        return MuskAdapter(name)', '    if name in ("musk", "musk_native384"):\n        return MuskAdapter(name)'),
 ],
 'run_new_fm_v4_linear_20261016.py': [
  ('        height, width = image.shape[-2:]\n        scale = self.resize_size / min(height, width)\n        new_height = max(self.crop_size, round(height * scale))\n        new_width = max(self.crop_size, round(width * scale))\n',
   '        height, width = image.shape[-2:]\n        native = getattr(getattr(self, "adapter", None), "native_input_size", None)  # musk_native384 control only\n'
   '        factor = native / 224 if native else 1\n        crop_size, final_size = round(self.crop_size * factor), native or 224\n'
   '        scale = self.resize_size * factor / min(height, width)\n        new_height = max(crop_size, round(height * scale))\n        new_width = max(crop_size, round(width * scale))\n'),
  ('        top = (new_height - self.crop_size) // 2\n        left = (new_width - self.crop_size) // 2\n        image = image[:, top:top + self.crop_size, left:left + self.crop_size]\n        if self.crop_size != 224:\n            image = F.interpolate(image[None], size=(224, 224), mode="bilinear", align_corners=False, antialias=True)[0]\n',
   '        top = (new_height - crop_size) // 2\n        left = (new_width - crop_size) // 2\n        image = image[:, top:top + crop_size, left:left + crop_size]\n        if crop_size != final_size:\n            image = F.interpolate(image[None], size=(final_size, final_size), mode="bilinear", align_corners=False, antialias=True)[0]\n'),
 ],
 'run_new_fm_v4_segmentation_20261016.py': [
  ('        images = F.interpolate(images, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)\n',
   '        side = getattr(getattr(self.backbone.encoder, "adapter", None), "native_input_size", None) or 224  # musk_native384 control only\n'
   '        images = F.interpolate(images, size=(side, side), mode="bilinear", align_corners=False, antialias=True)\n'),
 ],
 'run_new_fm_v4_detection_20261016.py': [
  ('            target = (images.shape[-2] // self.patch_size, images.shape[-1] // self.patch_size)\n',
   '            shrink = 224 / (adapter.native_input_size or images.shape[-1]) if adapter.native_input_size else 1  # common 224/16 grid\n'
   '            target = (int(images.shape[-2] * shrink) // self.patch_size, int(images.shape[-1] * shrink) // self.patch_size)\n'),
 ],
}
for name, edits in E.items():
    p = S / name; t = p.read_text()
    if 'musk_native384' in t or 'native_input_size' in t and name != 'new_fm_adapters_20261125.py':
        print(name, 'already'); continue
    for a, b in edits:
        assert t.count(a) == 1, (name, a[:60], t.count(a)); t = t.replace(a, b)
    bk = p.with_name(p.name + '.before_musk384_20261126')
    if not bk.exists(): shutil.copy2(p, bk)
    p.write_text(t); print(name, 'patched')
