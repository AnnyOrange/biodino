"""Published-model adapters for the 2026-11-25 Nature-family FM additions.

Each adapter exposes the same three things the existing new-FM path needs:
  preprocess(pixels01)  -> model input (published resize/normalization)
  tokens(model_input)   -> (global [B,C], patches [B,N,C], grid (h, w))
  embed_dim             -> channel count of `patches`
Weights are loaded strictly (any missing/unexpected parameter raises), because
the UNI LayerScale incident showed that strict=False silently drops weights.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

BENCH = Path("/mnt/huawei_deepcad/benchmark_model")
CODE = BENCH / "_code"
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
INCEPTION = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

NEW_MODELS = {
    "musk": BENCH / "Pathology_FM/MUSK",
    "mstar": BENCH / "Pathology_FM/mSTAR",
    "chief": BENCH / "Pathology_FM/CHIEF",
    "virchow": BENCH / "Pathology_FM/Virchow",
    "deepcellmorpho": BENCH / "Cell_Bioimage_FM/DeepCellMorpho",
    "deepcellmorpho_xb": BENCH / "Cell_Bioimage_FM/DeepCellMorpho",
    "musk_native384": BENCH / "Pathology_FM/MUSK",  # control: real 384 content
    "gpfm": BENCH / "Pathology_FM/GPFM",  # Nat Biomed Eng 2025/26, added 2026-11-26
}
WEIGHT_FILES = {
    "musk": "model.safetensors",
    "musk_native384": "model.safetensors",
    "gpfm": "GPFM.pth",
    "mstar": "model.safetensors",
    "chief": "CHIEF_CTransPath.pth",
    "virchow": "model.safetensors",
    "deepcellmorpho": "weights/pre_trained_DINOv2_ViT_B16.pth",
    "deepcellmorpho_xb": "weights/pre_trained_DINOv2_ViT_B16_cross_batch.pth",
}
# Buffers that are rebuilt deterministically at construction and are not learned.
_IGNORABLE = ("relative_position_index", "attn_mask")


def _strict_load(model: torch.nn.Module, state: dict, name: str) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.endswith(_IGNORABLE)]
    unexpected = [k for k in unexpected if not k.endswith(_IGNORABLE)]
    if missing or unexpected:
        raise RuntimeError(f"{name} weight mismatch: missing={missing[:8]} ({len(missing)}) "
                           f"unexpected={unexpected[:8]} ({len(unexpected)})")
    print(f"[new_fm_adapters] {name}: all {len(state)} checkpoint tensors loaded strictly", flush=True)


class Adapter:
    name: str
    model: torch.nn.Module
    embed_dim: int
    mean: tuple | None = None
    std: tuple | None = None
    input_size: int = 224
    readout: str = "cls+patchmean"
    native_input_size: int | None = None  # set => pipeline resizes source pixels to this size

    def preprocess(self, pixels: torch.Tensor) -> torch.Tensor:
        x = pixels.float().clamp(0, 1)
        if x.shape[-1] != self.input_size or x.shape[-2] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bicubic",
                              align_corners=False, antialias=True).clamp(0, 1)
        mean = x.new_tensor(self.mean).view(1, 3, 1, 1)
        std = x.new_tensor(self.std).view(1, 3, 1, 1)
        return (x - mean) / std

    def global_feature(self, x: torch.Tensor) -> torch.Tensor:
        g, p, _ = self.tokens(x)
        if self.readout == "pooled":
            return g.float()
        return torch.cat([g.float(), p.float().mean(1)], dim=1)


class TimmViTAdapter(Adapter):
    def __init__(self, name: str):
        import timm
        from safetensors.torch import load_file
        self.name = name
        path = NEW_MODELS[name]
        if name == "virchow":
            from timm.layers import SwiGLUPacked
            # Model card: vit_huge_patch14_224, mlp_ratio 5.3375, SwiGLU, LayerScale 1e-5.
            self.model = timm.create_model("vit_huge_patch14_224", pretrained=False, img_size=224,
                                           init_values=1e-5, num_classes=0, mlp_ratio=5.3375,
                                           global_pool="", dynamic_img_size=True,
                                           mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
            self.patch = 14
        elif name == "gpfm":  # model card: timm vit_large_patch14_dinov2.lvd142m, img_size 224, init_values 1e-5, ImageNet norm
            self.model = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=False, img_size=224,
                                           init_values=1e-5, num_classes=0)
            self.patch = 14
        else:  # mstar: config.json -> vit_large_patch16_224, LayerScale 1e-5, ImageNet norm (README)
            self.model = timm.create_model("vit_large_patch16_224", pretrained=False, img_size=224,
                                           patch_size=16, init_values=1e-5, num_classes=0,
                                           dynamic_img_size=True)
            self.patch = 16
        wf = path / WEIGHT_FILES[name]
        state = load_file(str(wf)) if wf.suffix == ".safetensors" else torch.load(wf, map_location="cpu", weights_only=True)
        _strict_load(self.model, state, name)
        self.mean, self.std = IMAGENET
        self.embed_dim = self.model.embed_dim
        self.prefix = self.model.num_prefix_tokens

    def tokens(self, x):
        f = self.model.forward_features(x)
        g = x.shape[-1] // self.patch
        return f[:, 0], f[:, self.prefix:], (g, g)


class MuskAdapter(Adapter):
    """MUSK (Nature 2025): BEiT-3 multiway ViT-L/16 at its fixed 384 input, Inception norm.
    Readout uses the encoder CLS without the retrieval head (with_head=False, out_norm=False)."""
    input_size = 384

    def __init__(self, name: str):
        from safetensors.torch import load_file
        if "fairscale" not in sys.modules:  # only imported for activation checkpointing (off here)
            fs = types.ModuleType("fairscale"); nn = types.ModuleType("fairscale.nn")
            nn.checkpoint_wrapper = lambda module, *a, **k: module
            nn.wrap = lambda module, *a, **k: module
            fs.nn = nn; sys.modules["fairscale"] = fs; sys.modules["fairscale.nn"] = nn
        for p in (CODE / "MUSK", CODE / "MUSK/musk"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        from musk import modeling  # noqa: F401  registers musk_large_patch16_384
        self.name = name
        self.model = modeling.musk_large_patch16_384()
        state = load_file(str(NEW_MODELS[name] / WEIGHT_FILES[name]))
        for key in ("model", "module"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
        _strict_load(self.model, state, name)
        self.mean, self.std = INCEPTION
        self.embed_dim = 1024
        self.native_input_size = 384 if name == "musk_native384" else None

    def tokens(self, x):
        out = self.model.beit3(visual_tokens=x)["encoder_out"]
        g = x.shape[-1] // 16
        return out[:, 0], out[:, 1:], (g, g)


class ChiefAdapter(Adapter):
    """CHIEF (Nature 2024) tile encoder = CTransPath (Swin-T + ConvStem), 224 px, ImageNet norm.
    Built on the installed timm with its own legacy-Swin key remapping instead of the
    authors' modified timm 0.5.4. Global = pooled final map (the official CHIEF patch feature)."""
    readout = "pooled"

    def __init__(self, name: str):
        import timm
        from timm.models import swin_transformer as swin

        class ConvStem(torch.nn.Module):
            def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=768,
                         norm_layer=None, flatten=True, **kwargs):
                super().__init__()
                assert patch_size == 4 and embed_dim % 8 == 0
                stem, ind, outd = [], 3, embed_dim // 8
                for _ in range(2):
                    stem += [torch.nn.Conv2d(ind, outd, 3, 2, 1, bias=False),
                             torch.nn.BatchNorm2d(outd), torch.nn.ReLU(inplace=True)]
                    ind, outd = outd, outd * 2
                stem.append(torch.nn.Conv2d(ind, embed_dim, kernel_size=1))
                self.proj = torch.nn.Sequential(*stem)
                self.norm = norm_layer(embed_dim) if norm_layer else torch.nn.Identity()
                size = img_size if isinstance(img_size, (tuple, list)) else (img_size, img_size)
                self.img_size = tuple(size); self.patch_size = (4, 4)
                self.grid_size = (size[0] // 4, size[1] // 4)
                self.num_patches = self.grid_size[0] * self.grid_size[1]

            def forward(self, x):  # timm>=0.9 Swin expects NHWC
                return self.norm(self.proj(x).permute(0, 2, 3, 1))

        self.name = name
        self.model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False,
                                       embed_layer=ConvStem, num_classes=0)
        ckpt = torch.load(NEW_MODELS[name] / WEIGHT_FILES[name], map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        state = {k: v for k, v in state.items() if not k.startswith("head.")}
        state = swin.checkpoint_filter_fn(state, self.model)
        state = {k: v for k, v in state.items() if not k.startswith("head.")}
        _strict_load(self.model, state, name)
        self.mean, self.std = IMAGENET
        self.embed_dim = 768

    def tokens(self, x):
        f = self.model.forward_features(x)  # B,H,W,C after final norm
        b, h, w, c = f.shape
        p = f.reshape(b, h * w, c)
        return p.mean(1), p, (h, w)


class DeepCellMorphoAdapter(Adapter):
    """DeepCellMorpho (Nat Methods 2026) DINOv2 ViT-B/16, 5-channel Cell Painting input.
    Input policy (same as the JUMP-CP ChannelViT baseline): the 3 benchmark channels fill
    Cell-Painting channels 0-2, channels 3-4 are zero; each channel is min-max scaled per image
    (the authors' normalize_min_max_by_channel). Benchmark 224 crop, interpolated pos-embed."""

    def __init__(self, name: str):
        root = CODE / "DeepCellMorpho"
        pkg = types.ModuleType("deepcellmorpho"); pkg.__path__ = [str(root)]
        sys.modules.setdefault("deepcellmorpho", pkg)
        from deepcellmorpho.models.dinos import vision_transformer as vits
        self.name = name
        self.model = vits.vit_base(patch_size=16, img_size=480, init_values=1, ffn_layer="swiglu",
                                   block_chunks=0)  # vit_base fixes in_chans=5
        state = torch.load(NEW_MODELS[name] / WEIGHT_FILES[name], map_location="cpu", weights_only=False)
        state = state.get("teacher", state)
        # Released file = DINOv2 teacher: 'backbone.' prefix, 4 block chunks whose inner index is
        # already global (blocks.<chunk>.<i>), plus the SSL dino_head. The authors' loader uses
        # strict=False against unprefixed keys and therefore loads none of these tensors.
        import re
        state = {re.sub(r"^blocks\.\d+\.(\d+)\.", r"blocks.\1.", k[len("backbone."):]): v
                 for k, v in state.items() if k.startswith("backbone.")}
        _strict_load(self.model, state, name)
        self.embed_dim = 768

    def preprocess(self, pixels):
        x = pixels.float().clamp(0, 1)
        if x.shape[-1] != self.input_size or x.shape[-2] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear",
                              align_corners=False, antialias=True)
        lo = x.amin((2, 3), keepdim=True); hi = x.amax((2, 3), keepdim=True)
        x = torch.where(hi > lo, (x - lo) / (hi - lo).clamp_min(1e-7), x)
        return torch.cat([x, x.new_zeros(x.shape[0], 2, *x.shape[-2:])], dim=1)

    def tokens(self, x):
        f = self.model.forward_features(x)
        g = x.shape[-1] // 16
        return f["x_norm_clstoken"], f["x_norm_patchtokens"], (g, g)


def build_adapter(name: str) -> Adapter:
    if name in ("virchow", "mstar", "gpfm"):
        return TimmViTAdapter(name)
    if name in ("musk", "musk_native384"):
        return MuskAdapter(name)
    if name == "chief":
        return ChiefAdapter(name)
    if name.startswith("deepcellmorpho"):
        return DeepCellMorphoAdapter(name)
    raise KeyError(name)
