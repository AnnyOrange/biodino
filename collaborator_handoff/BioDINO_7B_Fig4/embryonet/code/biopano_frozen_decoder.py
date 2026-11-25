"""BioPanorama frozen backbone + time-conditioned token decoder (EmbryoNet Fig. 4, v2).

Standalone copy of the model code used by train_v2.py (modes frozen_meanfilm, frozen_attn,
frozen_attn_reg, hplus_frozen_*). The classes below are identical to train_v2.py; only the
wrapper `FrozenBioPanoClassifier` collects them in one place.

Handoff copy: reference only (train_v2.py does not import it). Added the
'biodino7b_frozen_attn_reg' entry; for a 40-block 4096-d ViT-7B the token layers are
layers_for(40) = (19, 29, 39) (0-indexed) and the head has 8,305,155 parameters (3 classes).

Input   : one embryo box crop resized to 256 x 256 (no center crop), RGB, normalized with the
          backbone's own training statistics (crops.rgb_mean / crops.rgb_std of its config).
          Time t = frame number / number of files in the image folder (released C++ findAge()).
Backbone: frozen BioPanorama ViT (L lw5 79543: 24 blocks, 1024-d; H+ HR 22447: 32 blocks, 1280-d),
          kept in eval mode, run under no_grad.
Decoder : patch tokens from blocks d/2, 3d/4 and d (L: 12/18/24, 1-indexed) + final CLS;
          Fourier time embedding -> FiLM on every token and on CLS; pooling by 4 time-conditioned
          learned queries (attention) or by the token mean; classifier on [pooled, CLS, time].
Training: AdamW, effective batch 64 (32 x 2 accumulation), 5 % warmup + cosine over 100 epochs,
          grad clip 1.0, bf16 autocast, flips + 90 degree rotations; epoch selected on the internal
          validation split by macro-F1 (ties: lower cross entropy), patience 15 (8 for *_reg, H+).
          Head lr / dropout / weight decay: mean & attn 3e-4 / 0.1 / 0.05, attn_reg 1e-4 / 0.3 / 0.1.
Test    : single view and the mean of the eight flip/rotation views of the released EmbryoNet
          classifier (`eight_views`, verified pixel-identical to the official cv2 order).
"""
import math

import torch
from torch import nn

# mode -> (backbone, pool, head lr, dropout, head weight decay), as in train_v2.TOKEN_MODES
DECODER_CONFIGS = {
    'frozen_meanfilm': ('l_lw5_79543', 'mean', 3e-4, .1, .05),   # validation-selected (medaka)
    'frozen_attn': ('l_lw5_79543', 'attn', 3e-4, .1, .05),
    'frozen_attn_reg': ('l_lw5_79543', 'attn', 1e-4, .3, .1),
    'hplus_frozen_attn': ('hplus_hr_22447', 'attn', 3e-4, .1, .05),
    'hplus_frozen_meanfilm': ('hplus_hr_22447', 'mean', 3e-4, .1, .05),
    'biodino7b_frozen_attn_reg': ('biodino7b', 'attn', 1e-4, .3, .1),
}


def eight_views(x):
    # Same order as the released EmbryoNet generateFlippedImages()/prepare_image():
    # identity, flip(0)=vertical, flip(1)=horizontal, flip(-1), rotate CW, rotate CCW,
    # flip(CCW, 1), rotate(flip(x, 1), CCW). Tensors are N,C,H,W.
    v, h = (-2,), (-1,)
    ccw = torch.rot90(x, 1, (-2, -1))
    return [x, x.flip(v), x.flip(h), x.flip((-2, -1)), torch.rot90(x, -1, (-2, -1)), ccw,
            ccw.flip(h), torch.rot90(x.flip(h), 1, (-2, -1))]


class TimeEmbedding(nn.Module):
    def __init__(self, dim, frequencies=8):
        super().__init__()
        self.register_buffer('freq', math.pi * 2.0 ** torch.arange(frequencies), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(2 * frequencies + 1, 128), nn.GELU(), nn.Linear(128, dim))

    def forward(self, t):
        t = t.float()[:, None]
        angles = t * self.freq
        return self.mlp(torch.cat((t, angles.sin(), angles.cos()), dim=1))


class TimeTokenHead(nn.Module):
    """Multi-layer patch tokens + CLS, time FiLM, attention (or mean) pooling."""
    @staticmethod
    def layers_for(depth):  # half, three quarters and last block (L: 11,17,23; H+: 15,23,31)
        return (depth // 2 - 1, 3 * depth // 4 - 1, depth - 1)

    def __init__(self, embed_dim, classes, depth, pool='attn', dim=384, queries=4, dropout=.1):
        super().__init__()
        self.pool = pool
        self.LAYERS = self.layers_for(depth)
        self.layer_norms = nn.ModuleList(nn.LayerNorm(embed_dim) for _ in self.LAYERS)
        self.proj = nn.Sequential(nn.Linear(embed_dim * len(self.LAYERS), dim), nn.LayerNorm(dim))
        self.cls_proj = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, dim))
        self.time = TimeEmbedding(dim)
        self.film = nn.Linear(dim, 4 * dim)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        pooled = dim
        if pool == 'attn':
            self.queries = nn.Parameter(torch.randn(queries, dim) * .02)
            self.query_time = nn.Linear(dim, dim)
            self.attn = nn.MultiheadAttention(dim, 8, dropout=dropout, batch_first=True)
            pooled = queries * dim
        self.classifier = nn.Sequential(nn.LayerNorm(pooled + 2 * dim), nn.Linear(pooled + 2 * dim, 256),
                                        nn.GELU(), nn.Dropout(dropout), nn.Linear(256, classes))

    def forward(self, layers, time):
        patches = torch.cat([ln(p.float()) for ln, (p, _) in zip(self.layer_norms, layers)], dim=-1)
        tokens = self.proj(patches)
        cls = self.cls_proj(layers[-1][1].float())
        e = self.time(time)
        g_tok, b_tok, g_cls, b_cls = self.film(e).chunk(4, dim=-1)
        tokens = tokens * (1 + g_tok[:, None]) + b_tok[:, None]
        cls = cls * (1 + g_cls) + b_cls
        if self.pool == 'attn':
            q = (self.queries[None] + self.query_time(e)[:, None]).expand(len(tokens), -1, -1)
            pooled = self.attn(q, tokens, tokens, need_weights=False)[0].flatten(1)
        else:
            pooled = tokens.mean(1)
        return self.classifier(torch.cat((pooled, cls, e), dim=1))


class FrozenBioPanoClassifier(nn.Module):
    """Frozen BioPanorama encoder + TimeTokenHead. `encoder` is a DINOv3 ViT loaded with
    dinov3.eval.bio_segmentation.model_utils.load_dinov3_backbone(ckpt, config, freeze=True)."""

    def __init__(self, encoder, classes, pool='mean', dropout=.1, seed=17):
        super().__init__()
        self.encoder = encoder
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.head = TimeTokenHead(encoder.embed_dim, classes, len(encoder.blocks), pool=pool, dropout=dropout)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()  # frozen backbone always in eval (no drop-path)
        return self

    def forward(self, image, time):
        with torch.no_grad():
            layers = self.encoder.get_intermediate_layers(image, n=list(self.head.LAYERS),
                                                          reshape=False, return_class_token=True)
        return self.head(layers, time)

    @torch.no_grad()
    def predict_8view(self, image, time):
        return torch.stack([self(v, time).float().softmax(1) for v in eight_views(image)]).mean(0)
