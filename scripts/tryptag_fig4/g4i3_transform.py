"""G4_I3_IMG input transform for TrypTag cells (exactly as used in the BioPano evaluation).

Input: raw 16-bit crop [3, 256, 256] (phase, mNG, DNA) and the field statistic `mng_field_median`.
  phase, DNA : per-crop 1-99 percentile rescale to [0, 1] (percentiles estimated on every 4th element of the flattened crop)
  mNG        : absolute window (x - mng_field_median) / 4500, clipped to [0, 1]
Model inputs (ImageNet mean/std normalised, 256 x 256, no resizing):
  protein stream   = [0, mNG, 0]
  reference stream = [phase, 0, DNA]
"""
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MNG_WINDOW = 4500.0


def _pct(x):  # x [n, c, h, w] float
    n, c = x.shape[:2]; flat = x.reshape(n, c, -1)
    q = torch.quantile(flat[:, :, ::4], torch.tensor([0.01, 0.99], device=x.device), dim=2)
    lo, hi = q[0][..., None, None], q[1][..., None, None]
    return ((x - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)


def g4i3_streams(raw, mng_field_median):
    """raw: float tensor [n, 3, 256, 256] of 16-bit counts; mng_field_median: tensor [n]. Returns (protein, reference), normalised."""
    p = _pct(raw)
    mg = ((raw[:, 1:2] - mng_field_median.view(-1, 1, 1, 1)) / MNG_WINDOW).clamp(0, 1)
    z = torch.zeros_like(mg)
    m = torch.tensor(IMAGENET_MEAN, device=raw.device).view(1, 3, 1, 1); s = torch.tensor(IMAGENET_STD, device=raw.device).view(1, 3, 1, 1)
    prot = (torch.cat([z, mg, z], 1) - m) / s
    ref = (torch.cat([p[:, 0:1], z, p[:, 2:3]], 1) - m) / s
    return prot, ref
