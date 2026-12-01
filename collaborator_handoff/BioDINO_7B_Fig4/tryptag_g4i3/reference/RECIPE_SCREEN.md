# TrypTag input-recipe screen (Addendum H; Dev/Cal only, 32 cells/construct, 3 seeds)

| Rank | Geometry | Intensity | Normalisation | Dev macro-AP (mean ± s.d.) | Dev LW top-1 | Cal macro-AP | Cal LW top-1 |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | 256 native window | 8-bit, round-1 windows | ImageNet **(selected)** | 0.621 ± 0.007 | 40.1% | 0.693 | 43.1% |
| 2 | 256 native window | float, pct phase/DNA + absolute mNG | ImageNet | 0.619 ± 0.003 | 42.1% | 0.683 | 43.1% |
| 3 | 440→256 | float, pct phase/DNA + absolute mNG | ImageNet | 0.619 ± 0.016 | 40.5% | 0.665 | 41.5% |
| 4 | 440→224 | 8-bit, round-1 windows | ImageNet (round 1) | 0.616 ± 0.009 | 40.7% | 0.661 | 41.6% |
| 5 | 256 native window | float, pct phase/DNA + absolute mNG | BioPano stats | 0.612 ± 0.009 | 41.4% | 0.682 | 42.3% |
| 6 | 440→224 | 8-bit, round-1 windows | BioPano stats | 0.609 ± 0.008 | 41.4% | 0.670 | 41.6% |
| 7 | 440→256 | 8-bit, round-1 windows | ImageNet | 0.608 ± 0.016 | 41.7% | 0.667 | 42.5% |
| 8 | 440 native (448) | 8-bit, round-1 windows | BioPano stats | 0.607 ± 0.023 | 41.1% | 0.672 | 41.6% |
| 9 | 440→224 | float, pct phase/DNA + absolute mNG | ImageNet | 0.607 ± 0.015 | 40.5% | 0.656 | 42.1% |
| 10 | 440 native (448) | float, pct phase/DNA + absolute mNG | BioPano stats | 0.606 ± 0.014 | 41.3% | 0.670 | 41.8% |
| 11 | 440 native (448) | 8-bit, round-1 windows | ImageNet | 0.603 ± 0.010 | 41.2% | 0.668 | 42.7% |
| 12 | 256 native window | 8-bit, round-1 windows | BioPano stats | 0.602 ± 0.019 | 41.7% | 0.660 | 42.6% |
| 13 | 440→256 | 8-bit, round-1 windows | BioPano stats | 0.601 ± 0.010 | 41.4% | 0.667 | 42.3% |
| 14 | 440→256 | float, pct phase/DNA + absolute mNG | BioPano stats | 0.597 ± 0.004 | 40.8% | 0.662 | 41.3% |
| 15 | 440→224 | float, pct phase/DNA + absolute mNG | BioPano stats | 0.596 ± 0.008 | 40.5% | 0.661 | 41.5% |
| 16 | 440 native (448) | float, pct phase/DNA + absolute mNG | ImageNet | 0.591 ± 0.016 | 41.3% | 0.663 | 41.3% |
| 17 | 256 native window | float, per-crop 1–99 pct (pretraining-like) | ImageNet | 0.584 ± 0.008 | 40.5% | 0.614 | 40.7% |
| 18 | 256 native window | float, per-crop 1–99 pct (pretraining-like) | BioPano stats | 0.567 ± 0.011 | 40.8% | 0.611 | 40.7% |
| 19 | 440→256 | float, per-crop 1–99 pct (pretraining-like) | BioPano stats | 0.556 ± 0.014 | 38.3% | 0.583 | 38.2% |
| 20 | 440→256 | float, per-crop 1–99 pct (pretraining-like) | ImageNet | 0.551 ± 0.006 | 37.9% | 0.584 | 38.2% |
| 21 | 440→224 | float, per-crop 1–99 pct (pretraining-like) | BioPano stats | 0.549 ± 0.011 | 37.7% | 0.588 | 37.7% |
| 22 | 440 native (448) | float, per-crop 1–99 pct (pretraining-like) | BioPano stats | 0.542 ± 0.006 | 38.5% | 0.590 | 39.8% |
| 23 | 440→224 | float, per-crop 1–99 pct (pretraining-like) | ImageNet | 0.541 ± 0.005 | 37.8% | 0.569 | 37.5% |
| 24 | 440 native (448) | float, per-crop 1–99 pct (pretraining-like) | ImageNet | 0.533 ± 0.010 | 38.8% | 0.578 | 38.6% |
