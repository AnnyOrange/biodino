# BioDINO-7B: Fig. 4 replication package (TrypTag / QPI / EmbryoNet)

Packaged 2026-11-24. Purpose: rerun our three Fig. 4 out-of-distribution / scientific-application experiments with **your frozen ViT-7B backbone** (DINOv3 architecture, 40 blocks, 4096 dims, patch 16, loaded with `dinov3.eval.bio_segmentation.model_utils.load_dinov3_backbone(ckpt, config_yaml)`).
**Data, splits, preprocessing, readout heads, hyperparameters and evaluation code are all identical to ours; only the backbone changes.** Each subdirectory includes our BioPano-L reference results, so the numbers can be compared directly.

> **This GitHub copy contains code and documentation only.** Download the raw images yourself from the public sources listed in each experiment's README. Each experiment's `data/` (locked manifests and splits, download checksums, input reference hashes, MorphoGenie baseline features) and `reference/` (official EmbryoNet predictions, our reference scores) are not in git; we deliver them separately (full package `BioDINO_7B_Fig4_20261124/` with `SHA256SUMS`). Put them under the matching `tryptag/`, `qpi/`, `embryonet/` directory; the code reads them by relative path. **Start with [COLLABORATOR_GUIDE.md](COLLABORATOR_GUIDE.md) (Chinese).**

## Common rules for all three experiments

1. **The 7B config must have `student.fp8_enabled: false`.** All three feature-extraction / training entry points check this and refuse to run if it is on. (Our earlier official 7B evaluation was entirely void because fp8 was left on.)
2. **Run each experiment's input check before full runs**, and only start once it passes: TrypTag `check_inputs.py`, QPI `verify_qpi_data.py` + `check_scoring_reproduces.py`, EmbryoNet `check_inputs.py`.
3. **Do not change any hyperparameter, split or threshold.** Model / epoch selection uses only the validation set (Dev / validation); thresholds use only the calibration set (Cal, TrypTag only); Test / test is scored once only. **Do not tune anything after seeing test results.**
4. **Use only the fixed final-layer / fixed-layer rule.** TrypTag and QPI use the final block's CLS + patch mean. EmbryoNet takes blocks 19, 29 and 39 by relative depth (ViT-L used 11/17/23); this is fixed in the code.
5. **Data are downloaded from public sources** (download lists with checksums are in each subdirectory). This package contains no model weights.

## The three experiments

| | TrypTag (`tryptag/`) | QPI (`qpi/`) | EmbryoNet (`embryonet/`) |
|---|---|---|---|
| **Scientific question** | In a species absent from pretraining (*T. brucei*), can the model give expert-level protein-localisation suggestions? | In label-free quantitative phase imaging (a modality absent from pretraining), can it read cell type / cell cycle? | Can it identify zebrafish-relative (medaka, stickleback) embryo developmental phenotypes from time-lapse images? |
| **Data source** | Zenodo, 210 processed archives (~3.0 TB) + annotation tables | figshare MorphoGenie (~8.8 GB) | KonDATA EmbryoNet BagIt archives |
| **Backbone** | Frozen | Frozen | Frozen (runs online each epoch) |
| **What is trained** | MIL readout head (≤256 cells per construct) | Depth-3 decision tree + logistic regression | Time-conditioned attention-pooling head (`frozen_attn_reg`) |
| **Model selection** | 40-config grid, selected on Dev; Cal sets thresholds | No selection (fixed C=1, depth 3) | Validation set selects the epoch, then 3 seeds (17/23/42) |
| **Main metrics** | Overall coverage / precision / recall; node macro-AP; whole-record acceptance–coverage; label budget | Macro-F1 (CCy, LC); LC label-budget curve (20 draws) | Accuracy / macro-F (8view/track; early / late frames); medaka label budget 5–100 % (supplement, `embryonet/LABEL_BUDGET.md`) |
| **BioPano-L reference** | 98.8% / 90.9% / 74.3%; node AP 0.673 | LC linear 0.969; LC 5% labels 0.912 ± 0.010; CCy linear 0.640 | Medaka 0.878 ± 0.036 / 0.799; stickleback 0.906 / 0.854 |
| **Baseline in the same table** | — (no external FM baseline) | Four MorphoGenie VAEs (features shipped) | Official EmbryoNet (predictions shipped) |
| **Estimated 7B compute** | Heaviest: ~2.8 M cells × 3 forward passes, plus downloading 3 TB | Small: ~8.7k main images (+ ~59k supplementary) | Medium-heavy: online forward every epoch, ~25 H100 GPU-hours (estimate) |
| **Detailed steps** | `tryptag/README.md` | `qpi/README.md` | `embryonet/README.md` |

All compute estimates are rough figures from our ViT-L runs and have not been measured on a 7B.

**TrypTag update (2026-12):** the recommended TrypTag route is now `tryptag_g4i3/` — a pre-cropped public Hugging Face dataset
(https://huggingface.co/datasets/annyorange/TrypTag-BioPano-G4I3, 766 GB, CC BY 4.0) with the final input recipe (G4_I3_IMG), 10 seeds and
reference results. It replaces the 3 TB Zenodo download described in `tryptag/` (kept as the record of the round-1 protocol).

## Checks already done on our side

- **TrypTag**: the packaged code passes the input check on our data (40/40 fields identical); pack → train → Dev selection ran end to end on a 24-plate subset; the overall-metrics script reproduces our Fig. 4c numbers exactly.
- **QPI**: rescoring with our shipped BioPanorama features reproduces our results (main table 620/620 rows identical; the LC 20-draw mean differs by at most 0.0003; per-draw scores are not bit-stable between sessions, so the per-draw tolerance is 0.005).
- **EmbryoNet**: rescoring the shipped official and ViT-L predictions reproduces our report row by row (medaka 8view/track 0.878 ± 0.036 / 0.799; official 0.781 / 0.730); 54 crop images match pixel-hash by pixel-hash.
- **Not yet run end to end with a real 7B**: GPU memory and runtime must be measured on your side.

## Please send back

The result files, reference-check output, logs and backbone details (checkpoint SHA256, config with fp8 confirmed off) listed in each subdirectory's README. Images and features do not need to be returned.

## Disclosures (please keep them when reporting)

- **TrypTag**: "correct" means agreement with the official TrypTag expert annotation, not independent expert review. Second-round LoRA results are not part of this replication.
- **QPI**: this is a paired comparison on the split from MorphoGenie's released example code, not a reproduction of the paper's Fig. 6b. CCy was a qualified / negative result for BioPano.
- **EmbryoNet**: the attention-pooling head was redesigned after we had seen the stickleback test results (post-hoc). On stickleback the official model beats ours.
- This package contains our BioPano-L **outputs** (QPI features, EmbryoNet/TrypTag predictions and evaluation records), used only to verify your environment. It contains no weights.

The full package's `SHA256SUMS` covers every file, including `data/` and `reference/`.
