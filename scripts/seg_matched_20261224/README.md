# Frozen-backbone linear segmentation on official splits (Fig. 3, 12 models)

- `seg_matched_official_20261224.py`: datasets on official splits, encoders (each model's own normalisation, fp32 weights), feature extraction, linear head training and scoring.
- `seg_matched_v2_fast.py`: round 2. Last layer or four layers, LR/WD and grid chosen on validation.
- `seg_fixed_v3_20261225.py`: round 3, used for the figure. One fixed recipe for all 12 models: last layer, dense token grid (36/37/55), official train to official test, no validation set, 20 epochs, batch 32, 5 seeds. LR/WD per dataset are the best last-layer values of BioPano in round 2 and are applied unchanged to every model. It calls the extraction, training and scoring functions of the two files above.

Run every host from the same commit: `python seg_fixed_v3_20261225.py --model <name> --datasets <...> --cache <dir> --out <dir>` with `SEG_ROOT` set to the repository root. The two 7B models also need `--checkpoint` and an `evalfp32` `--config`.
