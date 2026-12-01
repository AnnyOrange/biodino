# TrypTag with BioDINO-7B — recommended path (G4_I3_IMG recipe, Hugging Face dataset)

This replaces the "download 3 TB from Zenodo and crop yourself" route in `../tryptag/` as the **recommended** way to run the
TrypTag experiment with your frozen 7B backbone. The inputs are the exact cells and the exact input recipe that gave our
final BioPano-L result, already cropped and packaged:

**Dataset: https://huggingface.co/datasets/annyorange/TrypTag-BioPano-G4I3** (public, CC BY 4.0, 829 shards, 765.8 GB,
2,761,482 cells, 12,435 constructs / 7,760 genes). Its README documents the recipe, labels, splits and protocol in detail.

## What is different from `../tryptag/` (round-1 recipe)

| | `../tryptag/` (round 1) | this folder (G4_I3_IMG) |
|---|---|---|
| Input data | raw Zenodo archives (~3 TB), cropped on the fly | pre-cropped 16-bit crops from the Hugging Face dataset (766 GB) |
| Crop | 440 px → resized to 224, 8-bit | **256×256 native window, no resizing**, 16-bit kept |
| Intensity | fixed 8-bit windows | phase/DNA per-crop 1–99 percentile; **mNG absolute window** `(x − field median)/4500` |
| Normalisation | ImageNet | ImageNet (also the best of {ImageNet, BioPano stats} on Dev) |
| Selection of the recipe | none (round-1 choice) | 24 recipes screened on Dev only, top 6 + round 1 re-run at full condition, joint rule on Dev (`reference/RECIPE_*.md`) |
| Seeds | 0 (main), 1, 2 | **10 seeds**, mean ± s.d.; 10-seed ensemble reported separately |

Use this folder for the 7B run. The older folder remains as the record of the round-1 protocol.

## Hard rules

1. **`student.fp8_enabled: false` in the backbone config.** `code/encode_cells.py` refuses to run otherwise (an earlier 7B evaluation was void because fp8 was left on).
2. Do not change the crop, intensity transform, normalisation, cell selection, splits, readout head or thresholds.
   Model choices on **Dev only**, thresholds on **Cal only**, **Test scored once per trained model**; report mean ± s.d. over seeds 0–9.
3. Run the pipeline once with BioPano-L and compare with `reference/` before the 7B run (see "Check first").

## Steps (details in the dataset README)

```bash
huggingface-cli download annyorange/TrypTag-BioPano-G4I3 --repo-type dataset --local-dir tryptag_g4i3   # 766 GB
cd tryptag_g4i3
# 1) per-cell features; parallelise with --shard-index / --num-shards across GPUs (PYTHONPATH must contain the dinov3 repo)
python code/encode_cells.py --shards 'cells/*/*.tar' --out features/ --checkpoint $CKPT_7B --config $CONFIG_7B --batch 32
# 2) pack for the readout
python code/pack_features.py --features features/ --labels metadata/labels.jsonl --out pack/
# 3) 10 seeds + Test + ensemble + bootstrap  (7B: 2 x 8192-dim features ≈ 90 GB -> GPUFLAG="" for memory-mapped features)
GPUFLAG="" bash code/run_protocol.sh
```
The dataset's `code/` is identical to this folder's `code/`.

## Check first (recommended)

Run steps 1–3 with the BioPano-L checkpoint and compare with `reference/`. With the 10 seeds, expect (Test, N = 1,558 genes):

| | Coverage | Precision | Recall | Node macro-AP |
|---|---:|---:|---:|---:|
| BioPano-L, 10 seeds (mean ± s.d.) | 99.2 ± 0.2% | 89.7 ± 0.3% | 75.2 ± 1.4% | 0.673 ± 0.011 |
| BioPano-L, 10-seed ensemble | 99.5% | 90.3% | 80.4% | 0.725 |

Per-seed values: `reference/seed*_overall.json`; per-localisation AUROC/AP with 95% CIs: `reference/per_localisation_test.csv`;
overall metrics per seed with raw counts: `reference/overall_metrics_by_seed.csv`.
A single seed is not a reliable check for whole-record (Complete) delivery — it varied between 0% and 18% coverage across our seeds; compare the overall metrics.

## Please send back

`runs/` (per seed: `run.json`, `*_records.json`, `*_overall.json`, `pred.npz`), `runs/eval/seed0_bootstrap.json`, the backbone checkpoint SHA256,
the backbone config (fp8 off), feature dimension, number of cells encoded, and all logs. No images or features are needed.

## Disclosures

- "Correct" means agreement with the TrypTag official expert annotation, not independent expert review. Calls finer than the official
  record (official only `nucleus`, model says `nucleoplasm`) cannot be judged; they are excluded from precision and counted in `unjudgeable`.
- The input recipe was chosen on Dev after the round-1 Test result had been scored once, so the recipe choice and the 10-seed ensemble are post-hoc.
- Test-set labels are public (they are the official TrypTag annotations); the protocol relies on you following the rules above.
