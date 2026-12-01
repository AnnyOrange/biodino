# TrypTag (*T. brucei* protein localisation): BioDINO-7B replication

> **Recommended path (2026-12): use `../tryptag_g4i3/`.** It runs the same experiment on a pre-cropped Hugging Face dataset
> (https://huggingface.co/datasets/annyorange/TrypTag-BioPano-G4I3, no 3 TB download) with the input recipe we finally selected
> (G4_I3_IMG: 256-px native crops, 16-bit, absolute mNG window) and reports 10 seeds. This folder documents the earlier round-1 protocol.


The goal is to rerun our Fig. 4 TrypTag main result with **your frozen 7B backbone**. Data, gene splits, cell sampling, readout head, model-selection rule and evaluation code are all locked; **only the backbone changes**. We use the same pipeline for our BioPano-L; its results are in `reference/`.

## What the experiment does

- **Task**: given images of a tagged cell line (construct = one gene × one tag end, N or C; up to 8 fields, **≤256 cells**), predict its localisation on the TrypTag official ontology (49 structural nodes, ancestors included), and output a localisation suggestion when confident.
- **Backbone frozen**: each cell has two inputs. Protein stream = mNG green only, `[0, mNG, 0]` (copied to RGB in the `pgray` variant); structural reference = `[phase, 0, DNA]`. The final layer's CLS + patch mean is taken (7B: 4096 + 4096 = 8192 dims).
- **Only a lightweight multiple-instance (MIL) readout head is trained**: per-cell projection → per-node attention pooling within each field plus the field mean → equal weighting across fields → node logits + whole-record template heads. **The training unit is one construct**, labelled with its official localisation record; there are no single-cell labels.
- **Gene-level split** (`data/gene_splits.csv`): all constructs, fields and cells of one gene go to the same set.

| Set | Genes | Constructs | Cells | Purpose |
|---|---:|---:|---:|---|
| Fit | 4,314 | 6,926 | ~1.54 M | train the readout head |
| Dev | 940 | 1,506 | ~0.33 M | early stopping, configuration selection |
| Cal | 948 | 1,521 | ~0.34 M | set delivery thresholds (incl. high-precision node thresholds) |
| **Test** | **1,558** | 2,482 | ~0.55 M | **scored once**, one construct per gene (fixed hash rule) |

## Hard rules (please follow strictly)

1. **The backbone config must have `student.fp8_enabled: false`.** `extract_v2.py` refuses to run when fp8 is on. Our earlier official 7B evaluation was entirely void because fp8 was left on.
2. **Do not change the code's hyperparameters, splits, cell sampling or thresholding.** Configuration selection uses **Dev only**; thresholds use **Cal only**. `records_v2.py` blinds Test by default; `orchestrate.py` scores Test once only after the selection is fixed. **Do not tune anything after looking at Test.**
3. **Run `check_inputs.py` and get "INPUT PIPELINE MATCHES" before full extraction.**
4. **Seed 0 is the pre-specified main result**; seeds 1 and 2 are only for stability.

## Directory layout

```
tryptag/
├─ code/        extraction, MIL, selection, evaluation, metrics, plotting scripts
├─ data/        gene splits, manifest, labels, ontology, download list, input reference, label-budget gene subsets
└─ reference/   our BioPano-L results (Fig. 4c CSV, seeds 0/1/2 records, selection, pre-registration)
```

## Step by step

Working directory below is `$ROOT` (any directory with enough space); `$TT` is this `tryptag/` package directory.

**0. Environment**: the dinov3 repository (must contain `dinov3/eval/bio_segmentation/model_utils.py:load_dinov3_backbone`), PyTorch + CUDA, numpy, scipy, scikit-learn, Pillow, PyYAML, matplotlib.

**1. Download data (~3.0 TB)**
- `data/tryptag_archives.csv`: 210 `<plate>_processed.zip` files (Zenodo URL, size, MD5, SHA256), into `$DATA/archives/`.
- `data/tryptag_metadata.csv`: `localisations.tsv`, `localisation_ontology.json`, into `$DATA/metadata/` (both files are also included in `data/`).
```bash
python $TT/code/verify_downloads.py --root $DATA            # size + MD5; add --sha256 for full SHA
```

**2. Prepare the working directory**
```bash
mkdir -p $ROOT && cp -r $TT/code $ROOT/code
cp $TT/data/{manifest_v2.jsonl,labels_v2.jsonl,ontology_nodes.json} $ROOT/ && cp -r $TT/data/budget_subsets $ROOT/
```
Use our `manifest_v2.jsonl` directly (it fixes which fields and cells each construct uses). To rebuild it yourself, run `code/build_manifest_v2.py --root $DATA --out <dir>` and compare gene/tag/split/fields line by line; they should be identical.

**3. Input consistency check (must pass)**
```bash
python $ROOT/code/check_inputs.py --manifest $ROOT/manifest_v2.jsonl --archives-dir $DATA/archives
# expected: 40 fields identical, 0 mismatched  -> INPUT PIPELINE MATCHES
```

**4. Extract frozen features (most expensive step)**: 8 GPUs, one shard each:
```bash
cd $ROOT
for g in 0 1 2 3 4 5 6 7; do
  python code/extract_v2.py --manifest manifest_v2.jsonl --out features --gpu $g --shard $g --nshards 8 \
     --repo $DINOV3_REPO --ckpt $CKPT_7B --config $CONFIG_7B --archives-dir $DATA/archives --batch 64 &
done; wait
```
- Output: `features/<plate>.npz` (`pgray`, `pgreen`, `ref`: 8192-dim each, fp16, + `keys`); `features/DONE_shard*` when finished. Resumable (finished plates are skipped).
- Scale: ~2.78 M cells × 3 forward passes. Features take ~140 GB on disk.
- I/O: each field image is ~23 MB compressed. On our machine a shared HDD at ~100 MB/s took ~4 h; with SSD/fast storage it will be much faster.
- Reduce `--batch` if GPU memory is short.

**5. Pack** (one stream at a time; peak RAM ~100 GB)
```bash
python code/mil_v2.py pack --labels labels_v2.jsonl --features features --out pack256
```

**6. Select, train, evaluate (one command)**
```bash
python code/orchestrate.py --root $ROOT --pack pack256 --tag s256_7b --feat-on-gpu --max-cells 256
```
It runs, in order:
1. A 40-configuration Dev grid: M0/M1/M2 × two protein inputs × weight decay × dropout × template weight.
2. Selection by the pre-specified rule: highest Dev whole-record (location + weak) coverage at ≥90% acceptance; ties broken by Dev macro-AP.
3. Seeds 1 and 2 for the selected configuration, plus a 3-seed ensemble check (kept only if it wins on Dev).
4. 10% / 25% label budget, 10 nested draws each (`budget_subsets/`).
5. Test scored once.
6. Plots.

`runs_s256_7b/DONE` is written at the end.

`--feat-on-gpu` loads the features into GPU memory. With M2's two streams at 8192 dims that is ~90 GB per process, which fits on B200/H200; on 80 GB cards drop `--feat-on-gpu` (much slower, reads from memmap).

**7. Overall metrics (Fig. 4c)**
```bash
CFG=$(python -c "import json;print(json.load(open('runs_s256_7b/SELECTION.json'))['choice'].replace(':','_'))")
python code/overall_metrics.py --root $ROOT --runs runs_s256_7b/${CFG}_s0 runs_s256_7b/${CFG}_s1 runs_s256_7b/${CFG}_s2 --out fig4c_overall_metrics_7b.csv
```

## Please send back (no images or features needed)

- `runs_s256_7b/` (SELECTION.json, SUMMARY.json, `*/run.json`, `*/records_dev.json`, `*/records_final.json`; `pred.npz` too if possible, ~15 MB per run)
- `fig4c_overall_metrics_7b.csv`, `runs_s256_7b/figures/`
- Output of `check_inputs.py`, `features/*.npz` count and `pack256/pack.json`, logs (`logs/`)
- Backbone details: checkpoint SHA256, config file (confirm fp8 off), number of blocks / dimension

## Reference: our BioPano-L (frozen, ≤256 cells, seed 0)

| Metric (Test 1,558 genes) | BioPano-L |
|---|---:|
| Overall coverage | 98.8% (95% CI 98.2–99.4) |
| Overall precision | 90.9% (89.6–92.0); 3 seeds 89.8 ± 1.1 |
| Overall recall | 74.3% (72.5–76.1); 3 seeds 74.7 ± 1.0 |
| Node macro-AP (nodes with ≥10 Test positives) | 0.673 |
| Location-only complete record: acceptance / coverage | 88.6% / 18.0% |
| Label budget node AP (10% / 25% / 100%) | 0.43 / 0.52 / 0.67 |

Selected configuration: `M2:pgreen:1e-2:0.1:0.5` (dual-stream MIL, green-only protein input). Details in `reference/BioPano_L_tables.md` and `reference/PREREGISTRATION_v2_BioPano.md`.

## One difference from our run (decided in advance)

For BioPano we first picked the configuration on a 32-cell screening dataset, then retrained on the 256-cell features. That screening dataset came from an older cache that no longer exists. **For 7B, the configuration is selected directly on the 256-cell features with the same Dev rule.** Selection still uses Dev only and does not affect Test fairness.

## Notes

- "Correct" means agreement with the TrypTag official expert annotation. Suggestions finer than the official record (official only `nucleus`, model gives `nucleoplasm`) cannot be judged and are excluded from precision; their count is in `records_final.json`.
- Second-round LoRA and the decoder redesign are post-hoc improvements and are **not part of this replication**.
