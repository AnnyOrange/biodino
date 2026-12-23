# FM14 and 2026 FM ID/OOD five-seed fleet plan (2026-10-19)

## Execution checkpoint: 15:12 UTC

| Work | Validated progress | Result |
| --- | --- | --- |
| FM14 ID LC25000 | 14/14 model cells have five seeds | `outputs/02_eval_runs/fm14_lc25000_multiseed_20261016/seed_summary.csv` |
| FM14 ID clustering | 84/84 model-dataset cells have five seeds | `outputs/02_eval_runs/fm14_retrieval_multiseed_20261016/seed_summary.csv` |
| FM14 ID detection | 42/42 model-dataset cells have five seeds; 84/84 added results | `outputs/02_eval_runs/fm14_detection_multiseed_20261016/seed_summary.csv` |
| FM14 ID segmentation | 252/252 model-dataset-budget cells have five seeds; 504/504 added results | `outputs/02_eval_runs/fm14_segmentation_five_seed_20261019/seed_summary.csv` |
| FM14 ID RxRx3-core | 14/14 model cells have five clustering seeds | `outputs/02_eval_runs/fm14_rxrx3_five_seed_20261019/seed_summary.csv` |
| New-FM ID LC25000 | 4/4 model cells have five seeds | Per-model `linear/lc25000_seed_summary.csv` under `outputs/02_eval_runs/new_fm_v4_matched_20261016/` |
| New-FM ID detection | 12/12 model-dataset cells have five seeds; 24/24 added results | `outputs/02_eval_runs/new_fm_v4_matched_20261016/detection_seed_summary.csv` |
| New-FM ID clustering | 24/24 model-dataset cells have five seeds | `outputs/02_eval_runs/new_fm_v4_matched_20261016/clustering_seed_summary.csv` |
| New-FM ID segmentation | 80/80 model-dataset-budget cells have five seeds; 160/160 added results | `outputs/02_eval_runs/new_fm_v4_matched_20261016/segmentation_seed_summary.csv` |
| New-FM ID RxRx3-core | 4/4 model cells have five clustering seeds | `outputs/02_eval_runs/new_fm_v4_matched_20261016/rxrx3_seed_summary.csv` |
| 25-model ID/near-ID and OOD survey | Withdrawn 2026-10-21; generated files deleted | Ineligible for paper figures or formal v4 results |
| Five-seed OOD group probes | Withdrawn 2026-10-21 because seeds changed test groups | Fixed-test reruns required for any retained task |

These counts cover the listed stochastic ID probes only. Fixed-split deterministic linear components are not
repeated as nominally independent seeds. Formal v4 CTC and the formal v4
X-ray/cryo cells remain `BLOCKED_PROTOCOL` in the model index. The withdrawn
survey and its changing-test-set probes provide no formal evidence.

The selected 20TB candidate is Route2 ck74663, based on 9 wins versus 5
for ck80031 across 14 matched, completed unified-v4 classification,
regression, and retrieval cells. The 20TB candidate comparison has incomplete
cell coverage; this is a matched-cell selection, not a full-suite aggregate.
The 24-domain survey and five-seed OOD probes were subsequently withdrawn;
their scores must not support checkpoint selection or a paper comparison.

RSNA bone-age image `5261.png` (survey index 289) has a truncated PNG stream:
the local file is exactly 393,216 bytes and lacks an IEND chunk. The original
archive is absent locally. All 25 models exclude this same input, so matched
coverage is 507/508; do not silently decode the partial image.

At ~12:49-13:07 UTC, deepcad's 400 GiB per-user memory cgroup triggered
multiple OOM kills as concurrent cached segmentation heads loaded 10-20 GiB
each in host RAM. The A100 0/3/4/7 training ranks later returned and use
about 29.5 GiB VRAM per card. Its A100 1/2/5/6 can be below the 60% VRAM
target while this memory limit prevents admitting more large-cache tests.
The affected heads were moved to `3090-qi` and `cpu2`; no allocation-only
workloads were used to inflate the VRAM reading. Real inference on `3090-qi`
GPUs 0/3/4 exceeded 60% VRAM during RxRx3 extraction. Cached dense heads
used large host RAM but little VRAM, so the 60% floor was not met on every
card, and five simultaneously active tests per card were not sustained; at
14:37 UTC deepcad's user cgroup again approached its 400 GiB limit.
Three PanNuke JSON files damaged by duplicate concurrent writers were retained
with `.invalid-20261019-concurrent-write` suffixes and individually rerun.
The new-FM segmentation entry now takes a per-model/dataset/split file lock.
All 400 new-FM segmentation result files pass JSON and best-head validation.

## Scope and pre-launch evidence

The model matrix is FM14 (14 encoders), DistillPath, MorphEm,
GenBio-PathFM, and OpenPath (4 public encoders), plus HS6 1TB S+/B/L/H+,
5TB L, and a unified-v4-selected 20TB L checkpoint for the requested OOD
comparison. RudolfV-2 has no available local checkpoint and is outside
this launch.

| Group | Test component | Current evidence | Five-seed work |
| --- | --- | --- | --- |
| FM14 ID | v4 detection proxy, 3 datasets | 42/42 model-dataset cells have seeds 0-2 | Add seeds 3-4: 84 probe runs |
| FM14 ID | LC25000 classification split | 14/14 models have seeds 0-2 | Add seeds 3-4: 28 split runs |
| FM14 ID | clustering, 6 existing datasets | 84/84 cells have seeds 0-2 | Add seeds 3-4: 168 KMeans runs |
| FM14 ID | other v4 fixed-split linear and retrieval tests | Historical results exist; seed coverage varies by component | Audit first; keep test IDs fixed for every stochastic training seed |
| FM14 ID | segmentation, E20/E50 and PanNuke rotations | Historical three-seed runs need a manifest-level audit | Reuse caches and fill each eligible cell to seeds 0-4 |
| FM14 OOD | 24 sampled domains | Withdrawn 2026-10-21 | Do not reuse; run the locked formal X-ray/Cryo protocol |
| New FM ID | 29 v4 linear datasets | 29/29 per public model after shard merge | Audit seed semantics; LC25000 split repeats where valid |
| New FM ID | detection proxy, 3 datasets | 9/9 seed runs per model (seeds 0-2) | Add seeds 3-4: 24 probe runs |
| New FM ID | retrieval/clustering | 6/7 datasets per model, clustering seeds 0-2 | Add RxRx3-core, then clustering seeds 3-4 where defined |
| New FM ID | segmentation, E20/E50 | 60/60 runs for each of the four models; GenBio BBBC038 preflight finished | Extend eligible cells to seeds 3-4 |
| New FM OOD | 24 sampled domains | Withdrawn 2026-10-21 | Do not launch; use locked formal X-ray/Cryo selection |
| HS6 OOD | sampled domains | Withdrawn 2026-10-21 | Do not reuse survey features or scores |
| HS6 20TB OOD | Route2 ck47823 provisional survey | Withdrawn 2026-10-21 | Do not use survey for checkpoint selection; use formal protocol after independent checkpoint choice |

The already enumerated five-seed ID additions are 280 FM14 detection,
LC25000, and clustering runs, 24 new-FM detection runs, and 160 new-FM
segmentation runs (4 models x 20 dataset-budget cells x 2 seeds): 464 runs
before the FM14 segmentation audit, RxRx3, and other eligible probes. The
new-FM domain survey adds up to 96 model-domain feature-extraction cells;
selecting a new 20TB best adds up to 24 more.
These units vary greatly in duration; the count alone cannot establish a
three-hour ETA.

The 24-domain survey consists of 10 ID/near-ID controls, 4 technology-OOD
candidates, 3 spectral-OOD candidates, 6 technology-stress domains, and
cryo-EM as 1 method-shift domain. Feature extraction is deterministic. Five
copies of the same frozen feature vector are not five independent seeds.
For FILM and radiographs, seed 0-4 will control a documented group-safe
training/probe split or stochastic head. For tiny or unlabeled domains
(RIED, donor-confounded DHM, raw FPM, PXCT without target labels, and the
small spectral subsets), retain descriptive features and group-aware
uncertainty; do not manufacture five independent classification results.
BioSR is an overlapping ID control and must never count as clean OOD.

The official v4 X-ray/cryo OOD cells are marked `BLOCKED_PROTOCOL` in the
v4 model index. The 24-domain frozen-feature survey is a separate
exploratory protocol; completing it does not clear the official v4 gate.
CTC and RxRx3 are also separate ID completion items, not substitutes for
the technology survey.

## Card allocation

Recheck all GPUs immediately before launch. The snapshot below is a
placement preference, not a reservation. Existing training and evaluation
workers retain priority.

| Host | GPU preference | Assigned work |
| --- | --- | --- |
| Local `server` (`5090-zxr` scheduler label) | 5090 GPUs 4-7 when free | FM14 ID seed 3-4, FM14/HS6 eligible OOD probes, and 20TB best survey if required |
| `3090-qi` | 3090 GPUs 2, 5, 6, 7 when free | DistillPath/MorphEm RxRx3 and detection seed 3-4; parallel new-FM survey workers after adapter validation |
| `deepcad` | A100 GPUs 1, 2, 5, 6 when free | GenBio/OpenPath RxRx3 and new-FM OOD cube extraction |
| `cpu1`-`cpu21` fleet | Prefer `cpu9` first; admit other accessible, free 3090 cards | Light FM14 probes, cached-feature clustering and overflow; workers already attached to another queue are not preempted |

Initial five-unit GPU bundles, subject to the launch-time card check:

| GPU | First five active units on admission |
| --- | --- |
| Local 5090 4 | FM14 detection model-dataset-seed cells |
| Local 5090 5 | FM14 segmentation dataset-budget-seed cells |
| Local 5090 6 | FM14 LC25000 model-split-seed cells |
| Local 5090 7 | FM14/HS6 eligible OOD probe and ID-control cells; selected 20TB survey if required |
| `3090-qi` 2, 5 | DistillPath and MorphEm detection/RxRx3 cells, respectively |
| `3090-qi` 6, 7 | DistillPath and MorphEm new-domain extraction cells, respectively |
| `deepcad` A100 1, 2 | GenBio and OpenPath segmentation/RxRx3 cells, respectively |
| `deepcad` A100 5, 6 | GenBio and OpenPath new-domain extraction cells, respectively |

One bundle is five distinct cells from the named queue, not five copies of
the same image or five arbitrary model replicas. If a queue has fewer than
five ready cells, draw compatible cells from the next queue or leave the
card out of the admitted fleet. `cpu9` is overflow only after confirming
its GPU and current owner; CPU-only clustering does not justify admitting
its GPU. Each GPU gets a single encoder worker with five in-flight cells
where memory requires sharing model weights.

At the 2026-10-19 11:15 UTC snapshot, local GPUs 4-7 were free;
`3090-qi` GPUs 2/5/6/7 were at 0% utilization; `deepcad` GPUs 1/2/5/6
were not training (GPU 5 had the already launched GenBio BBBC038 probe).
Other cards were occupied or had active dispatch workers. The alias
`5090-zxr` does not resolve by SSH from this shell; local `server` is the
8x5090 node used by that scheduler label. `cpui` is not a resolvable host;
the SSH inventory contains `cpu1` through `cpu21`.

## Five tests per GPU and memory target

Each admitted GPU must have at least five **active test units**. A test
unit is one distinct model-dataset-seed/probe-budget cell; pending queue
entries do not count. Heavy encoders must be loaded once per GPU and shared
by five in-flight units through a batched feature worker. Five independent
copies of GenBio or OpenPath on a 24 GB card are not an acceptable launch.
CPU-only KMeans or bootstrap tasks do not count toward GPU occupancy.

For GPUs actively extracting features or fitting dense heads, target
65-85% device-memory use by this campaign, measured after subtracting the
prelaunch baseline. The strict 60% floors are 19,565 MiB on a 32,607 MiB
5090, 14,746 MiB on a 24,576 MiB 3090, and 24,577 MiB on a 40,960 MiB
A100. Raise the real microbatch or
number of compatible shared-encoder test units to reach the target; never
allocate dummy tensors. Stop admission below 10% free VRAM, on an OOM, or
if another owner's workload starts on the card. Report active unit count,
campaign VRAM, total VRAM, throughput, and failures per card every 5 min.
If a large-model card cannot hold five real units safely, move its units
to an A100/5090 card and mark the 3090 card ineligible for this campaign.

## Three-hour execution window

`T0` begins after the adapter, output manifest, and scheduler pass a smoke
test. The first 15 minutes admit one card of each GPU class and measure
completed units/minute and peak memory. By minute 30, fill all eligible
cards to five active units and 65-85% campaign VRAM. Reserve the final
20 minutes for retries, matched-coverage audit, seed summaries, and the
result report. At minute 15 calculate ETA from **remaining measured units /
observed aggregate throughput**; if ETA exceeds the remaining window,
publish the measured ETA and the exact unfinished cells rather than
calling the run complete.

Seed identity is fixed to 0-4 across models. Frozen features are cached
once per model/manifest row with model asset hash and preprocessing version.
Seeds affect only documented split/probe/KMeans randomness. Use the same
patient/acquisition/donor group boundaries across models. Run output paths
are disjoint by model, dataset, budget, and seed; writes are atomic and
resumable. A cell counts as complete only with a validated result file,
finite metric, matching protocol and split fingerprint, and no train/test
group overlap.

The three-hour window is a performance target, not a promise. In
particular, dense E50 five-seed coverage and unimplemented new-FM OOD
adapters must pass the 15-minute throughput gate before a finish time can
be stated. The completed serialized GenBio BBBC038 work was a preflight run and
does not establish that the five-unit/card fleet requirement has been met.

## Result locations and admission checks

- FM14 ID seed summaries: `outputs/02_eval_runs/fm14_*_multiseed_20261016/`.
- New-FM v4 components: `outputs/02_eval_runs/new_fm_v4_matched_20261016/`.
- The sampled new-domain input and FM14 survey outputs were withdrawn and
  deleted on 2026-10-21. Formal OOD uses the fixed v4 selection documented in
  `outputs/02_eval_inputs/formal_v4/fm18_ood_selection_20261021.json`.
- Before launch, produce a machine-readable missing-cell manifest and
  exclude already validated cells. After launch, report per-domain coverage
  only for native tasks with a verified protocol; do not reinstate the
  withdrawn sampled survey as a score.
