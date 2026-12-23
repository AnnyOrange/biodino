# L/20TB improvement first; plain 7B baseline and later transfer

The user's 2026-10-18 instructions supersede the older resource placement and
short-run plan. Two objectives only: improve L on 20TB through a defensible
method, then transfer the winning L method to 7B. First train plain HS6 no-GRAM
7B on 20TB. Train and evaluation must run concurrently with sparse checkpoints.

## L candidate: domain-conditioned external recoverability

Hypothesis: forcing a pathology specialist to constrain every microscopy image
may impede learning from the added 20TB sources. Keep general DINOv3-L retention
on all images; restrict H-optimus-0 loss AND its online ridge sufficient
statistics to samples with explicit brightfield_pathology/pathology_rgb_patch
training metadata. r9 is mixed and must not be used as a modality label.
The fit/monitor image split is retained, global weighted counts handle ranks
without H&E, and inactive images receive zero specialist gradients. Loss remains
normalized by all images, retaining the prior per-image coefficient. No labels
or test scores are used for routing. Other microscopy continues learning via
HS6 self-supervision and the general teacher.

This is an experimentally testable project-specific method, not a claim that
domain routing is unprecedented. AM-RADIO (CVPR 2024), UNIC (ECCV 2024), and
MoVE-KD (CVPR 2025) motivate independent/complementary/selective teacher knowledge.
The next distinct hypothesis, if needed, is semantic coverage within sources:
reduce redundant exposure without throwing away morphological diversity inside
large images. The latest user authorization explicitly assigns 3090-qi to an additional L innovation experiment; run the complementary biological residual method there, without a parameter sweep.

Start full model+AdamW checkpoint47823, batch1024 (4x32x8), original route2 mix,
lw5, same augmentations, seed0. Predeclare 19,520 additional updates, four times
the historical short cooldown, ending67343. Linear LR cooldown uses this full
budget. Because both the method and duration differ from the old 4,880-step
run, historical comparisons measure candidate performance and cannot isolate
the routing effect. A minimal matched control is justified only if needed to
validate a winning mechanism; no broad no-GRAM or weight sweep.

Training: deepcad free GPUs3/4/5/7; preserve running100TB GPUs0/1/2/6. Recheck
occupancy immediately before launch. Code is frozen in an independent source
snapshot. Full checkpoints every488 updates, last2 retained. Teacher exports
every488; evaluate only50263,52703,57583,67343 (2440/4880/9760/19520 new steps).
Four tests are an online learning curve, not four independently tuned recipes.

## Evaluation

Reuse the locked historical screening evaluator and numerical environment for
the existing 11-lane/48-metric comparison. Automatically enqueue the four selected
exports on local free5090 / healthy3090-qi GPUs, with resource admission and atomic
lane claims. Record immutable source/config hashes. Existing strong5TB19519 and
L/lw5 references can be reused only for matching cells. Report five families,
four-family mean without clustering, and proxy detection separately. Screening
is not full V4 and cannot establish the final +5pp objective. Keep the full V4
inventory for final selected baselines/candidates, including missing statuses.
Validation governs any method changes; test curves are descriptive, not a means
of repeatedly tuning the method. Final selection must use a fixed validation
aggregate and independent final test reporting. No automatic promotion merely
because training loss falls or one test dataset improves.

## 7B

2026-10-19 recipe correction: the reference for the plain 7B baseline is the
20TB L no-GRAM mix009 run, not the strong 5TB L run. Both use the same four
20TB data-pool proportions (0.09/0.21/0.5581/0.1419), bio-safe 256/112
global/local crops, DINO 1 + iBOT 1 + KoLeo 0.1, no GRAM, no SigReg, and
effective batch1024. The 20TB L recipe has peak LR1e-4, AdamW beta2=0.999,
clip3, layer decay0.9, and three 4098-update warmup epochs. The corrected 7B
run uses beta2=0.999 and clip3, with three 250-update warmup epochs. Its peak
LR3e-5 and layer decay0.98 follow the project 7B HS6 architecture recipe;
copying the L peak LR and layer decay to a much deeper 7B model has no supporting
result. The earlier 7B values LR1.5e-5/beta2=0.99/clip30 are historical only.
The 7B plan still ends at update2999 (3000 total), versus the long L training
schedule; compare scores with this exposure difference explicit.

Recover plain HS6 no-GRAM from the complete step249 EMA teacher DCP. Original
optimizer was not committed; record fresh AdamW and loss-center state. Preserve
the original schedule (3000 updates). The initial recovery used effective batch288
(4x12x6) on hxw GPUs0/1/2/3, but the user clarified on 2026-10-19 that the
plain 7B baseline requires effective batch1024. Preserve that 288-batch run as
historical only. Restart from the same step249 teacher with fresh optimizer at
4x8x32, so every update of the corrected baseline uses 1024 images. The
previously interrupted L/rebalanced-lw2 arm resumes on GPUs4/5/6/7 from77103
through79543, using4x64x4 to retain batch1024.
First commit real update250 and fully reload it, then continue. Later interruption
recovery uses only committed model+optimizer DCP, with three failures per progress
point and no45-minute training/save timeout. Keep2 full checkpoints, save every125,
export every250. Mirror selected teacher exports to lyx atomically with checksums;
evaluate step249,499,999,1999,2999 as they arrive. Preserve other users' work and
queue if insufficient memory. No L innovation is enabled on this baseline.

Only after an L method wins a valid fixed comparison and the plain7B baseline is
established should one 7B transfer arm be launched. A promising hypothesis alone
does not qualify as the winner.


## User-authorized additional L method on 3090-qi

The second candidate restores complementary biological knowledge from the fixed
strong5TB checkpoint19519. Natural-image DINOv3 remains the general teacher;
H-optimus remains eligible only on explicit pathology metadata. Non-pathology
images receive the strong5TB teacher's residual after an online ridge projection
from general-teacher features. Fit/monitor images remain disjoint; the current
batch uses the preceding projection before statistics update, and both teachers
are detached. A second decoder makes that residual recoverable from the student.
This keeps a general target plus one domain specialist per image, while avoiding
duplicate predictable content from the two DINO teachers. It is a project-specific
candidate motivated by CaSSLe (CVPR2022), not a claim of established novelty or gain.

Same checkpoint47823,19520 updates, batch1024=4x32x8, lw5 and data proportions as
the deepcad candidate. Qi uses full activation checkpointing and shuffle buffer512
for memory. Runtime is PyTorch2.10 versus deepcad2.8; this is a method screening
comparison, not a perfectly controlled causal ablation. Freeze code/config and
record those differences. No extra no-GRAM or loss-weight grid is authorized by
this plan. Online evaluations include the first export48311 and then50263,52703,
57583,67343. cpu2 supplements local evaluation; qi training GPUs2/5/6/7 retain
already-running legacy CTC tasks, with their idle dispatchers drained.

7B uses the full model+AdamW checkpoint250 with DCP resharding8->4. Direct CPU
moment initialization/restore avoids the temporary all-GPU Adam initialization
that overflows four32GB GPUs. Keep fused step scalars on their parameter device;
only moments are offloaded. This changes loading mechanics, not the saved values.
Two unsaved8-GPU updates251/252 were replayed after the deliberate resource switch.
L batch64 changes microbatch-dependent statistics despite effective batch1024;
record the continuation boundary instead of treating it as an identical recipe.
