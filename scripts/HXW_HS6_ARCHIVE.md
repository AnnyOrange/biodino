# HXW BioDINO archive

Results: `/data/xzj/biodino_hs6_evaluation_results`

- `hs6_*`: source-named archived evaluation outputs from `/data`.
- `home_xzj/`: BioDINO outputs and logs copied from the historical home workspaces.
- `home_directory_relocation.csv`: old-to-new map for historical BioDINO home entries. The active repository remains at `/home/xzj/biodino`; historical workspaces and code snapshots are grouped under `/home/xzj/biodino_archive`.
- `protocol_index/validation_evidence.csv` and `protocol_groups.csv`: individually validated components grouped by exact split and protocol identity.
- `protocol_index/validated_segmentation_cells.csv`: complete E20/E50, seed 0/1/2 segmentation cells only.
- `protocol_index/raw_nonseg_results.csv`, `raw_protocol_groups.csv`, `raw_home_segmentation.csv`, and `raw_home_other_results.csv`: historical raw evidence. These are not admitted to the validated aggregate.
- `protocol_index/home_file_manifest.csv`: SHA256 and size of each retained home result, config, and log file.

Weights: `/data/xzj_checkpoint_offload/biodino_hs6_weights`

- Layout: `<training-set>/<model>/<method>/<role>/...`.
- `home_xzj/weight_relocation.csv` lists every archived workspace weight path, destination, category, size, and SHA256. Workspace weight paths are symlinks to the offloaded files.
- `home_xzj/weight_verification_summary.json` records the final home-weight check.
- The root `weight_relocation.csv` tracks the earlier `/data/hs6_*` relocation.

Protocol notes: 153 historical Multimodal CellSeg validation reports with superseded splits are excluded. Home results lack the same validation reports and remain marked as raw evidence. No complete V4 aggregate is claimed.
