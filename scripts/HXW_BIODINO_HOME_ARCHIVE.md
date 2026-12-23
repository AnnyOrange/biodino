# HXW BioDINO home archive

Active repository: `/home/xzj/biodino`

Historical BioDINO files: `/home/xzj/biodino_archive`

- `code_snapshots/`: backups, evaluation repositories, method variants, releases, and historical worktrees.
- `training/5TB/L/adaptive_v2/`: the adaptive-v2 workspace and source checkpoint link.
- `training/20TB/L/route2/`: the route2 workspace.
- `evaluation/microscopy100K/L/mature_readout/`: the mature readout workspace.
- `evaluation/screening45_8k/`: historical screening campaign workspace.

The old-to-new path map is `/data/xzj/biodino_hs6_evaluation_results/home_directory_relocation.csv`. Evaluation results live under that results archive; real weight files live under `/data/xzj_checkpoint_offload/biodino_hs6_weights`. Weight links inside archived workspaces resolve to that offload directory.

Historical run directories and original configuration files inside each workspace retain their provenance names. Launch commands that embed an old top-level home path must use the relocation map before reuse. No training or evaluation job was restarted during this archive operation.
