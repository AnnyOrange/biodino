#!/usr/bin/env bash
# End-to-end QPI run for a new DINOv3-style backbone (default name BioDINO7B).
# Required env: QPI_DATA_ROOT DINOV3_REPO QPI_CKPT QPI_CONFIG
# Optional env: QPI_NEW_ENCODER (BioDINO7B) QPI_FEATURE_DIR (<pkg>/data/features)
#               QPI_OUT_DIR (./qpi_outputs) PYTHON (python) GPU (0) QPI_TASKS ("CCy LC")
#               QPI_EXTRA_FLAGS (e.g. "--include-biopanorama")
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON:-python}"
: "${QPI_DATA_ROOT:?}" "${DINOV3_REPO:?}" "${QPI_CKPT:?}" "${QPI_CONFIG:?}"
export QPI_NEW_ENCODER="${QPI_NEW_ENCODER:-BioDINO7B}"
export QPI_OUT_DIR="${QPI_OUT_DIR:-$PWD/qpi_outputs}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
mkdir -p "$QPI_OUT_DIR/logs"
for task in ${QPI_TASKS:-CCy LC}; do
  "$py" -u "$here/extract_qpi_features.py" --task "$task" --workers 2 --batch-size 32 \
      2>&1 | tee "$QPI_OUT_DIR/logs/extract_${QPI_NEW_ENCODER}_${task}.log"
done
"$py" -u "$here/score_qpi_features.py" ${QPI_EXTRA_FLAGS:-} 2>&1 | tee "$QPI_OUT_DIR/logs/score.log"
"$py" -u "$here/robustness_lc.py" ${QPI_EXTRA_FLAGS:-} 2>&1 | tee "$QPI_OUT_DIR/logs/robustness_lc.log"
"$py" "$here/plot_qpi_label_curves.py"
"$py" "$here/plot_lc_robustness.py"
"$py" "$here/plot_lc_lda.py"
case " ${QPI_TASKS:-CCy LC} " in *" TCells "*) case " ${QPI_TASKS:-} " in *" Batches "*)
  "$py" -u "$here/score_qpi_s20.py" ${QPI_EXTRA_FLAGS:-} 2>&1 | tee "$QPI_OUT_DIR/logs/score_s20.log";; esac;; esac
echo "done: $QPI_OUT_DIR"
