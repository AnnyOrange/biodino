#!/bin/bash
# TrypTag Fig.4 protocol on packed features (run from the dataset root after encode_cells.py + pack_features.py).
# Rules: model choices on Dev only; thresholds on Cal only; Test scored once per trained model; report mean ± s.d. over seeds 0-9.
set -e
PACK=${PACK:-pack}; OUT=${OUT:-runs}; PY=${PY:-python}
M="--labels metadata/labels.jsonl --nodes metadata/ontology_nodes.json"
# For large feature dims (e.g. 7B: 2 x 8192 dims x ~2.76M cells ~ 90 GB) drop --feat-on-gpu (memory-mapped gather; slower).
GPUFLAG=${GPUFLAG:---feat-on-gpu}
mkdir -p $OUT/eval
for s in 0 1 2 3 4 5 6 7 8 9; do
  [ -f $OUT/seed$s/pred.npz ] || $PY code/mil.py train --pack $PACK $M --model M2 --protein pgreen --wd 1e-2 --dropout 0.1 --tmpl-weight 0.5 --max-cells 256 --seed $s $GPUFLAG --out $OUT/seed$s
  $PY code/records_v2.py --run $OUT/seed$s $M --final --out $OUT/eval/seed${s}_records.json > /dev/null
  $PY code/overall_metrics.py --run $OUT/seed$s --records $OUT/eval/seed${s}_records.json --labels metadata/labels.jsonl --nodes metadata/ontology_nodes.json --out $OUT/eval/seed${s}_overall.json
done
$PY code/ens_any.py --runs $(for s in 0 1 2 3 4 5 6 7 8 9; do echo $OUT/seed$s; done) --out $OUT/ens10
$PY code/records_v2.py --run $OUT/ens10 $M --final --out $OUT/eval/ens10_records.json > /dev/null
$PY code/overall_metrics.py --run $OUT/ens10 --records $OUT/eval/ens10_records.json --labels metadata/labels.jsonl --nodes metadata/ontology_nodes.json --out $OUT/eval/ens10_overall.json
$PY code/overall_metrics.py --run $OUT/seed0 --records $OUT/eval/seed0_records.json --labels metadata/labels.jsonl --nodes metadata/ontology_nodes.json --out $OUT/eval/seed0_primary.json --per-unit $OUT/eval/seed0_units.npz
$PY code/bootstrap_ci.py --per-unit $OUT/eval/seed0_units.npz --records $OUT/eval/seed0_records.json --trainable-run $OUT/seed0 --out $OUT/eval/seed0_bootstrap.json
echo done
