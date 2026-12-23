#!/bin/bash
set -euo pipefail
cd /mnt/huawei_deepcad/dinov3
s=scripts/ctc_linking_20261221
d=outputs/02_eval_runs/ctc_linking_20261221
hx=/data/xzj/7b_ld094_hxw_20261204/ctc_linking_20261221
host=5090-hxw-xzj
py=/home/lxy/miniconda3/envs/dinov3/bin/python
export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
uptime
tag=$1
gpu=$2
shift 2
for domain; do
    until [[ -s $d/inputs/${domain}_02.npz ]]; do
        [[ ! -e "$d/STOP" ]] && ! grep -Fq "failed in $domain" "$d/logs/external_prepare.log" || exit 2
        sleep 15
    done
done
[[ ! -e "$d/STOP" ]]
free=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
((free>=30500))
CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH=$PWD nice -n 15 "$py" -u "$s/embed_external.py" "$d" official \
    /mnt/huawei_deepcad/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth \
    outputs/02_eval_runs/official_dinov3_baselines_20261111/official_dinov3_7b_fp8off_eval_config.yaml "$@" > "$d/logs/official$tag.log" 2>&1 &
job=$!
nice -n 15 "$py" -u "$s/repack.py" strip "$d" "$@"
files=()
for domain; do files+=("$d/sparse/${domain}_02.npz"); done
rsync -rt "${files[@]}" "$host:$hx/sparse/"
ssh -o BatchMode=yes "$host" "cd $hx && bash extra_hxw.sh restore $*"
touch "$d/logs/restored$tag"
wait "$job"
touch "$d/logs/official$tag.done"
