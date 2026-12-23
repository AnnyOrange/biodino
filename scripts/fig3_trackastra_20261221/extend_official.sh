#!/bin/bash
set -euo pipefail
s=scripts/fig3_trackastra_20261221
r=outputs/02_eval_runs/fig3_trackastra_20261221
host=5090-hxw-xzj
h=/data/xzj/fig3_trackastra_20261221
sets=(PhC-C2DH-U373 Fluo-C2DL-MSC Fluo-N2DH-GOWT1 PhC-C2DL-PSC BF-C2DL-MuSC BF-C2DL-HSC)
if [[ $1 == extract ]]; then
    [[ ! -e "$r/STOP" && ! -e "$r/logs/official_six.log" ]]
    uptime
    rc=0
    bash "$s/official.sh" "${sets[@]}" > "$r/logs/official_six.log" 2>&1 || rc=$?
    echo "$rc" > "$r/logs/official_six.exit"
    exit "$rc"
fi
[[ $1 == transfer ]]
for d in "${sets[@]}"; do
    for split in 02 01; do
        file="${d}_${split}.npz"
        path="$r/features/official/$file"
        until [[ -s "$path" ]]; do
            [[ ! -e "$r/STOP" && ! -e "$r/logs/official_six.exit" ]]
            sleep 25
        done
        digest=$(sha256sum "$path" | cut -d' ' -f1)
        for attempt in {1..8}; do
            [[ ! -e "$r/STOP" ]]
            if rsync -rt --partial-dir=.partial --timeout=180 "$path" "$host:$h/features/official/" && ssh "$host" "cd $h/features/official && echo '$digest  $file' | sha256sum -c - && touch $file.verified"; then break; fi
            [[ $attempt -lt 8 ]]
            sleep 45
        done
    done
done
echo finished
