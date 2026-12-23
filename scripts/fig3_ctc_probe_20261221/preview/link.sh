#!/bin/bash
set -euo pipefail
cd /data/xzj/fig3_ctc_probe_20261221/preview/ck25599
test ! -e jobs.json
test ! -e STOP
test ! -e ../STOP
test ! -e ../../STOP
# Use additional idle hxw GPUs only after a fresh memory, load and lock check in dispatch.
sed -e 's/i in (0,4,5,6)/i in (0,1,2,3,4,5,6)/' -e 's/len(running)<4/len(running)<7/' -e 's/8 if running else 90/8 if running else 30/' code/dispatch.py >code/preview_dispatch.py
sed 's|code/dispatch.py|code/preview_dispatch.py|' code/track.sh >code/preview_track.sh
for tick in $(seq 1 1080); do
    if [[ -e STOP || -e ../STOP || -e ../../STOP || -e /data/xzj/fig3_trackastra_20261221/STOP ]] || grep -q 'Traceback' ../ck25599.log; then exit 1; fi
    if [[ -e features/ck25599/DIC-C2DH-HeLa_02.npz ]]; then
        exec bash code/preview_track.sh
    fi
    sleep 15
done
exit 1
