#!/bin/bash
set -euo pipefail
export WORK="$PWD"
base=/data/xzj/fig3_trackastra_20261221
source "$base/code/ta_env.sh"
cd "$WORK"
export PYTHONPATH="$PWD/code:$PYTHONPATH"
uptime
for name in counterfactual.commit.json counterfactual objects;do
    if [[ ! -e "$name" ]];then ln -s "$base/$name" "$name";fi
done
exec nice -n 15 "$py" -u code/dispatch.py
