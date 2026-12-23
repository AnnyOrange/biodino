#!/bin/bash
set -euo pipefail
export WORK="$PWD"
source /data/xzj/fig3_trackastra_20261221/code/ta_env.sh
cd "$WORK"
nice -n 15 "$py" -u - <<'PY'
from check_graph import check
from pathlib import Path
for p in sorted(Path('pilot').glob('*/none/*/result.json')):
    if not p.with_name('audit.ok').exists():check(p)
    print(p)
assert len(list(Path('pilot').glob('*/none/*/audit.ok')))==64
PY
