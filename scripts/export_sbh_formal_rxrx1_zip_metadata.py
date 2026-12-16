#!/usr/bin/env python3
"""Export per-member ZIP timestamps needed to reproduce the locked RxRx1 pack."""

import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'outputs/02_eval_runs/unified_paper/prepared_inputs/rxrx1_v4_complete_core.zip'
DESTINATION = ROOT / 'outputs/02_eval_inputs/formal_v4/rxrx1_pack_metadata.json'


def main():
    with zipfile.ZipFile(ARCHIVE) as source:
        members = source.infolist()
        assert len(members) == 106368
        assert all((info.external_attr, info.create_system, info.compress_type,
                    info.flag_bits) == (25165824, 3, 0, 0) for info in members)
        payload = dict(names=[info.filename for info in members],
                       timestamps=[info.date_time for info in members])
    temporary = DESTINATION.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, separators=(',', ':')) + '\n')
    temporary.replace(DESTINATION)
    print(DESTINATION, len(members))


if __name__ == '__main__':
    main()
