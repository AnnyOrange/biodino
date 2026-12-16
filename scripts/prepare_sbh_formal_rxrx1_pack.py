#!/usr/bin/env python3
"""Rebuild the locked RxRx1 V4 core on hxw from its resident source archive."""

import hashlib
import json
import os
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
MANIFEST = ROOT / 'outputs/02_eval_inputs/formal_v4/rxrx1-cross_retrieval_manifest.json'
INDEX = OUT / 'validation/rxrx1_v4_member_hashes.json'
ZIP_METADATA = ROOT / 'outputs/02_eval_inputs/formal_v4/rxrx1_pack_metadata.json'
SOURCE = Path('/data/benchmark/Retrieval_Clustering/RxRx1/archives/rxrx1-images.zip')
DESTINATION = OUT / 'prepared_inputs/rxrx1_v4_complete_core.zip'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    manifest = json.loads(MANIFEST.read_text())
    if digest(INDEX) != manifest['member_index_sha256']:
        raise ValueError('Locked member index hash differs')
    if DESTINATION.exists():
        if digest(DESTINATION) != manifest['packed_archive_sha256']:
            raise ValueError('Existing packed archive hash differs')
        print('VERIFIED EXISTING PACK', DESTINATION, flush=True)
        return
    members = json.loads(INDEX.read_text())
    metadata = json.loads(ZIP_METADATA.read_text())
    if metadata['names'] != sorted(members):
        raise ValueError('Locked ZIP member order differs')
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    pending = DESTINATION.with_suffix('.pending.zip')
    if pending.exists():
        pending.unlink()
    with zipfile.ZipFile(SOURCE) as source, zipfile.ZipFile(
            pending, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as target:
        if not set(members).issubset(source.namelist()):
            raise ValueError('Source archive is missing required members')
        for index, name in enumerate(metadata['names'], 1):
            data = source.read(name)
            expected = members[name]
            if (len(data) != expected['bytes'] or
                    hashlib.sha256(data).hexdigest() != expected['sha256']):
                raise ValueError(f'Locked member differs: {name}')
            info = zipfile.ZipInfo(name, date_time=tuple(metadata['timestamps'][index - 1]))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 25165824
            info.create_system = 3
            target.writestr(info, data)
            if index % 5000 == 0:
                print('VERIFIED MEMBERS', index, len(members), flush=True)
    if digest(pending) != manifest['packed_archive_sha256']:
        raise ValueError('Rebuilt pack differs from locked V4 archive')
    os.replace(pending, DESTINATION)
    print('VERIFIED PACK', DESTINATION, len(members), flush=True)


if __name__ == '__main__':
    main()
