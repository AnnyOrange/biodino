"""Access official ZIP members inside KonDATA BagIt TAR downloads.

Handoff copy: identical to our archives.py except that the data root and the KonDATA package
list come from paths.py (EMBRYONET_DATA_ROOT / --data-root, EMBRYONET_ARCHIVE_MANIFEST), and
`python archives.py --verify 34 35 32 33` checks the KonDATA MD5 of the downloaded TARs.
"""
import hashlib
import io
import json
import re
import tarfile
import zipfile
from pathlib import Path

import paths

CHUNK = 512 * 1024**2


class Archive(io.RawIOBase):
    def __init__(self, doi):
        manifest = json.loads(paths.archive_manifest().read_text())
        self.item = next(x for x in manifest['packages'] if x['doi'] == f'10.48606/{doi}')
        title = re.sub(r'[^A-Za-z0-9._-]+', '_', self.item['title']).strip('_')
        self.path = paths.data_root() / f'{doi}_{title}.bagit.tar'
        self.size = self.item['exact_bytes']
        self.pos = 0
        self.files = []
        try:
            self.files.append(self.path.open('rb'))
            self.block = self.size
        except FileNotFoundError:
            self.block = CHUNK
            try:
                for offset in range(0, self.size, CHUNK):
                    path = self.path.with_name(f'{self.path.name}.chunk{offset // CHUNK:04d}')
                    file = path.open('rb')
                    self.files.append(file)
                    if path.stat().st_size != min(CHUNK, self.size - offset):
                        raise FileNotFoundError(f'Incomplete {path.name}')
            except BaseException:
                self.close()
                raise

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = offset + (self.pos if whence == 1 else self.size if whence == 2 else 0)
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        remaining = self.size - self.pos
        size = remaining if size < 0 else min(size, remaining)
        pieces = []
        while size > 0:
            idx, offset = divmod(self.pos, self.block)
            count = min(size, self.block - offset)
            file = self.files[idx]
            file.seek(offset)
            data = file.read(count)
            if len(data) != count:
                raise EOFError(self.path)
            pieces.append(data)
            self.pos += count
            size -= count
        return b''.join(pieces)

    def close(self):
        for file in self.files:
            file.close()
        super().close()

    def verify(self):
        self.seek(0)
        md5 = hashlib.md5()
        for block in iter(lambda: self.read(8 * 1024**2), b''):
            md5.update(block)
        self.seek(0)
        if md5.hexdigest() != self.item['md5']:
            raise ValueError(f'KonDATA MD5 mismatch for {self.path.name}')


def inspect(doi):
    from collections import Counter
    with Archive(doi) as archive, tarfile.open(fileobj=archive) as tar:
        for member in tar:
            if not member.name.lower().endswith('.zip'):
                continue
            with zipfile.ZipFile(tar.extractfile(member)) as package:
                names = package.namelist()
                print(doi, member.name, len(names), Counter(Path(p).suffix.lower() for p in names), flush=True)
                if doi == 31:
                    print('\n'.join(names[:100]), flush=True)
                else:
                    metadata = [p for p in names if p.endswith('.json') and '__MACOSX' not in p]
                    print('\n'.join(names[:12] + metadata[:45]), flush=True)
                    for name in metadata[:8]:
                        with package.open(name) as file:
                            print(name, file.read(1100).decode(errors='replace'), flush=True)


if __name__ == '__main__':
    import sys
    paths.apply_cli()
    if sys.argv[1:2] == ['--verify']:
        for doi in map(int, sys.argv[2:]):
            with Archive(doi) as archive:
                archive.verify()
                print(doi, archive.path.name, archive.size, 'MD5 OK', archive.item['md5'], flush=True)
        sys.exit(0)
    for doi in map(int, sys.argv[1:]):
        try:
            inspect(doi)
        except FileNotFoundError as exc:
            print(doi, exc, flush=True)
