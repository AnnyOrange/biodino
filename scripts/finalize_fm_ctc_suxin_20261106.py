#!/usr/bin/env python3
"""Finish suxin CTC results so the canonical reconcile step can accept them (head weights stay on suxin).

  index  (run on suxin inside bw_ctc.sh, which maps the canonical CTC manifest + SHA-verified resident data):
         for every completed result build test_frame_index.{csv,json} against the CANONICAL manifest
         (sha 7169ce5d...) and write head_epoch50.pth.REMOTE.json bound to the result's sha256.
  pull   (run on main): rsync only the small files of every indexed result into
         outputs/02_eval_runs/unified_paper/results/<model>/ctc/fold*/seed*/ ; never overwrites a result that
         is already valid there; the old UNI results (broken loader) are moved aside, not deleted.
  release (run on main): drop our reservation claims for results that now exist canonically.

Heavy artifacts (head_epoch50.pth ~41MB, domains/ predictions) are NOT moved (user decision 2026-11-06).
"""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path

HOST = 'suxin-8H100-1'
SMALL = ['component_result.json', 'invocation_manifest.json', 'head_metadata.json', 'train_epoch50.jsonl',
         'test_frame_index.csv', 'test_frame_index.json', 'head_epoch50.pth.REMOTE.json']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def index_mode():
    sys.path[:0] = ['/mnt/huawei_deepcad/dinov3/scripts', '/mnt/huawei_deepcad/dinov3']
    import unified_paper_ctc_statistics as st
    expected = os.environ['CANONICAL_CTC_MANIFEST_SHA256']
    assert sha(st.DATA) == expected, ('overlay manifest is not the canonical one', sha(st.DATA))
    data = json.loads(st.DATA.read_text())
    base = Path(os.environ['CTC_RESULTS_DIR'])
    done, skipped, errors = [], [], []
    for result in sorted(base.glob('*/ctc/fold*/seed*/component_result.json')):
        d = result.parent
        try:
            st.index_frames(result, data)  # asserts 4 VALID_COMPLETE domains + GT/prediction frames exist
            head = d / 'head_epoch50.pth'
            pointer = d / 'head_epoch50.pth.REMOTE.json'
            info = dict(host=HOST, path=str(head.resolve()), bytes=head.stat().st_size, sha256=sha(head),
                        result_sha256=sha(result), created=time.time())
            if not pointer.exists() or json.loads(pointer.read_text()).get('result_sha256') != info['result_sha256']:
                tmp = pointer.with_suffix('.tmp'); tmp.write_text(json.dumps(info, indent=2) + '\n'); tmp.replace(pointer)
            done.append(str(d.relative_to(base)))
        except Exception as e:  # keep going; unfinished/invalid results are simply not shipped
            errors.append((str(d.relative_to(base)), repr(e)[:160]))
    print(json.dumps(dict(indexed=len(done), errors=errors[:5], n_errors=len(errors))))
    (base.parent.parent / 'indexed_results.json').write_text(json.dumps(done))  # .../ctcroot/outputs/02_eval_runs/


def main_side(mode):
    root = Path('/mnt/huawei_deepcad/dinov3')
    out = root / 'outputs/02_eval_runs/unified_paper'
    camp = root / 'outputs/02_eval_runs/uni_layerscale_rerun_20261106'
    remote_base = '/data_2/suxin/runs/fm_uni_layerscale_rerun_20261106/ctcroot/outputs/02_eval_runs/unified_paper/results'
    if mode == 'pull':
        listing = subprocess.check_output(['ssh', '-o', 'BatchMode=yes', HOST,
            f"cat /data_2/suxin/runs/fm_uni_layerscale_rerun_20261106/ctcroot/outputs/02_eval_runs/indexed_results.json"], text=True)
        rels = json.loads(listing)
        legacy = out / 'results/uni/ctc'
        moved = out / 'results/uni/legacy_layerscale_bug_20261106_ctc'
        if legacy.is_dir() and not moved.exists():
            legacy.rename(moved); print('moved old UNI CTC aside ->', moved)
        copied = skipped = 0
        for rel in rels:
            dest = out / 'results' / rel
            if (dest / 'component_result.json').exists() and (dest / 'test_frame_index.json').exists() \
                    and not rel.startswith('uni/'):
                skipped += 1; continue  # already valid canonically (e.g. finished by the qi fleet first)
            dest.mkdir(parents=True, exist_ok=True)
            subprocess.run(['rsync', '-a', '--files-from=-', f'{HOST}:{remote_base}/{rel}/', f'{dest}/'],
                           input='\n'.join(SMALL) + '\n', text=True, check=True)
            copied += 1
        print(json.dumps(dict(copied=copied, skipped_already_canonical=skipped)))
        (camp / 'ctc_pulled.json').write_text(json.dumps(dict(time=time.time(), rels=rels, copied=copied)))
    elif mode == 'release':
        sys.path.insert(0, str(root / 'scripts'))
        import prepare_fm_ctc_remaining_suxin_20261106 as P
        keys = []
        for rel in json.loads((camp / 'ctc_pulled.json').read_text())['rels']:
            model, _, fold, seed = rel.split('/')
            keys.append(f"{model}__ctc__{fold}_{seed}")
        P.release(keys)


if __name__ == '__main__':
    mode = sys.argv[1]
    index_mode() if mode == 'index' else main_side(mode)
