"""Collect only small records for the ck24575 CTC comparison. No partial means."""
import csv
import io
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'biodino_7b_ld094_e4880_ck24575'
REMOTE = '5090-hxw-xzj:/data/xuzijing/ctc_lyx_20261202/ctcroot/outputs/02_eval_runs/'
OUT = ROOT / 'outputs/02_eval_runs/ctc_within_20261221' / MODEL
METRICS = ('TRA', 'SEG', 'DET', 'OP_CTB')
DOMAINS = {row['domain']: row for row in map(json.loads, (
    ROOT / 'outputs/02_eval_inputs/formal_v3/ctc/split_manifest.jsonl'
).read_text().splitlines()) if row['role'] == 'test'}
assert len(DOMAINS) == 20
# Native evaluation scores only TRA-labelled frames (190 of 250 for Fluo-N3DH-CE).
native = json.loads((ROOT / 'outputs/02_eval_inputs/formal_v3/ctc_native_full/data_manifest.json').read_text())
TEST_FRAMES = {name:len(d['test_frames']) for name,d in native['domains'].items()}
assert set(TEST_FRAMES)==set(DOMAINS)


def collect():
    for src, dest, names in [
        (f'unified_paper/results/{MODEL}/ctc/', 'A', ['component_result.json']),
        (f'ctc_within_20261221/{MODEL}/', '.', ['*.json']),
    ]:
        subprocess.run(['rsync', '-rtm', '--include=*/', *['--include='+n for n in names],
                        '--exclude=*', REMOTE+src, str(OUT/dest)+'/'], check=True, timeout=120)


def compare():
    rows = {}
    def add(arm, name, scores, head, frames):
        domain = DOMAINS[name]
        assert (name, arm) not in rows and head['epochs'] == 50
        assert frames == TEST_FRAMES[name]
        metrics = {k: scores[k] for k in METRICS[:3]}
        assert all(0 <= v <= 1 for v in metrics.values())
        metrics['OP_CTB'] = (metrics['TRA']+metrics['SEG'])/2
        rows[name, arm] = dict(domain=name, arm=arm, frames=frames,
                               train_samples=head['samples'], steps=head['epochs']*head['batches_per_epoch'],
                               head_sha256=head['head_sha256'], checkpoint_sha256=head['checkpoint_sha256'],
                               **metrics)
    for f in (OUT/'A').glob('fold*/seed0/component_result.json'):
        a = json.loads(f.read_text())
        assert a['model'] == MODEL and a['seed']==0 and len(a['domain_rows'])==4
        for row in a['domain_rows']:
            assert row['ctc_metrics']['Valid']==1 and DOMAINS[row['domain']]['fold']==a['fold']
            add('A',row['domain'],row['ctc_metrics'],a['head'],row['test_frames'])
    for arm in 'BC':
        for f in (OUT/arm).glob('*.json'):
            rec = json.loads(f.read_text())
            assert rec['model']==MODEL and rec['seed']==0 and rec['arm']==arm and f.stem==rec['domain']
            expected = [f.stem] if arm=='B' else sorted(DOMAINS)
            assert rec['train_domains']==expected
            assert rec['head']['samples']==sum(DOMAINS[d]['sequences']['01']['seg_masks'] for d in expected)
            add(arm,f.stem,rec['scores'],rec['head'],rec['frames'])
    assert len({v['checkpoint_sha256'] for v in rows.values()}) <= 1
    assert len({v['head_sha256'] for (_,a),v in rows.items() if a=='C'}) <= 1
    if rows:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows[k] for k in sorted(rows))
        tmp = OUT/'scores.tmp'
        tmp.write_text(buf.getvalue())
        tmp.replace(OUT/'scores.csv')
    summary = {}
    for arm in 'ABC':
        subset = [r for (d,a),r in rows.items() if a==arm]
        summary[arm] = dict(domains=len(subset))
        if len(subset)==20:
            summary[arm]['macro'] = {k:statistics.mean(r[k] for r in subset) for k in METRICS}
    if len(rows)==60:
        summary['paired_delta'] = {
            f'{x}-{y}': {k:statistics.mean(rows[d,x][k]-rows[d,y][k] for d in DOMAINS)
                          for k in METRICS} for x,y in ('BA','CA','CB')}
    tmp = OUT/'summary.tmp'
    tmp.write_text(json.dumps(summary,indent=2)+'\n')
    tmp.replace(OUT/'summary.json')
    print(time.ctime(),summary,flush=True)
    return len(rows)==60


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    end = time.monotonic()+14*86400
    while time.monotonic()<end and not (OUT/'STOP_REPORT').exists():
        try:
            collect()
            if compare():
                break
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
            if '--watch' not in sys.argv:
                raise
            print(e,flush=True)
        if '--watch' not in sys.argv:
            break
        time.sleep(300)
