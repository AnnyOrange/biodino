"""Summarize the overnight experiment from published results and live progress."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

from archives import WORK


def main():
    base = WORK / 'results'
    status = json.loads((base / 'status.json').read_text())
    lines = ['# BioPanorama × EmbryoNet', '',
             f"{len(status['done'])} complete, {len(status['running'])} running, "
             f"{len(status['pending'])} pending, {len(status['failed'])} failed.", '',
             'BioPanorama checkpoint: 20 TB ViT-L lw5 step 79543.', '',
             '| Species | Method | Final seeds | Raw test macro-F1 | SD |',
             '| --- | --- | ---: | ---: | ---: |']
    for species in ('medaka', 'stickleback'):
        path = base / species / 'official/result.json'
        if path.exists():
            score = json.loads(path.read_text())['raw']['macro_f1']
            lines.append(f'| {species} | Official ONNX on released annotation boxes | 1 | {score:.5f} | — |')
        for mode in ('frozen', 'lora', 'full'):
            scores = [json.loads(p.read_text())['test']['macro_f1']
                      for p in sorted((base / species / mode).glob('seed_*/result.json'))]
            sd = f'{statistics.stdev(scores):.5f}' if len(scores) > 1 else '—'
            mean = f'{statistics.mean(scores):.5f}' if scores else '—'
            lines.append(f'| {species} | {mode} | {len(scores)} | {mean} | {sd} |')
    lines += ['', '## Internal validation', '', '| Species | Method | Latest epoch | Best epoch | Latest macro-F1 |',
              '| --- | --- | ---: | ---: | ---: |']
    for progress in sorted(base.glob('*/*/validation/progress.json')):
        report = json.loads(progress.read_text())
        latest = report['history'][-1]
        species, mode = progress.relative_to(base).parts[:2]
        lines.append(f"| {species} | {mode} | {latest['epoch']} | {report['best_epoch']} | {latest['macro_f1']:.5f} |")
    lines += ['', '## Evaluation coverage', '']
    for filename in sorted(WORK.glob('*_manifest.json')):
        if filename.name not in ('medaka_manifest.json', 'stickleback_manifest.json'):
            continue
        doc = json.loads(filename.read_text())
        rows = defaultdict(list)
        for row in doc['rows']:
            rows[row['split']].append(row)
        for split, subset in sorted(rows.items()):
            groups = {r['group'] for r in subset}
            tracks = {(r['group'], r['embryo']) for r in subset}
            labels = Counter(doc['classes'][r['label']] for r in subset)
            lines.append(f'- {filename.name} {split}: {len(subset)} frames, {len(groups)} positions, '
                         f'{len(tracks)} released position/track IDs. Labels: {dict(labels)}.')
    lines += ['', 'The raw comparison uses released annotation boxes and relative frame time. '
              'The official ONNX also saves its eight-view classification output. '
              'Fig. 4f/g reproduction and trajectory-level postprocessing are pending protocol reconciliation.',
              '', 'Intervention effects require verified starting cohorts, matched controls and a fixed '
              'comparable endpoint. Those fields have not been established from the released records.',
              '', 'Pretraining dataset exclusion for these two species remains to be established.']
    if status['failed']:
        lines += ['', f"Failed jobs: {status['failed']}"]
    path = base / 'SUMMARY.md'
    temp = path.with_suffix('.tmp')
    temp.write_text('\n'.join(lines) + '\n')
    temp.replace(path)


if __name__ == '__main__':
    main()
