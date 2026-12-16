#!/usr/bin/env python3
"""Alternative Fit/Dev/Cal partitions of non-Test genes (70/15/15 by salted hash); Test untouched."""
import hashlib, json
L = [json.loads(l) for l in open('labels_v2.jsonl')]
for r in range(1, 6):
    def f(g):
        return int(hashlib.sha256(f'resplit-{r}-{g}'.encode()).hexdigest()[:8], 16) / 0xffffffff
    with open(f'labels_resplit{r}.jsonl', 'w') as out:
        for x in L:
            y = dict(x)
            if x['split'] != 'test':
                h = f(x['gene']); y['split'] = 'fit' if h < .70 else ('dev' if h < .85 else 'cal')
            out.write(json.dumps(y) + '\n')
    print(r, {s: len({x['gene'] for x in map(json.loads, open(f'labels_resplit{r}.jsonl')) if x['split'] == s}) for s in ('fit', 'dev', 'cal', 'test')})
