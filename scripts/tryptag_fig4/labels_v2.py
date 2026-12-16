#!/usr/bin/env python3
"""TrypTag v2 label views (observation view), node support table, review samples.

Pre-registered record levels (fixed before any v2 model score exists):
  LOC : set of explicit canonical location terms
  LW  : set of (term, weak) where weak = 'weak' or '<10%' among that observation's modifiers
        -> PRIMARY whole-record level (TrypTag's own observation-vs-reliable distinction)
  FULL: set of (term, all modifiers normalised)                -> secondary, strictest
Node labels (49 structural nodes, 'repeat' excluded):
  1  : node is on the ancestor path of any recorded observation (incl. weak / <10%)
  -1 : unknown — node is a strict descendant of an explicitly recorded term and not positive
  0  : not recorded (operational 'absent from reference record', not a confirmed negative)
"""
from __future__ import annotations
import argparse, collections, hashlib, json, re
from pathlib import Path

MOD_NORMAL = {'point': 'points'}


def load_ontology(path):
    data = json.loads(Path(path).read_text())['localisation']
    nodes, parent, canon = [], {}, {}

    def walk(ns, par=None):
        for n in ns:
            name = n['name'].strip()
            if name == 'repeat':
                canon['repeat'] = 'repeat'; continue
            nodes.append(name); parent[name] = par
            canon[name.lower()] = name
            for s in n.get('synonyms', []):
                canon[s.strip().lower()] = name
            walk(n.get('sublocalisation', []), name)
    walk(data)
    return nodes, parent, canon


def ancestors(n, parent):
    out = []
    while n is not None:
        out.append(n); n = parent[n]
    return out


def parse(raw, canon):
    obs, unknown = [], []
    for item in re.split(r',(?![^\[]*\])', raw):
        item = item.strip()
        if not item:
            continue
        m = re.match(r'([^\[]+?)\s*(\[(.*)\])?$', item)
        term = m.group(1).strip().lower()
        mods = tuple(sorted({MOD_NORMAL.get(x.strip(), x.strip()) for x in (m.group(3) or '').split(',') if x.strip()}))
        if term not in canon:
            unknown.append(term); continue
        obs.append((canon[term], mods))
    return obs, unknown


def views(obs):
    loc = sorted({t for t, _ in obs})
    lw = sorted({(t, int('weak' in m or '<10%' in m)) for t, m in obs})
    full = sorted({(t, '|'.join(m)) for t, m in obs})
    return loc, lw, full


def key(v):
    return json.dumps(v)


def stable(x):
    return int(hashlib.sha256(x.encode()).hexdigest()[:12], 16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--ontology', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    nodes, parent, canon = load_ontology(a.ontology)
    rows = [json.loads(l) for l in open(a.manifest)]
    labels, unk_terms = [], collections.Counter()
    for r in rows:
        obs, unknown = parse(r['official_localisation'], canon)
        unk_terms.update(unknown)
        repeat = any(t == 'repeat' for t, _ in obs)
        obs = [(t, m) for t, m in obs if t != 'repeat']
        pos = set()
        for t, _ in obs:
            pos.update(ancestors(t, parent))
        explicit = {t for t, _ in obs}
        y = {}
        for n in nodes:
            if n in pos:
                y[n] = 1
            elif any(e in ancestors(n, parent)[1:] for e in explicit):
                y[n] = -1
            else:
                y[n] = 0
        loc, lw, full = views(obs)
        labels.append(dict(gene=r['gene'], tag=r['tag'], split=r['split'], repeat=repeat,
                           n_obs=len(obs), obs=[[t, list(m)] for t, m in obs],
                           y=[y[n] for n in nodes], explicit=sorted(explicit),
                           rec_loc=key(loc), rec_lw=key(lw), rec_full=key(full)))
    (out / 'labels_v2.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in labels))
    json.dump(dict(nodes=nodes, parent=parent), open(out / 'ontology_nodes.json', 'w'), indent=1)
    # node support table (gene-level: a gene counts positive if any construct positive)
    sup = []
    for j, n in enumerate(nodes):
        row = dict(node=n, depth=len(ancestors(n, parent)) - 1, parent=parent[n])
        for s in ('fit', 'dev', 'cal', 'test'):
            g = collections.defaultdict(set)
            for x in labels:
                if x['split'] == s:
                    g[x['gene']].add(x['y'][j])
            row[f'{s}_pos_genes'] = sum(1 in v for v in g.values())
            row[f'{s}_neg_genes'] = sum(v == {0} for v in g.values())
            row[f'{s}_unknown_constructs'] = sum(x['y'][j] == -1 for x in labels if x['split'] == s)
            row[f'{s}_explicit_constructs'] = sum(n in x['explicit'] for x in labels if x['split'] == s)
        row['status'] = ('trainable_quantitative' if row['fit_pos_genes'] >= 20 and row['fit_neg_genes'] >= 20 and row['test_pos_genes'] >= 10
                         else 'rare_trainable_wide_ci' if row['fit_pos_genes'] >= 5
                         else 'no_or_minimal_support_manual_only')
        sup.append(row)
    import csv
    with open(out / 'node_support_table.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(sup[0])); w.writeheader(); w.writerows(sup)
    # pre-score expert-review samples: one construct per gene, gene order by hash
    def sample(split, k, salt):
        genes = sorted({x['gene'] for x in labels if x['split'] == split and not x['repeat']},
                       key=lambda g: stable(salt + g))[:k]
        chosen = []
        for g in genes:
            cs = sorted([x for x in labels if x['gene'] == g and not x['repeat']], key=lambda x: stable(salt + g + x['tag']))
            chosen.append(dict(gene=g, tag=cs[0]['tag']))
        return chosen
    samples = dict(dev_rubric=sample('dev', 30, 'rubric30-'), calibration=sample('cal', 150, 'cal150-'),
                   main_review=sample('test', 300, 'main300-'))
    json.dump(samples, open(out / 'review_samples_prescore.json', 'w'), indent=1)
    summ = dict(constructs=len(labels), repeat_constructs=sum(x['repeat'] for x in labels),
                nodes=len(nodes), unknown_terms=dict(unk_terms),
                nodes_with_any_positive=sum(any(x['y'][j] == 1 for x in labels) for j in range(len(nodes))),
                status=collections.Counter(r['status'] for r in sup),
                distinct_records={k: len({x[k] for x in labels}) for k in ('rec_loc', 'rec_lw', 'rec_full')})
    json.dump(summ, open(out / 'labels_v2_summary.json', 'w'), indent=1, default=dict)
    print(json.dumps(summ, indent=1, default=dict))


if __name__ == '__main__':
    main()
