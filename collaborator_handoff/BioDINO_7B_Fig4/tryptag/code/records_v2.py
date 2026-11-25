#!/usr/bin/env python3
"""Whole-record evaluation for one trained run (pred.npz + run.json).

Discipline: confidence function picked on Dev, delivery threshold picked on Cal,
Test scored once with both frozen.  Reference = official TrypTag record (retrospective proxy).
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from scipy.stats import beta
from sklearn.metrics import average_precision_score

LEVELS = ('rec_lw', 'rec_loc', 'rec_full')


def cp_lower(c, m, alpha=0.05):  # one-sided Clopper-Pearson lower bound
    return 0.0 if c == 0 else float(beta.ppf(alpha, c, m - c + 1))


def cp_two(c, m):
    lo = 0.0 if c == 0 else float(beta.ppf(.025, c, m - c + 1))
    hi = 1.0 if c == m else float(beta.ppf(.975, c + 1, m - c))
    return lo, hi


def stable(x):
    return int(hashlib.sha256(x.encode()).hexdigest()[:12], 16)


def closure_of(rec_json, parent):
    out = set()
    for item in json.loads(rec_json):
        t = item[0] if isinstance(item, list) else item
        while t is not None:
            out.add(t); t = parent[t]
    return out


def curve(conf, correct):
    o = np.argsort(-conf, kind='stable')
    c = np.cumsum(correct[o]); m = np.arange(1, len(o) + 1)
    return conf[o], c / m, m / len(o), c


def best_threshold(conf, correct, target=0.90):
    cs, acc, cov, _ = curve(conf, correct)
    ok = np.where(acc >= target)[0]
    if not len(ok):
        return float('inf')
    k = ok.max()
    # ties: threshold = conf at k (deliver all with conf >= threshold)
    return float(cs[k])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--labels', required=True)
    p.add_argument('--nodes', required=True)
    p.add_argument('--target', type=float, default=0.90)
    p.add_argument('--out', default='')
    p.add_argument('--final', action='store_true', help='score Test (only once, after Dev/Cal choices are frozen)')
    a = p.parse_args()
    run = Path(a.run)
    R = json.load(open(run / 'run.json')); P = np.load(run / 'pred.npz')
    labels = [json.loads(l) for l in open(a.labels)]
    on = json.load(open(a.nodes)); nodes, parent = on['nodes'], on['parent']
    ids = P['ids']; pn = P['node_prob']
    L = [labels[i] for i in ids]
    split = np.array([x['split'] for x in L]); genes = np.array([x['gene'] for x in L])
    Y = np.array([x['y'] for x in L])
    trainable = np.array(R['trainable'])
    res = dict(run=str(run), args=R['args'], n_train_genes=R['n_train_genes'], best_ep=R['best_ep'])

    # one construct per gene (hash, label-blind) = primary statistical unit
    prim = {}
    for k, x in enumerate(L):
        h = stable('primary-unit-' + x['gene'] + x['tag'])
        if x['gene'] not in prim or h < prim[x['gene']][0]:
            prim[x['gene']] = (h, k)
    primary = np.zeros(len(L), bool); primary[[k for _, k in prim.values()]] = True

    # ---------------- node level
    def node_table(mask):
        rows = []
        for j, n in enumerate(nodes):
            v = mask & (Y[:, j] >= 0)
            npos = int((Y[v, j] == 1).sum()); nneg = int((Y[v, j] == 0).sum())
            ap = float(average_precision_score(Y[v, j], pn[v, j])) if npos and nneg and trainable[j] else None
            # within-parent: among constructs positive for the parent
            wp = None
            if parent[n] is not None and trainable[j]:
                jp = nodes.index(parent[n]); vv = v & (Y[:, jp] == 1)
                if (Y[vv, j] == 1).sum() and (Y[vv, j] == 0).sum():
                    wp = float(average_precision_score(Y[vv, j], pn[vv, j]))
            rows.append(dict(node=n, pos=npos, neg=nneg, unknown=int((mask & (Y[:, j] < 0)).sum()), ap=ap,
                             within_parent_ap=wp, prevalence=npos / max(1, npos + nneg)))
        return rows
    res['nodes_dev'] = node_table(split == 'dev')
    if not a.final:
        split = np.where(split == 'test', 'test_blinded', split)
    res['nodes_test'] = node_table(split == 'test')
    quant = [r['node'] for r in res['nodes_test'] if r['ap'] is not None and r['pos'] >= 10]
    res['test_macro_ap_quant'] = float(np.mean([r['ap'] for r in res['nodes_test'] if r['node'] in quant])) if quant else None
    res['dev_macro_ap'] = float(np.nanmean([r['ap'] for r in res['nodes_dev'] if r['ap'] is not None]))

    # node thresholds on Dev (F1-max) for partial delivery and consistency checks
    thr = np.full(len(nodes), 0.5)
    hp_thr = np.full(len(nodes), np.inf)   # high-precision threshold (Cal precision >= target)
    for j in range(len(nodes)):
        v = (split == 'dev') & (Y[:, j] >= 0)
        if trainable[j] and (Y[v, j] == 1).sum() >= 3:
            cand = np.unique(np.round(pn[v, j], 3))
            f1 = []
            for t in cand:
                pr = pn[v, j] >= t; tp = (pr & (Y[v, j] == 1)).sum()
                f1.append(2 * tp / max(1, pr.sum() + (Y[v, j] == 1).sum()))
            thr[j] = float(cand[int(np.argmax(f1))])
        v = (split == 'cal') & (Y[:, j] >= 0)
        if trainable[j] and (Y[v, j] == 1).sum() >= 5:
            o = np.argsort(-pn[v, j]); yy = Y[v, j][o]; prec = np.cumsum(yy) / np.arange(1, len(yy) + 1)
            ok = np.where(prec >= a.target)[0]
            if len(ok):
                hp_thr[j] = float(pn[v, j][o][ok.max()])
    node_call = pn >= thr

    # ---------------- record level
    res['levels'] = {}
    # template frequencies among the run's training constructs (gene-weighted) for the node-likelihood prior
    sub = set(json.load(open(R['args']['subset_genes']))) if R['args'].get('subset_genes') else None
    train_mask = [x['split'] == 'fit' and (sub is None or x['gene'] in sub) for x in labels]
    gcount = {}
    for x, m in zip(labels, train_mask):
        if m:
            gcount[x['gene']] = gcount.get(x['gene'], 0) + 1

    def implied_y(rec_json):
        exp = {(it[0] if isinstance(it, list) else it) for it in json.loads(rec_json)}
        pos = set()
        for t in exp:
            q = t
            while q is not None:
                pos.add(q); q = parent[q]
        y = np.zeros(len(nodes))
        for j, n in enumerate(nodes):
            if n in pos:
                y[j] = 1
            else:
                q, unk = parent[n], False
                while q is not None:
                    if q in exp:
                        unk = True
                    q = parent[q]
                y[j] = -1 if unk else 0
        return y
    lp = np.log(np.clip(pn, 1e-4, 1 - 1e-4)); lq = np.log(np.clip(1 - pn, 1e-4, 1 - 1e-4))
    res['decoders'] = {}
    for lvl in LEVELS:
        tmpl = R['templates'][lvl]
        Th = P[f't_{lvl}']
        freq = np.full(len(tmpl), 1e-3)
        tix = {r: k for k, r in enumerate(tmpl)}
        for x, m in zip(labels, train_mask):
            if m and x[lvl] in tix:
                freq[tix[x[lvl]]] += 1.0 / gcount[x['gene']]
        Yt = np.stack([implied_y(r) for r in tmpl])                      # [nT, K]
        msk = (Yt >= 0) & trainable[None, :]
        ll = (lp @ (np.where(msk, Yt == 1, 0)).T) + (lq @ (np.where(msk, Yt == 0, 0)).T)  # [N, nT]
        ll = ll + np.log(freq / freq.sum())[None, :]
        nl = np.exp(ll - ll.max(1, keepdims=True)); nl /= nl.sum(1, keepdims=True)
        # 'other' column for compatibility: node-likelihood decoder never predicts other
        nl = np.concatenate([nl * (1 - Th[:, -1:]), Th[:, -1:]], 1)
        pr = Th[:, :-1] * nl[:, :-1]; pr = pr / pr.sum(1, keepdims=True).clip(1e-12) * (1 - Th[:, -1:])
        pr = np.concatenate([pr, Th[:, -1:]], 1)
        decs = {'head': Th, 'nodelik': nl, 'product': pr}
        best_dec, best_sc = None, None
        for dname, T in decs.items():
            top = T.argmax(1); is_other = top == len(tmpl)
            pred = [tmpl[t] if t < len(tmpl) else None for t in top]
            correct = np.array([pr_ is not None and pr_ == x[lvl] for pr_, x in zip(pred, L)], float)
            conf = np.where(is_other, -1, T.max(1))
            dv = (split == 'dev') & primary
            cs, acc, cov, _ = curve(conf[dv], correct[dv]); ok = np.where(acc >= a.target)[0]
            sc = (cov[ok.max()] if len(ok) else 0.0, float(correct[dv].mean()))
            res['decoders'][f'{lvl}:{dname}'] = sc
            if best_sc is None or sc > best_sc:
                best_dec, best_sc = dname, sc
        T = decs[best_dec]
        top = T.argmax(1); pmax = T.max(1)
        is_other = top == len(tmpl)
        pred = [tmpl[t] if t < len(tmpl) else None for t in top]
        truth = [x[lvl] for x in L]
        correct = np.array([pr is not None and pr == tr for pr, tr in zip(pred, truth)], float)
        # consistency: template's implied closure vs node calls on trainable nodes
        cons = np.zeros(len(L))
        for k in range(len(L)):
            if pred[k] is None:
                continue
            cl = closure_of(pred[k], parent)
            implied = np.array([n in cl for n in nodes])
            m = trainable
            cons[k] = float((implied[m] == node_call[k, m]).mean())
        confs = {'pmax': np.where(is_other, -1, pmax),
                 'pmax_x_consistency': np.where(is_other, -1, pmax * cons),
                 'pmax_if_consistent': np.where(is_other | (cons < 1), -1 + pmax, pmax)}
        # choose confidence on Dev: coverage at target acceptance (tie -> area under acc-cov)
        dv = (split == 'dev') & primary
        def dev_score(c):
            cs, acc, cov, _ = curve(c[dv], correct[dv])
            ok = np.where(acc >= a.target)[0]
            return (cov[ok.max()] if len(ok) else 0.0, float(np.trapezoid(acc, cov)))
        scores = {k: dev_score(c) for k, c in confs.items()}
        cname = max(scores, key=lambda k: scores[k])
        conf = confs[cname]
        cl_mask = (split == 'cal') & primary
        t = best_threshold(conf[cl_mask], correct[cl_mask], a.target)
        out = dict(n_templates=len(tmpl), decoder=best_dec, conf_choice=cname, dev_scores=scores, threshold=t)
        for sname, mask in (('cal', cl_mask), ('test', (split == 'test') & primary), ('test_all_constructs', split == 'test'),
                            ('dev', dv)):
            N = int(mask.sum()); deliver = mask & (conf >= t); M = int(deliver.sum()); C = int(correct[deliver].sum())
            out[sname] = dict(N=N, M=M, C=C, acceptance=C / M if M else None, coverage=M / N if N else None,
                              correct_completion=C / N if N else None, acceptance_lower95=cp_lower(C, M) if M else None,
                              acceptance_ci95=cp_two(C, M) if M else None,
                              top1_exact_all=float(correct[mask].mean()) if N else None,
                              template_reachable=float(np.mean([tr in set(tmpl) for tr, mm in zip(truth, mask) if mm])) if N else None)
        # acceptance-coverage curve on test (for figure)
        tm = (split == 'test') & primary
        cs, acc, cov, _ = curve(conf[tm], correct[tm]) if tm.any() else (np.zeros(1),) * 4
        sel = np.unique(np.linspace(0, len(cs) - 1, 200).astype(int))
        out['test_curve'] = dict(conf=cs[sel].tolist(), acceptance=acc[sel].tolist(), coverage=cov[sel].tolist())
        cs, acc, cov, _ = curve(conf[cl_mask], correct[cl_mask])
        sel = np.unique(np.linspace(0, len(cs) - 1, 200).astype(int))
        out['cal_curve'] = dict(conf=cs[sel].tolist(), acceptance=acc[sel].tolist(), coverage=cov[sel].tolist())
        # strata on test primary
        strata = {}
        n_obs = np.array([x['n_obs'] for x in L]); weak = np.array([', 1]' in x['rec_lw'] for x in L])
        depth = {n: 0 for n in nodes}
        for n in nodes:
            d, q = 0, parent[n]
            while q is not None:
                d += 1; q = parent[q]
            depth[n] = d
        fine = np.array([any(depth[t] >= 2 for t in x['explicit']) for x in L])
        nc = {}
        for x in L:
            nc.setdefault(x['gene'], set()).add(x['rec_lw'])
        ncdis = np.array([len(nc[x['gene']]) > 1 for x in L])
        for nm, sm in (('single_observation', n_obs == 1), ('multi_observation', n_obs >= 2), ('has_weak_or_lt10', weak),
                       ('fine_structure_depth2plus', fine), ('nc_records_differ', ncdis)):
            mask = tm & sm; deliver = mask & (conf >= t)
            N = int(mask.sum()); M = int(deliver.sum()); C = int(correct[deliver].sum())
            strata[nm] = dict(N=N, M=M, C=C, acceptance=C / M if M else None, coverage=M / N if N else None)
        out['test_strata'] = strata
        # partial delivery for test-primary constructs not delivered complete
        notc = tm & ~(conf >= t)
        calls = (pn >= hp_thr) & trainable
        delivered = calls[notc]; yv = Y[notc]
        tp = int(((delivered) & (yv == 1)).sum()); fp = int(((delivered) & (yv == 0)).sum()); unk = int(((delivered) & (yv < 0)).sum())
        out['partial'] = dict(constructs_not_complete=int(notc.sum()),
                              constructs_with_partial=int(delivered.any(1).sum()),
                              review_only=int((~delivered.any(1)).sum()),
                              node_calls=int(delivered.sum()), tp=tp, fp=fp, unknown=unk,
                              precision=tp / max(1, tp + fp),
                              recall=tp / max(1, int(((yv == 1) & trainable[None, :]).sum())),
                              reference_positive_nodes=int(((yv == 1) & trainable[None, :]).sum()))
        res['levels'][lvl] = out
        # examples for figure (test primary): ids of correct / wrong delivered, and review
        if lvl == 'rec_lw':
            ex = []
            for k in np.where(tm)[0]:
                ex.append(dict(gene=L[k]['gene'], tag=L[k]['tag'], conf=float(conf[k]), delivered=bool(conf[k] >= t),
                               correct=bool(correct[k]), pred=pred[k], truth=truth[k], official=None))
            res['test_primary_records'] = ex
    res['node_thresholds'] = dict(zip(nodes, thr.tolist()))
    res['node_hp_thresholds'] = dict(zip(nodes, [None if not np.isfinite(x) else x for x in hp_thr.tolist()]))
    outp = Path(a.out) if a.out else run / 'records.json'
    json.dump(res, open(outp, 'w'), indent=1)
    lw = res['levels']['rec_lw']
    print(json.dumps(dict(run=str(run), dev_macro_ap=res['dev_macro_ap'], test_macro_ap=res['test_macro_ap_quant'],
                          decoder=lw['decoder'], conf=lw['conf_choice'], thr=lw['threshold'], decoders=res['decoders'],
                          cal={k: lw['cal'][k] for k in ('acceptance', 'coverage')},
                          test={k: lw['test'][k] for k in ('N', 'M', 'C', 'acceptance', 'coverage', 'acceptance_lower95', 'top1_exact_all', 'template_reachable')},
                          dev={k: lw['dev'][k] for k in ('acceptance', 'coverage', 'top1_exact_all')}), indent=0))


if __name__ == '__main__':
    main()
