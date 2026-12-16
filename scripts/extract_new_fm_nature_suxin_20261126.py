import json, glob, csv, statistics, sys, os
R = '/data_2/suxin/runs/fm_uni_layerscale_rerun_20261106/hd/dinov3/outputs/02_eval_runs/unified_paper/results'
MODELS = ['musk', 'mstar', 'virchow', 'chief', 'deepcellmorpho', 'deepcellmorpho_xb', 'gpfm']
REG = {'bbbc005', 'bbbc013', 'conic-cell-count', 'livecell-cell-count', 'allen-cell-volume'}
out = []
def add(m, fam, task, ds, budget, fold, metric, vals, src):
    vals = [float(v) for v in vals]
    out.append(dict(model=m, family=fam, task=task, dataset=ds, budget=budget, fold=fold, metric=metric,
                    value=statistics.mean(vals), sd=statistics.stdev(vals) if len(vals) > 1 else '', n_values=len(vals), source=src))
def one(m):
    b = f'{R}/{m}'
    for f in sorted(glob.glob(f'{b}/global/*/component_result.json')):
        d = json.load(open(f)); ds = d['dataset']
        if ds in REG:
            add(m, '回归', 'regression', ds, '', 'fixed', 'r2', [d['r2']], f); add(m, '回归', 'regression', ds, '', 'fixed', 'mae', [d['mae']], f)
        elif ds == 'chestmnist':
            add(m, '分类', 'classification', ds, '', 'fixed', 'macro_auc', [d['macro_auc']], f)
        else:
            add(m, '分类', 'classification', ds, '', 'fixed', 'balanced_accuracy', [d['balanced_accuracy']], f)
    for f in sorted(glob.glob(f'{b}/retrieval_clustering/*/component_result.json')):
        d = json.load(open(f)); ds = d['dataset']
        add(m, '检索', 'retrieval', ds, '', 'fixed', 'recall_at_1', [json.load(open(d['retrieval_result'].replace('/mnt/huawei_deepcad', '/data_2/suxin/runs/fm_uni_layerscale_rerun_20261106/hd')))['metrics']['recall_at_1']], f)
        cl = [json.load(open(p.replace('/mnt/huawei_deepcad', '/data_2/suxin/runs/fm_uni_layerscale_rerun_20261106/hd')))['metrics']['nmi'] for p in d['clustering_results']]
        add(m, '聚类', 'clustering', ds, '', 'fixed', 'nmi', cl, f)
    for ds in ('bbbc038', 'conic', 'livecell'):
        fs = sorted(glob.glob(f'{b}/detection_proxy/{ds}/seed*/component_result.json'))
        add(m, '检测代理', 'detection_proxy', ds, '', 'fixed', 'test_patch_f1', [json.load(open(x))['test_patch_f1'] for x in fs], fs[0])
    fs = sorted(glob.glob(f'{b}/native_box/bccd/seed*/component_result.json'))
    add(m, '框检测', 'box_detection', 'bccd', '', 'fixed', 'bbox_ap_50_95', [json.load(open(x))['metrics']['bbox_ap_50_95'] for x in fs], fs[0])
    fs = sorted(glob.glob(f'{b}/bbbc038_official/seed*/component_result.json'))
    for st in ('stage1', 'stage2'):
        add(m, '实例分割', 'instance_segmentation', 'bbbc038-official', '', st, 'dsb_mean_precision', [json.load(open(x))['stages'][st]['metrics']['dsb_mean_precision'] for x in fs], fs[0])
    for budget in (20, 50):
        segs = sorted(set(glob.glob(f'{b}/segmentation/*/*/E{budget}/seed*/component_result.json')) | set(glob.glob(f'{b}/segmentation_refit/*/*/E{budget}/seed*/component_result.json')))
        groups = {}
        for x in segs:
            parts = x.split('/'); ds, split = parts[-5], parts[-4]
            groups.setdefault((ds, split), []).append(json.load(open(x))['test']['mDice'])
        pan = []
        for (ds, split), v in sorted(groups.items()):
            fold = split if ds == 'pannuke' else 'fixed'
            add(m, '语义分割', 'segmentation', ds, budget, fold, 'mDice', v, f'{b}/segmentation/{ds}/{split}')
            if ds == 'pannuke': pan.append(v)
        if len(pan) == 3:
            per_seed = [statistics.mean(s) for s in zip(*pan)]
            add(m, '语义分割', 'segmentation', 'pannuke', budget, 'mean_of_3_rotations', 'mDice', per_seed, 'derived from the three PanNuke rotation rows')
for m in MODELS:
    n0 = len(out)
    try: one(m)
    except (IndexError, FileNotFoundError, KeyError) as e:
        del out[n0:]; print(f'skip {m}: incomplete ({e!r})', file=sys.stderr)
w = csv.DictWriter(sys.stdout, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
