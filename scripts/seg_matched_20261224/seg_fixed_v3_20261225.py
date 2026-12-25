"""Round 3 (user decision 2026-12-25): one fixed recipe for all 12 models, no validation set.
Last layer only, dense token grid (36/37/55), each model's own normalisation, official train -> official test, 5 seeds, E20.
LR/WD per dataset = the best last-layer setting of BioPano in round 2 (dense grid, validation mIoU), applied unchanged to every model."""
import argparse, json, shutil, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import seg_matched_v2_fast as A
import numpy as np, torch
V = A.V; PROTO = 'seg-fixed-recipe-last-layer-dense-grid-v3-20261225'
RECIPE = {'cellpose': (0.003, 0.0001), 'conic': (0.003, 0.0001), 'livecell': (0.003, 0.0001), 'monuseg': (0.001, 0.0001),
          'multimodal_cellseg': (0.0001, 0.0001), 'pannuke': (0.01, 0.0001), 'tissuenet': (0.001, 0.0001)}
TRAIN = {'cellpose': ['train', 'val'], 'conic': ['train', 'val'], 'monuseg': ['train']}   # these 'val' parts are slices of the official training set
ALLP = V.parts
class EncL(V.Encoder):
    layers = ['last']
    def __call__(s, x): y = super().__call__(x); s.last_dim = y.shape[1]; return y

def run(a):
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.set_num_threads(4); enc = None
    for ds in a.datasets:
        nc, mode = V.DATA[ds][3:]; g = A.grids(a.model, ds)[-1]; lr, wd = RECIPE[ds]
        rot = [('fold1', 'fold3'), ('fold2', 'fold3'), ('fold3', 'fold1')] if ds == 'pannuke' else [(None, 'test')]
        outs = [a.out/a.model/ds/(f'{r[0]}-to-{r[1]}' if r[0] else 'official') for r in rot]
        if all((o/'result.json').exists() for o in outs): print('have', ds, flush=True); continue
        need = list(ALLP(ds)) if ds == 'pannuke' else TRAIN.get(ds, ['train'])+['test']
        d = a.cache/a.model/f'{ds}_g{g}'
        if not (d/'COMPLETE.json').exists():
            if enc is None: enc = EncL(a.model, a.checkpoint, a.config)
            V.parts = lambda _ds, need=need: tuple(need); d = A.extract(enc, a, ds, g); V.parts = ALLP
        import gc; enc = None; gc.collect(); torch.cuda.empty_cache()   # free the backbone before training heads (32 GB cards)
        ext = json.loads((d/'COMPLETE.json').read_text())
        for r, out in zip(rot, outs):
            if (out/'result.json').exists(): continue
            out.mkdir(parents=True, exist_ok=True); t0 = time.time(); trp = [r[0]] if r[0] else TRAIN.get(ds, ['train'])
            pool, tp = A.Pool(d, trp, a.gpu_gb), A.Pool(d, [r[1]], a.gpu_gb); res = []
            for seed in range(5): res += A.evaluate(tp, np.arange(tp.n), A.train(pool, np.arange(pool.n), nc, mode, [('last', lr, wd)], seed), nc, out/f'test_cm_seed{seed}.npz')
            m = [100*x['mDice'] for x in res]
            sel = dict(protocol=PROTO, model=a.model, dataset=ds, train_parts=trp, test_part=r[1], grid=g, layers='last', lr=lr, wd=wd, epochs=V.EPOCHS, batch=V.BS,
                       recipe_source='BioPano best last-layer LR/WD in round 2 (dense grid, validation mIoU); same for all models', test=res, n_train=pool.n, n_test=tp.n,
                       mDice=[float(np.mean(m)), float(np.std(m, ddof=1))], extraction=ext, seconds=time.time()-t0)
            (out/'result.tmp').write_text(json.dumps(sel, indent=1)); (out/'result.tmp').replace(out/'result.json')
            print('RESULT', a.model, ds, r, lr, wd, sel['mDice'], pool.n, tp.n, f"{sel['seconds']:.0f}s", flush=True); del pool, tp; torch.cuda.empty_cache()
        if not a.keep: shutil.rmtree(d)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--model', required=True); p.add_argument('--datasets', nargs='+', default=['monuseg', 'cellpose', 'conic', 'multimodal_cellseg', 'pannuke', 'tissuenet', 'livecell'])
    p.add_argument('--cache', type=Path, required=True); p.add_argument('--out', type=Path, required=True); p.add_argument('--checkpoint'); p.add_argument('--config'); p.add_argument('--batch', type=int, default=4)
    p.add_argument('--workers', type=int, default=4); p.add_argument('--limit', type=int, default=0); p.add_argument('--gpu-gb', type=float, default=10); p.add_argument('--keep', action='store_true'); run(p.parse_args())
