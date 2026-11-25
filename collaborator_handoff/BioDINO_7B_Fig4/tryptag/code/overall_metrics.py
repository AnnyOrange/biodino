"""Overall coverage / precision / recall on Test (all 1,558 Test genes, one construct per gene, one rule: node calls at the
Cal-locked high-precision thresholds), gene-level bootstrap 95% CI for the first run (2,000 resamples, rng 0), and mean ± SD
over the given seed runs.  Usage: python overall_metrics.py --root ROOT --runs runs_s256/<cfg>_s0 runs_s256/<cfg>_s1 runs_s256/<cfg>_s2 --out fig4c_overall_metrics.csv
Each run dir must contain run.json, pred.npz and records_final.json (written by orchestrate.py)."""
import argparse, os, json, hashlib, csv, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--out', required=True)
A_ = ap.parse_args(); os.chdir(A_.root)
L=[json.loads(l) for l in open('labels_v2.jsonl')]; nodes=json.load(open('ontology_nodes.json'))['nodes']
def stable(x): return int(hashlib.sha256(x.encode()).hexdigest()[:12],16)
prim={}
for i,x in enumerate(L):
    if x['split']!='test': continue
    h=stable('primary-unit-'+x['gene']+x['tag'])
    if x['gene'] not in prim or h<prim[x['gene']][0]: prim[x['gene']]=(h,i)
units=[i for _,i in prim.values()]
def per_unit(run):
    R=json.load(open(run+'/run.json')); P=np.load(run+'/pred.npz'); rec=json.load(open(run+'/records_final.json'))
    tr=np.array(R['trainable']); hp=np.array([np.inf if rec['node_hp_thresholds'][n] is None else rec['node_hp_thresholds'][n] for n in nodes])
    pos={int(i):k for k,i in enumerate(P['ids'])}; pn=P['node_prob']; rows=[]
    for i in units:
        y=np.array(L[i]['y']); c=(pn[pos[i]]>=hp)&tr
        rows.append((int(c.any()), int((c&(y==1)).sum()), int((c&(y==0)).sum()), int((c&(y<0)).sum()), int((y==1).sum())))
    return np.array(rows)
def met(a):
    cov=a[:,0].mean(); tp,fp,pos=a[:,1].sum(),a[:,2].sum(),a[:,4].sum(); return np.array([cov, tp/(tp+fp), tp/pos])
A=[per_unit(r) for r in A_.runs]; S=np.array([met(a) for a in A])
a=A[0]; rng=np.random.default_rng(0); B=np.array([met(a[rng.integers(0,len(a),len(a))]) for _ in range(2000)])
lo,hi=np.percentile(B,2.5,0),np.percentile(B,97.5,0)
tp,fp,unk,pos=a[:,1].sum(),a[:,2].sum(),a[:,3].sum(),a[:,4].sum()
num=[int(a[:,0].sum()), int(tp), int(tp)]; den=[len(a), int(tp+fp), int(pos)]
names=['Coverage','Precision','Recall']
defs=['Test genes receiving >=1 localisation suggestion / all Test genes',
      'Suggestions agreeing with the TrypTag expert reference / judgeable suggestions',
      'Reference localisations (ontology nodes incl. ancestors) recovered / all reference localisations']
with open(A_.out,'w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['metric','value','ci95_low','ci95_high','numerator','denominator']+[f'run{k}' for k in range(len(A))]+['seed_mean','seed_sd','definition'])
    for j in range(3):
        w.writerow([names[j], round(float(S[0,j]),4), round(float(lo[j]),4), round(float(hi[j]),4), num[j], den[j]]
                   + [round(float(S[k,j]),4) for k in range(len(A))]
                   + [round(float(S[:,j].mean()),4), round(float(S[:,j].std(ddof=1)),4) if len(A)>1 else '', defs[j]])
print(open(A_.out).read())
print('unjudgeable (finer than reference) calls, seed 0:', int(unk), '| precision if counted wrong:', round(float(tp/(tp+fp+unk)),4))
