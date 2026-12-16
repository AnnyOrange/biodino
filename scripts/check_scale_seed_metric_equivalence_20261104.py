import ast,hashlib,json,subprocess,sys,types,math
from pathlib import Path
import numpy as np,torch
from sklearn.cluster import MiniBatchKMeans,KMeans
torch.set_num_threads(1)
root=Path('/mnt/huawei_deepcad/dinov3');out=root/'outputs/02_eval_runs/scale_seed_fmid_single_20261104/validation';sources={}
for name in ['dinov3/eval/bio_frozen_eval/retrieval_clustering.py','scripts/run_external4_fixedbudget_model.py']:
 old=subprocess.check_output(['ssh','-o','BatchMode=yes','suxin-8H100-1','cat','/home/suxin/project/dinov3/'+name],text=True);sources[name]=(old,(root/name).read_text());(out/('h100_'+Path(name).name)).write_text(old)
def load(source,names):
 tree=ast.parse(source);defs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
 env=dict(np=np,torch=torch,math=math,MiniBatchKMeans=MiniBatchKMeans,KMeans=KMeans)
 exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*defs],type_ignores=[])),'<real-source-functions>','exec'),env)
 return env
names=['retrieval_metrics','query_gallery_metrics','clustering_metrics','remap_labels'];a,b=[load(s,names) for s in sources['dinov3/eval/bio_frozen_eval/retrieval_clustering.py']]
rng=np.random.default_rng(824);x=rng.normal(size=(256,48)).astype('float32');y=np.arange(256)%8;tests={}
for name,args,kw in [('retrieval_metrics',[x,y],{}),('query_gallery_metrics',[x[:128],y[:128],x[128:],y[128:]],{'metric_device':'cpu'}),('clustering_metrics',[x,y],{'seed':0})]:
 left=a[name](*[v.copy() for v in args],**kw);right=b[name](*[v.copy() for v in args],**kw);assert left==right,(name,left,right);tests[name]='EXACT_EQUAL'
a,b=[load(s,['rxrx3_result','finite']) for s in sources['scripts/run_external4_fixedbudget_model.py']]
meta=dict(rows=[dict(split='gallery' if i<128 else 'query') for i in range(256)],protocol_id='crispr-query-guide-plate-disjoint-all-eligible-genes-v1')
assert a['rxrx3_result'](x.copy(),y,meta)==b['rxrx3_result'](x.copy(),y,meta,seed=0);tests['rxrx3_result_seed0']='EXACT_EQUAL'
(out/'h100_remaining_code_review.json').write_text(json.dumps(dict(tests=tests,review='Diffs add retained predictions/sample outputs; selected seed0 rules unchanged. Center probe diff only saves logits/labels/predictions/head, without changing losses, thresholds, train or metric arithmetic. Silhouette seed0 unchanged. This verifies code-path compatibility, not equality of scores across model weights.'),indent=2)+'\n');print(tests)
