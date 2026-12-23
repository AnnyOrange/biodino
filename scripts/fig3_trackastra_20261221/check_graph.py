"""Independent replay of graph edits via py-ctcmetrics on the saved predictions."""
import json, numpy as np, networkx as nx
from pathlib import Path
from ctc_metrics.utils.representations import count_acyclic_graph_correction_operations
from ctc_metrics.metrics.technical.lnk import lnk
from ctc_metrics.metrics.biological.ct import ct
from ctc_metrics.metrics.biological.tf import tf

def check(p):
    item=json.loads(p.read_text())
    d=item['dataset']
    with np.load('objects/'+d+'_01.truth.npz') as z:
        keys,tracks=z['keys'],z['tracks']
    edges=np.load(p.parent/'edges.npy')
    g=nx.DiGraph()
    g.add_nodes_from(range(len(keys)))
    g.add_edges_from(edges)
    assert len(g.edges)==len(edges) and all(keys[i,0]+1==keys[j,0] for i,j in edges)
    assert all(g.in_degree(i)<=1 and g.out_degree(i)<=2 for i in g)
    paths=g.copy()
    paths.remove_edges_from((i,j) for i,j in g.edges if g.out_degree(i)>1)
    ids=np.zeros(len(keys),int)
    records=[]
    for k,nodes in enumerate(nx.weakly_connected_components(paths),start=1):
        start,end=min(nodes),max(nodes)
        ids[list(nodes)]=k
        parent=next(g.predecessors(start),None)
        records.append((k,keys[start,0],keys[end,0],ids[parent] if parent is not None else 0))
    pred=np.asarray(records)
    a=[keys[keys[:,0]==t,1].tolist() for t in range(keys[-1,0]+1)]
    b=[ids[keys[:,0]==t].tolist() for t in range(keys[-1,0]+1)]
    edits=count_acyclic_graph_correction_operations(tracks,pred,list(map(np.sort,a)),list(map(np.sort,b)),a,b)
    replay={'CT':ct(pred,tracks,a,a,b),'TF':tf(tracks,a,a,b),'LNK':lnk(**edits)}
    for metric in ['EA','ED','EC']:
        assert edits[metric]==item[metric],(p,metric,edits[metric],item[metric])
    for k,v in replay.items():
        assert abs(v-item[k])<1e-10,(p,k,item[k],v)
    p.with_name('audit.ok').write_text('recomputed with py-ctcmetrics\n')

if __name__=='__main__':
    i=0
    for p in sorted(Path('pilot').glob('*/*/*/result.json')):
        if not p.with_name('audit.ok').exists():
            check(p)
            i+=1
    print('Checked',i)
