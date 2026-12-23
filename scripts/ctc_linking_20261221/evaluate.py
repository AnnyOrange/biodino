"""Local CLB-style scoring. GT belongs only to this module."""
import sys
from pathlib import Path
import numpy as np
from link import trajectories
sys.path.insert(0,str(Path('outputs/02_eval_runtime/py-ctcmetrics').resolve()))
from ctc_metrics.metrics.biological.ct import ct
from ctc_metrics.metrics.biological.tf import tf
from ctc_metrics.metrics.biological.bc import bc,raw_division_metrics
from ctc_metrics.metrics.biological.cca import cca
from ctc_metrics.metrics.biological.bio import bio
from ctc_metrics.metrics.technical.lnk import lnk


class Reference:
    def __init__(self,scene,path):
        with np.load(path) as f:
            self.m=f['mapping']
            orig=f['tracks']
        m=self.m
        assert len(m)==len(scene.nodes) and np.all(m>0), 'unmatched marker'
        self.t=scene.frame
        order=np.argsort(m,kind='stable')
        ids,pos=np.unique(m[order],return_index=True)
        first,last=order[pos],order[np.r_[pos[1:],len(m)]-1]
        self.starts=dict(zip(ids,first))
        ends=dict(zip(ids,last))
        assert np.isin(ids,orig[:,0]).all()
        self.ref=orig[np.isin(orig[:,0],ids)].copy()
        self.ref[~np.isin(self.ref[:,3],ids),3]=0
        self.parent=np.full(len(m),-1,int)
        self.prev=np.full(len(m),-1,int)
        self.prev[order[1:]]=order[:-1]
        self.prev[first]=-1
        assert np.all(self.t[self.prev[self.prev>=0]]<self.t[self.prev>=0])
        for row in self.ref:
            k,_,_,p=row
            row[1],row[2]=self.t[self.starts[k]],self.t[ends[k]]
            if p:
                self.parent[self.starts[k]]=ends[p]
        self.n_edges=int((self.ref[:,2]-self.ref[:,1]).sum()+(self.ref[:,3]>0).sum())
        self.n_observed=int((self.prev>=0).sum()+(self.parent>=0).sum())
        assert self.n_edges>0

    def score(self,scene,result,full=False):
        prev,division=result
        j=np.flatnonzero(prev>=0)
        i=prev[j]
        correct=(i==self.prev[j])|(i==self.parent[j])
        gap=self.t[j]-self.t[i]
        # Correct consecutive observations of the same identity restore its
        # missing intermediate links. An incorrect bridge gets no gap credit.
        n_correct=int(np.where(i==self.prev[j],gap,correct.astype(int)).sum())
        wrong_semantics=correct & ((i==self.parent[j])!=division[j])
        ec=int(wrong_semantics.sum())
        ed=int((~correct).sum())
        ea=self.n_edges-n_correct
        assert ea>=0
        score=lnk(ED=ed,EA=ea,EC=ec,num_edges=self.n_edges)
        if not full:
            return score
        ids,comp=trajectories(scene,prev,division)
        assert (ids>0).all()
        assert len(np.unique(self.t*int(ids.max()+1)+ids))==len(ids)
        labels=[[] for _ in scene.ptr[:-1]]
        rm=[[] for _ in labels]
        cm=[[] for _ in labels]
        for k,a,b,_ in self.ref:
            for t in range(a,b+1):
                labels[t].append(k)
        for t,k,l in zip(self.t,self.m,ids):
            rm[t].append(k)
            cm[t].append(l)
        for u,v in zip(i[(gap>1)&(i==self.prev[j])&~division[j]],j[(gap>1)&(i==self.prev[j])&~division[j]]):
            for t in range(self.t[u]+1,self.t[v]):
                rm[t].append(self.m[u])
                cm[t].append(ids[u])
        ctval=ct(comp,self.ref,labels,rm,cm)
        tfval=tf(self.ref,labels,rm,cm)
        bcval=bc(*raw_division_metrics(comp,self.ref,rm,cm,i=2))
        ccaval=cca(comp,self.ref)
        bioval=bio(ctval,tfval,bcval,ccaval)
        return dict(LNK_local=score,ED=ed,EA=ea,EC=ec,ref_edges=self.n_edges,
                    observed_link_F1=2*(int(correct.sum())-ec)/(len(j)+self.n_observed),
                    CT=ctval,TF=tfval,BC2=bcval,CCA=ccaval,BIO2_local=bioval,
                    OP_CLB2_local=(score+bioval)/2,pred_tracks=len(comp),ref_tracks=len(self.ref))
