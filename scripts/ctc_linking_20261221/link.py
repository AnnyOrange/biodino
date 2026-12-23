"""Detector-free assignment from candidate geometry and frozen cosine similarities."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching


class Scene:
    def __init__(self, path):
        with np.load(path) as f:
            self.ptr, self.nodes, self.pairs, self.geom = [f[k] for k in ('ptr','nodes','pairs','geom')]
        self.size,self.diam = self.nodes[:,:2].T
        self.xy = self.nodes[:,2:]
        self.frame = np.repeat(np.arange(len(self.ptr)-1), np.diff(self.ptr))
        i,j = self.pairs.T
        assert (self.frame[j]-self.frame[i]==1).all()
        self.ratio = self.size[j]/self.size[i]
        self.dist,self.iou = self.geom.T
        self.edgestart = np.searchsorted(self.frame[j],np.arange(len(self.ptr)))
        self.div_candidates = self.division_pairs()

    def division_pairs(self):
        # Two daughters have similar size, lie on opposite sides of the parent,
        # and together cover roughly one cell. No labels enter these tests.
        p,q = self.pairs.T
        ok = (self.ratio>.18)&(self.ratio<1.08)&(self.dist<1.1)
        ids = np.flatnonzero(ok)
        ids = ids[np.argsort(p[ids],kind='stable')]
        start,end = [],[]
        for k in range(1, len(ids)):
            same = (p[ids[:-k]]==p[ids[k:]])
            if not same.any():
                break
            start.append(ids[:-k][same])
            end.append(ids[k:][same])
        if not start:
            return (np.array([],dtype=int),)*3 + (np.array([]),)
        u,v = np.concatenate(start),np.concatenate(end)
        a,b,c = p[u],q[u],q[v]
        r,s = self.ratio[u],self.ratio[v]
        offset = np.linalg.norm((self.xy[b]+self.xy[c])*.5-self.xy[a],axis=1)/self.diam[a]
        score = offset + .28*np.abs(np.log(r+s)) + .20*np.abs(np.log(r/s)) + .12*(self.dist[u]+self.dist[v])
        return a,b,c,score

    def predict(self, iou_weight, gate, split, gap, appearance=None):
        # A private dummy column permits an unmatched source. Destination
        # uniqueness is enforced jointly with sources in a minimum-cost assignment.
        n=len(self.nodes)
        src,dst = self.pairs.T
        cost = self.dist + iou_weight*(1-self.iou) + .15*np.abs(np.log(self.ratio))
        if appearance is not None:
            cost = cost + appearance
        cut = gate+iou_weight
        prev = np.full(n,-1,np.int32)
        nxt = np.full(n,-1,np.int32)
        for t in range(1,len(self.ptr)-1):
            a,b,c = self.ptr[t-1:t+2]
            if a==b or b==c:
                continue
            sl = slice(self.edgestart[t],self.edgestart[t+1])
            take = cost[sl]<cut
            ii,jj = src[sl][take]-a,dst[sl][take]-b
            vals = cost[sl][take]
            if b-a<180:
                mat = np.full((b-a,c-a),cut+1,dtype='float64')
                mat[ii,jj] = vals
                np.fill_diagonal(mat[:,c-b:],cut)
                row,col = linear_sum_assignment(mat)
            else:
                dummies = np.arange(b-a)
                mat = csr_matrix((np.r_[vals,np.full(b-a,cut)]+1e-6,
                                 (np.r_[ii,dummies],np.r_[jj,dummies+c-b])),shape=(b-a,c-a))
                row,col = min_weight_full_bipartite_matching(mat)
            ok = col<c-b
            left,right = row[ok]+a,col[ok]+b
            prev[right],nxt[left] = left,right

        division = np.zeros(n,bool)
        a,b,c,score = self.div_candidates
        possible = (score<split) & ((prev[b]<0)|(prev[b]==a)) & ((prev[c]<0)|(prev[c]==a))
        possible &= (nxt[a]<0)|(nxt[a]==b)|(nxt[a]==c)
        ix = np.flatnonzero(possible)
        for k in ix[np.argsort(score[ix])]:
            i,j,l = a[k],b[k],c[k]
            if division[j] or division[l] or nxt[i]==-2:
                continue
            prev[j]=prev[l]=i
            division[j]=division[l]=True
            nxt[i]=-2

        # Reconnect orphan ends and starts across up to two missing frames.
        if gap:
            for dt in (2,3):
                for t in range(dt,len(self.ptr)-1):
                    x,y = self.ptr[t-dt:t-dt+2]
                    i = np.flatnonzero(nxt[x:y]==-1)+x
                    x,y = self.ptr[t:t+2]
                    j = np.flatnonzero(prev[x:y]==-1)+x
                    if len(i)==0 or len(j)==0:
                        continue
                    d = cdist(self.xy[i],self.xy[j])/((self.diam[i,None]+self.diam[j])*.5)
                    d += .25*np.abs(np.log(self.size[i,None]/self.size[j]))
                    lim = gap*np.sqrt(dt/2)
                    r,s = linear_sum_assignment(np.minimum(d,lim))
                    good = d[r,s]<lim
                    u,v = i[r[good]],j[s[good]]
                    prev[v],nxt[u] = u,v
        return prev,division


def trajectories(scene,prev,division):
    ids=np.zeros(len(prev),dtype=int)
    tracks=[]
    for k,p in enumerate(prev):
        t=scene.frame[k]
        if p<0 or division[k]:
            ids[k]=len(tracks)+1
            tracks.append([ids[k],t,t,ids[p] if p>=0 else 0])
        else:
            ids[k]=ids[p]
            tracks[ids[p]-1][2]=t
    return ids,np.array(tracks,dtype=int).reshape(-1,4)
