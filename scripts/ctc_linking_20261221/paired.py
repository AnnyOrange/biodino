"""Descriptive paired differences on complete sets only. Positive favors the checkpoint."""
import numpy as np


def differences(method,mode,scope,base,model,rows,compare):
    assert [r['domain'] for r in rows]==[r['domain'] for r in compare]
    d=np.array([(float(a['LNK_local'])-float(b['LNK_local']))*100 for a,b in zip(rows,compare)])
    n=len(d)
    rng=np.random.default_rng(20261221)
    means=d[rng.integers(n,size=(20000,n))].mean(axis=1)
    lo,hi=np.percentile(means,[2.5,97.5])
    leave_one_out=(d.sum()-d)/(n-1)
    return dict(scope=scope,method=method,protocol=mode,model=model,comparator=base,
                n=n,mean_delta_pp=d.mean(),median_delta_pp=np.median(d),
                win=int((d>0).sum()),tie=int((d==0).sum()),loss=int((d<0).sum()),
                bootstrap_low_pp=lo,bootstrap_high_pp=hi,leave_one_out_min_pp=leave_one_out.min(),
                leave_one_out_max_pp=leave_one_out.max())
