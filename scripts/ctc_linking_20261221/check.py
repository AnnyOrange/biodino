from prepare import ROOT,PILOT
from evaluate import Reference
from link import Scene
import numpy as np
for domain in PILOT:
    fn=domain+'_01.npz'
    s=Scene(ROOT/'inputs'/fn)
    y=Reference(s,ROOT/'truth'/fn)
    exact=np.maximum(y.prev,y.parent)
    ref=y.score(s,(exact,y.parent>=0),True)
    assert ref['LNK_local']==1 and ref['observed_link_F1']==1 and ref['CT']==1,ref
    assert y.score(s,(np.full_like(exact,-1),y.parent>=0))==0
    assert y.score(s,(exact,y.parent<0))<1
    print(domain,'reference and empty checks passed',ref)
    print('dry run',y.score(s,s.predict(.3,.68,.65,.6),True))
