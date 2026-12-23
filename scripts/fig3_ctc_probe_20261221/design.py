"""Locked 2D tracking comparison. The two endpoints use common unmasked cell-centred crops."""
from pathlib import Path
import os, hashlib
work=Path(os.environ['WORK'])
sets=['DIC-C2DH-HeLa','Fluo-N2DL-HeLa','PhC-C2DH-U373','Fluo-C2DL-MSC','Fluo-N2DH-GOWT1','BF-C2DL-MuSC','BF-C2DL-HSC','PhC-C2DL-PSC']
models=['cytoself','chief','musk','deepcellmorpho','uni','virchow','gigapath','hoptimus0','genbio_pathfm','gpfm','official','ck26383']
width=96
def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
