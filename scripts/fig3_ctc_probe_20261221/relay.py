"""Deliver only pooled 2-D features. Publish files on hxw after hash verification."""
import time,subprocess,os
from design import work,sets,sha
host='5090-hxw-xzj'
remote='/data/xzj/fig3_ctc_probe_20261221'
names=['official','genbio_pathfm','gigapath','hoptimus0','uni','cytoself']
todo=[(name,d+'_'+s+'.npz') for d in sets for name in names for s in ('01','02')]
dest=work/'receipts'
dest.mkdir(exist_ok=True)
subprocess.run(['ssh',host,'cd '+remote+' && mkdir -p '+' '.join('features/'+x for x in names)],check=True)
while todo:
    if (work/'STOP').exists():raise InterruptedError
    for name,fn in todo[:]:
        p=work/'features'/name/fn
        if not p.exists():
            if (work/'logs'/(name+'.failure')).exists():raise RuntimeError(name)
            continue
        mark=dest/(name+'_'+fn+'.verified')
        if not mark.exists():
            digest=sha(p)
            path='features/'+name+'/'+fn
            for trial in range(6):
                if (work/'STOP').exists():raise InterruptedError
                if subprocess.call(['rsync','-rt','--partial-dir=.part','--timeout=180',str(p),host+':'+remote+'/'+path+'.incoming'])==0 and subprocess.call(['ssh',host,f"cd {remote} && echo '{digest}  {path}.incoming' | sha256sum -c - && mv {path}.incoming {path}"])==0:
                    mark.write_text(digest+'\n')
                    break
                time.sleep(30)
            else:raise RuntimeError(path)
        todo.remove((name,fn))
    if todo:time.sleep(15)
print('finished all remote inputs')
