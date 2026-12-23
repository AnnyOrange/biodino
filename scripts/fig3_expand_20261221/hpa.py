import os,sys,csv,json,hashlib
from pathlib import Path
import numpy as np,torch
from PIL import Image
from dinov3.eval.bio_frozen_eval.datasets import CHAMMIClassificationDataset
from dinov3.eval.bio_frozen_eval.encoder import Dinov3CkptEncoder,extract_features
from retrieval import score
from torch.utils.data import Dataset
root=Path(os.environ['BENCH'])
work=Path(os.environ['WORK'])
model=sys.argv[1]
class Gene(Dataset):
    def __len__(self):return len(rows)
    def __getitem__(self,i):
        r=rows[i]
        path=root/'Retrieval_Clustering/HPA_Subcellular/images'/r['filename']
        return Image.open(path).convert('RGB'),int(r['code']),str(path)
def make_encoder(name):
    if name.startswith('ck') or name=='official':
        if name=='official':
            weight=Path('/mnt/huawei_deepcad/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth')
            config=work/'official_evalfp32.yaml'
        else:
            run=Path('/data/xzj/7b_ld094_hxw_20261204')
            step=name[2:]
            weight=run/'weights'/step/'teacher_checkpoint.pth'
            config=run/f'train_config_{step}_suxin_evalfp32.yaml'
            mark=(weight.parent/'VERIFIED').read_text().split()
            assert mark[:2]==['VERIFIED',step]
            with weight.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==mark[2]
            print('verified',mark)
        enc=Dinov3CkptEncoder(weight,config,'cuda:0',1,True,torch.bfloat16,224,256)
        assert next(enc.model.parameters()).dtype==torch.float32
        print('fp32',name,torch.cuda.memory_allocated()/1e9)
        return enc
    from run_new_fm_v4_linear_20261016 import MODELS
    if name in MODELS:
        from unified_paper_encoders import NewFormalGlobalEncoder
        enc=NewFormalGlobalEncoder(name,'cuda:0',16)
        enc.set_dataset('chammi-hpa-task1')
        return enc
    from run_fm_rules import StandardExternalEncoder
    return StandardExternalEncoder(name,224,256)
torch.set_num_threads(2)
torch.manual_seed(0)
np.random.seed(0)
enc=make_encoder(model)
for task in sys.argv[2:]:
    if (work/'STOP').exists():break
    out=work/'results'/model/task
    if (out/'scores.json').exists():continue
    rows=list(csv.DictReader((work/'data'/f'{task}.csv').open()))
    if task=='hpa_gene':ds=Gene()
    else:
        ds=CHAMMIClassificationDataset(root/'Classification/CHAMMI','HPA','Task_one' if task=='chammi' else 'Task_three')
        wanted={r['filename']:int(r['code']) for r in rows}
        ds.samples=[s for s in ds.samples if s[0].name in wanted]
        assert len(ds.samples)==len(rows) and {p.name:y for p,y,w in ds.samples}==wanted
    print('extract',model,task,len(ds))
    fp=out/'features.npz'
    x,y=extract_features(ds,enc,fp,8,2,False,model,save_paths=True)
    assert np.isfinite(x).all() and len(x)==len(rows)
    score(rows,[(model,fp)],out)
