"""Run the same retrieval protocol with an audited first block. Optional FP32 forward only."""
from pathlib import Path
import runpy,sys,torch,inspect,textwrap,json
from dinov3.eval.bio_classification.common import LinearFeatureModel
from dinov3.eval.bio_frozen_eval.encoder import Dinov3CkptEncoder
strict='--no-amp' in sys.argv
if strict:
    sys.argv.remove('--no-amp')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    src=textwrap.dedent(inspect.getsource(LinearFeatureModel.forward))
    assert src.count('enabled=True')==1
    scope=dict(inspect.unwrap(LinearFeatureModel.forward).__globals__)
    exec(src.replace('enabled=True','enabled=False'),scope)
    LinearFeatureModel.forward=scope['forward']
old=Dinov3CkptEncoder.__init__
def checked(self,*args,**kwargs):
    old(self,*args,**kwargs)
    model=self.model.backbone
    types={str(p.dtype) for p in model.parameters() if p.is_floating_point()}
    print('PRECISION weights',types,'no_amp',strict,flush=True)
    assert types=={'torch.float32'},types
    def hook(mod,inputs,out):
        print('PRECISION first linear',type(mod).__name__,'activation',inputs[0].dtype,'weight',mod.weight.dtype,'output',out.dtype,'AMP',torch.is_autocast_enabled('cuda'),'TF32',torch.backends.cuda.matmul.allow_tf32,flush=True)
        assert out.dtype==(torch.float32 if strict else torch.bfloat16)
        handle.remove()
    handle=next(m for m in model.blocks[0].modules() if isinstance(m,torch.nn.Linear)).register_forward_hook(hook)
Dinov3CkptEncoder.__init__=checked
runpy.run_path('/mnt/huawei_deepcad/dinov3/scripts/run_unified_paper_retrieval.py',run_name='__main__')
