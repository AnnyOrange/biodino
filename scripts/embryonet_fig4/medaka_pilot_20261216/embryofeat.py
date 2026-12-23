import cv2, numpy as np, onnxruntime as ort
from pathlib import Path
try:
    from onnx import ModelProto
except ImportError:
    from onnx_ml_pb2 import ModelProto

def make(rows,W):
    cv2.setNumThreads(1)
    raw=next(Path('../Models/Medaka').glob('*GPU*.onnx')).read_bytes()
    m=ModelProto.FromString(raw)
    node=next(n for n in m.graph.node if n.op_type=='Concat' and 't_for_fc' in n.input)
    name=node.input[0]
    out=m.graph.output.add()
    out.name=name
    out.type.tensor_type.elem_type=1
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    opt.inter_op_num_threads=1
    def session(data):
        return ort.InferenceSession(data,opt,providers=['CPUExecutionProvider'])
    s=session(m.SerializeToString())
    def encode(i):
        paths=[r['crop_path'] for r in rows[i:i+8]]
        x=np.stack([cv2.resize(cv2.imread(p),(224,224)) for p in paths+[paths[-1]]*(8-len(paths))])
        # Midpoint of the validation-selected 0..0.05 scale, fixed for all frames.
        inputs=dict(data=x.transpose(0,3,1,2).astype('f'),t_for_fc=np.full((8,1),.025,'f'),
                    t_for_conv=np.full((8,1,224,224),.025,'f'))
        y,z=s.run(None,inputs)
        if i==0:
            np.testing.assert_allclose(y,session(raw).run(None,inputs)[0],atol=1e-5)
            print('verified original output, embedding',name,z.shape)
        return z[:len(paths)].reshape(len(paths),-1)
    return encode
