# Runtime scheduling only. Do not change inputs, outputs or the model.
import onnxruntime as ort
orig_init=ort.InferenceSession.__init__
def bounded(self,path_or_bytes,sess_options=None,*args,**kwargs):
    if sess_options is None:
        sess_options=ort.SessionOptions()
        sess_options.intra_op_num_threads=1
        sess_options.inter_op_num_threads=1
    orig_init(self,path_or_bytes,sess_options,*args,**kwargs)
ort.InferenceSession.__init__=bounded
