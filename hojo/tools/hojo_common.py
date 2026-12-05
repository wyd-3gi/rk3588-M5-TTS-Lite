"""Exact BF16 promotion for ONNX versions exposing BF16 as uint16 storage."""
import importlib.util
import numpy as np
from onnx import TensorProto, numpy_helper

def tensor_float32(tensor):
    array=numpy_helper.to_array(tensor)
    if tensor.data_type==TensorProto.BFLOAT16 and array.dtype.kind=='u' and array.dtype.itemsize==2:
        return np.left_shift(array.astype(np.uint32), np.uint32(16)).reshape(-1).view(np.float32).reshape(array.shape)
    return np.asarray(array,dtype=np.float32)

def load_official(path):
    spec=importlib.util.spec_from_file_location('hojo_official',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def promote(tensor):
        if tensor.data_type==TensorProto.BFLOAT16:
            tensor.CopyFrom(numpy_helper.from_array(tensor_float32(tensor),name=tensor.name))
    module._tensor_proto_bf16_to_fp32=promote
    return module
