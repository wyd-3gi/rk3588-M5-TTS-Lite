#!/usr/bin/env python3
"""Promote official BF16 constants and fix a Hojo decoder token bucket."""
import argparse
import importlib.util
from pathlib import Path
import sys
import onnx
import numpy as np
from onnx import numpy_helper
from onnx import helper

from hojo_common import load_official

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--upstream',type=Path,required=True)
    parser.add_argument('--tokens',type=int,default=64)
    parser.add_argument('--simplify',action='store_true')
    parser.add_argument('--all-valid',action='store_true',help='specialize to a bucket with every frame valid')
    args=parser.parse_args()
    if args.tokens<=0: parser.error('--tokens must be positive')
    model=onnx.load(args.input)
    official=load_official(args.upstream)
    official._promote_bf16_onnx_to_fp32(model)
    expected={'hidden_states':[1,args.tokens,512],
              'coarse_embeddings':[1,args.tokens,512],
              'speaker_embedding':[1,2048],
              'valid_mask':[1,args.tokens]}
    if {x.name for x in model.graph.input}!=set(expected):
        raise ValueError('Decoder inputs differ from the V2 interface')
    for value in model.graph.input:
        dims=value.type.tensor_type.shape.dim
        if len(dims)!=len(expected[value.name]): raise ValueError(value.name)
        for dim,size in zip(dims,expected[value.name]):
            dim.ClearField('dim_param')
            dim.dim_value=size
    if args.all_valid:
        mask=next(value for value in model.graph.input if value.name=='valid_mask')
        model.graph.input.remove(mask)
        model.graph.initializer.append(numpy_helper.from_array(
            np.ones((1,args.tokens),dtype=bool),name='valid_mask'))
    # Infer all downstream metadata again from the fixed input dimensions.
    for output in model.graph.output:
        output.type.tensor_type.ClearField('shape')
    model=onnx.shape_inference.infer_shapes(model)
    if args.simplify:
        from onnxsim import simplify
        model,valid=simplify(model,check_n=1)
        if not valid: raise ValueError('ONNX simplification check failed')
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    onnx.save(model,args.output)
    print('Saved',args.output)
    for item in model.graph.input: print('input',item.name,helper.printable_type(item.type))
    for item in model.graph.output: print('output',item.name,helper.printable_type(item.type))
    print('nodes',len(model.graph.node))
if __name__=='__main__':
    main()
