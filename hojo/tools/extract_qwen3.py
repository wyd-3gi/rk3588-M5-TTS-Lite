#!/usr/bin/env python3
"""Recover Qwen3 parameters by projection topology, including shared norm aliases."""
import argparse
from hojo_common import tensor_float32
import json
from pathlib import Path
import re
import onnx
from onnx import numpy_helper
import numpy as np
from safetensors.numpy import save_file

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('models',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    model=onnx.load(args.models/'Hojo-TTS-Light-llm.onnx')
    initializers={w.name:tensor_float32(w) for w in model.graph.initializer}
    aliases={n.output[0]:n.input[0] for n in model.graph.node if n.op_type=='Identity'}
    def array(name):
        seen=set()
        while name in aliases:
            if name in seen: raise ValueError('Cyclic initializer aliases')
            seen.add(name)
            name=aliases[name]
        return initializers[name]
    params={}
    mapping={}
    for n in model.graph.node:
        if n.op_type!='MatMul' or not re.fullmatch(r'/lm/(model/layers\.\d+/(self_attn/[qkvo]_proj|mlp/(gate|up|down)_proj)|lm_head)/MatMul',n.name):
            continue
        key=n.name.removeprefix('/lm/').removesuffix('/MatMul').replace('/','.')+'.weight'
        params[key]=np.ascontiguousarray(array(n.input[1]).T)
        mapping[key]={'initializer':n.input[1],'transpose':True}
    for name in initializers.keys() | aliases.keys():
        if name.startswith('lm.model.') and name.endswith('.weight') and ('layernorm' in name or '_norm.' in name or name=='lm.model.norm.weight'):
            key=name.removeprefix('lm.')
            params[key]=np.ascontiguousarray(array(name))
            mapping[key]={'initializer':name,'transpose':False}
    with np.load(args.models/'Hojo-TTS-Light-voice.npz',allow_pickle=False) as voice:
        params['model.embed_tokens.weight']=voice['token_embedding'].astype(np.float32)
    config=json.loads((args.models/'config.json').read_text())
    h,inter=config['hidden_size'],config['intermediate_size']
    expected={'model.norm.weight':(h,), 'model.embed_tokens.weight':(config['vocab_size'],h),
              'lm_head.weight':(config['vocab_size'],h)}
    for i in range(config['num_hidden_layers']):
        prefix=f'model.layers.{i}.'
        for name,shape in {'input_layernorm.weight':(h,), 'post_attention_layernorm.weight':(h,),
                           'self_attn.q_norm.weight':(128,), 'self_attn.k_norm.weight':(128,),
                           'self_attn.q_proj.weight':(h,h),'self_attn.k_proj.weight':(128,h),
                           'self_attn.v_proj.weight':(128,h),'self_attn.o_proj.weight':(h,h),
                           'mlp.gate_proj.weight':(inter,h),'mlp.up_proj.weight':(inter,h),
                           'mlp.down_proj.weight':(h,inter)}.items(): expected[prefix+name]=shape
    assert set(params)==set(expected),(set(expected)-set(params),set(params)-set(expected))
    for name,shape in expected.items():
        assert params[name].shape==shape,(name,params[name].shape,shape)
    args.output.mkdir(parents=True,exist_ok=True)
    save_file(params,args.output/'model.safetensors',metadata={'source':'Hojo ONNX BF16 promoted exactly to FP32'})
    (args.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    (args.output/'weight-map.json').write_text(json.dumps(mapping,indent=2)+'\n')
    print('Recovered',len(params),'tensors,',sum(x.size for x in params.values()),'parameters')
if __name__=='__main__':
    main()
