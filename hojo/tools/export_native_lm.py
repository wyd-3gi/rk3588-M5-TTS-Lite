#!/usr/bin/env python3
"""Pack recovered Hojo weights for the M5-derived FP16 NPU runner."""
import argparse
from pathlib import Path
import json
import struct
import numpy as np
from safetensors.numpy import load_file

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    config=json.loads((args.source/'config.json').read_text())
    data=load_file(args.source/'model.safetensors')
    shapes=[config[n] for n in ('hidden_size','intermediate_size','num_attention_heads',
                                'num_key_value_heads','head_dim','num_hidden_layers','vocab_size')]
    with args.output.open('wb') as out:
        out.write(struct.pack('<8s7I2f',b'HOJOFP16',*shapes,config['rms_norm_eps'],config['rope_theta']))
        def write(array,dtype):
            array=np.asarray(array,dtype=dtype)
            if not np.isfinite(array).all(): raise ValueError('Non-finite packed weights')
            out.write(np.ascontiguousarray(array).tobytes())
        write(data['model.embed_tokens.weight'],'<f4')
        for index in range(config['num_hidden_layers']):
            prefix=f'model.layers.{index}.'
            for name in ('input_layernorm.weight','post_attention_layernorm.weight',
                         'self_attn.q_norm.weight','self_attn.k_norm.weight'):
                write(data[prefix+name],'<f4')
            write(np.concatenate([data[prefix+f'self_attn.{name}_proj.weight'] for name in ('q','k','v')],axis=0).T,'<f2')
            write(data[prefix+'self_attn.o_proj.weight'].T,'<f2')
            write(np.concatenate([data[prefix+f'mlp.{name}_proj.weight'] for name in ('gate','up')],axis=0).T,'<f2')
            write(data[prefix+'mlp.down_proj.weight'].T,'<f2')
        write(data['model.norm.weight'],'<f4')
        write(data['lm_head.weight'].T,'<f2')
    print('Saved',args.output,args.output.stat().st_size)
if __name__=='__main__':
    main()
