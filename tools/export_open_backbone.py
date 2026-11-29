#!/usr/bin/env python3
"""Export the M5 Llama backbone for open_rknpu2_lm_infer."""
import argparse
import json
from pathlib import Path
import sys

from safetensors import safe_open
from safetensors.torch import save_file
import torch


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("upstream", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    from m5.model.flavors import FLAVORS

    torch.set_num_threads(4)
    bundle = json.loads((args.checkpoint / "config.json").read_text())
    model = FLAVORS[bundle["backbone_flavor"]]("sdpa")
    cfg = model.config
    config = {
        "model_type": "llama",
        "hidden_act": cfg.hidden_act,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "num_hidden_layers": len(model.layers),
        "max_position_embeddings": cfg.max_position_embeddings,
        "rms_norm_eps": cfg.rms_norm_eps,
        "final_rms_norm_eps": model.norm.variance_epsilon,
        "rope_inv_freq": model.position_embedding.inv_freq.tolist(),
        "rope_attention_scale": float(model.position_embedding.attention_scaling),
    }
    state = {}
    with safe_open(args.checkpoint / "model.safetensors", framework="pt") as source:
        for key in source.keys():
            if not key.startswith("backbone."):
                continue
            name = "model." + key.removeprefix("backbone.")
            value = source.get_tensor(key)
            state[name] = value.to(torch.float16) if value.ndim == 2 else value
    if not state:
        raise ValueError("Checkpoint contains no backbone tensors")
    args.output.mkdir(parents=True, exist_ok=False)
    save_file(state, args.output / "model.safetensors")
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
