#!/usr/bin/env python3
"""Export Lite Depth ONNX and embedding tables for the customer demo."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("upstream", type=Path)
    cli.add_argument("teacher", type=Path, help="Original VoiceClone checkpoint directory used by Lite")
    cli.add_argument("student", type=Path, help="Lite safetensors file")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    sys.path[:0] = [str((args.upstream / "onnx").resolve()), str(args.upstream.resolve())]
    from checkpoint import load_checkpoint
    from graphs import DepthFrame, export_graph
    from m5.model.flavors import TransformerDecoder

    torch.set_num_threads(4)
    model, tokenizer = load_checkpoint(args.teacher)
    config = model.decoder.config
    if len(model.decoder.layers) != 5 or config.hidden_size != 512:
        raise ValueError("Expected the original 5-layer M5 VoiceClone teacher")
    model.decoder = TransformerDecoder(
        num_layers=3, num_heads=config.num_attention_heads,
        num_kv_heads=config.num_key_value_heads, embed_dim=config.hidden_size,
        max_seq_len=config.max_position_embeddings, intermediate_dim=1024,
        attn_dropout=config.attention_dropout, norm_eps=config.rms_norm_eps,
        rope_base=500_000, scale_factor=32.0, attention_type=model.args.attention_type,
    )
    weights = load_file(str(args.student))
    model.decoder.load_state_dict({k.removeprefix("decoder."): v for k, v in weights.items()
                                   if k.startswith("decoder.")}, strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        example = (torch.zeros(1, 512), torch.ones(16, 1, 2051), torch.tensor([False]))
        export_graph(DepthFrame(model.eval()).eval(), example, args.output / "depth_lite.onnx",
                     ["hidden", "noise", "allow_eos"], ["codes", "next_hidden"], {})
        np.save(args.output / "text_embeddings.npy", model.text_embeddings.weight.detach().numpy())
        np.save(args.output / "audio_embeddings.npy", model.audio_embeddings.weight.detach().numpy())
    tokenizer.backend_tokenizer.save(str(args.output / "tokenizer.json"))
    manifest = dict(hidden_size=512, codebooks=16, audio_vocab=2051, min_frames=6, max_sequence=2048)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
