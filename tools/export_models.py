#!/usr/bin/env python3
"""Export the distilled M5-TTS-Lite Depth ONNX and VoiceClone embedding tables."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
import torch


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("upstream", type=Path)
    cli.add_argument("checkpoint", type=Path, help="Official M5-TTS-50M-VoiceClone checkpoint directory")
    cli.add_argument("lite_weights", type=Path, help="M5-TTS-Lite student safetensors")
    cli.add_argument("output", type=Path)
    cli.add_argument("--full-depth", type=Path, help="Also export the original five-layer Depth ONNX")
    args = cli.parse_args()
    sys.path[:0] = [str((args.upstream / "onnx").resolve()), str(args.upstream.resolve())]
    from checkpoint import load_checkpoint
    from graphs import DepthFrame, export_graph
    from m5.model.flavors import TransformerDecoder

    torch.set_num_threads(4)
    model, tokenizer = load_checkpoint(args.checkpoint)
    config = model.decoder.config
    if len(model.decoder.layers) != 5 or config.hidden_size != 512:
        raise ValueError("Expected the official 5-layer M5-TTS-50M-VoiceClone checkpoint")
    example = (torch.zeros(1, 512), torch.ones(16, 1, 2051), torch.tensor([False]))
    if args.full_depth:
        args.full_depth.parent.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            export_graph(DepthFrame(model.float().eval()).eval(), example, args.full_depth,
                         ["hidden", "noise", "allow_eos"], ["codes", "next_hidden"], {})
    model.decoder = TransformerDecoder(
        num_layers=3, num_heads=config.num_attention_heads,
        num_kv_heads=config.num_key_value_heads, embed_dim=config.hidden_size,
        max_seq_len=config.max_position_embeddings, intermediate_dim=1024,
        attn_dropout=config.attention_dropout, norm_eps=config.rms_norm_eps,
        rope_base=500_000, scale_factor=32.0, attention_type=model.args.attention_type,
    )
    with safe_open(args.lite_weights, framework="pt", device="cpu") as weights:
        decoder = {key.removeprefix("decoder."): weights.get_tensor(key)
                   for key in weights.keys() if key.startswith("decoder.")}
        model.decoder.load_state_dict(decoder, strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        export_graph(DepthFrame(model.eval()).eval(), example, args.output / "depth_lite.onnx",
                     ["hidden", "noise", "allow_eos"], ["codes", "next_hidden"], {})
        np.save(args.output / "text_embeddings.npy", model.text_embeddings.weight.detach().numpy())
        np.save(args.output / "audio_embeddings.npy", model.audio_embeddings.weight.detach().numpy())
    tokenizer.backend_tokenizer.save(str(args.output / "tokenizer.json"))
    manifest = dict(hidden_size=512, codebooks=16, audio_vocab=2051, min_frames=6, max_sequence=2048)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
