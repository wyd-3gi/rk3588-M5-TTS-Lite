#!/usr/bin/env python3
"""Generate the M5 Lite G128 GPTQ projection weights from public model assets."""
import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np
from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch


PREFIX = ("<|caption_begin|><|caption_end|><|accent_begin|><|accent_end|>"
          "<|speaker_start|>None<|speaker_end|><|lang_begin|>Chinese<|lang_end|>")
GROUP = 128


def calibration_inputs(export, voice, samples):
    text = np.load(export / "text_embeddings.npy", mmap_mode="r")
    audio = np.load(export / "audio_embeddings.npy", mmap_mode="r")
    tokenizer = Tokenizer.from_file(str(export / "tokenizer.json"))
    with np.load(voice, allow_pickle=False) as pack:
        codes, transcript = pack["codes"].astype(np.int64), pack["transcript"].item()
    offsets = np.arange(16) * 2051
    reference = audio[codes + 1 + offsets].sum(axis=1)
    medium = json.loads(samples.read_text(encoding="utf-8"))["medium"]
    ids = tokenizer.encode(PREFIX + transcript + medium, add_special_tokens=True).ids
    prompt = np.concatenate((text[ids], reference, reference))
    rng = np.random.default_rng(42)
    codes = rng.integers(1, 2049, size=(96, 16)) + offsets
    synthetic = np.stack([sum(audio[index] for index in row) for row in codes])
    return torch.from_numpy(prompt).unsqueeze(0), torch.from_numpy(synthetic).unsqueeze(0)


def quantize(weight, inputs):
    remaining = weight.detach().clone()
    x = torch.cat(inputs).double()
    hessian = (x.T @ x) / x.shape[0]
    hessian.diagonal().add_(0.03 * hessian.diagonal().mean())
    inverse = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True).float()
    codes = torch.empty_like(remaining)
    scales = []
    for start in range(0, remaining.shape[1], GROUP):
        end = start + GROUP
        block = remaining[:, start:end].clone()
        scale = block.abs().amax(1).div(7)
        scale = torch.where(scale > 0, scale, 1.0)
        scales.append(scale)
        errors = torch.empty_like(block)
        for offset in range(GROUP):
            column = block[:, offset]
            code = (torch.sign(column) * (column.abs() / scale + 0.5).floor()).clamp(-7, 7)
            codes[:, start + offset] = code
            error = (column - code * scale) / inverse[start + offset, start + offset]
            errors[:, offset] = error
            block[:, offset:] -= error[:, None] * inverse[start + offset, start + offset:end]
        remaining[:, end:] -= errors @ inverse[start:end, end:]
    n, k = codes.shape
    serialized = codes.reshape(n, k // GROUP, GROUP).permute(1, 2, 0).contiguous()
    return serialized.numpy().astype(np.int8), torch.stack(scales).numpy().astype("<f4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("backbone", type=Path, help="Official exported Backbone safetensors")
    parser.add_argument("export", type=Path, help="Directory with embeddings and tokenizer")
    parser.add_argument("voice", type=Path, help="Reference conditioning NPZ")
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=Path, default=Path("samples.json"))
    args = parser.parse_args()
    sys.path[:0] = [str(args.upstream.resolve()), str((args.upstream / "onnx").resolve())]
    from graphs import LlamaCore
    from m5.model.flavors import FLAVORS

    torch.set_num_threads(4)
    weights = {key.removeprefix("backbone.").removeprefix("model."): (v.half().float() if v.ndim == 2 else v.float())
               for key, v in load_file(args.backbone).items()}
    decoder = FLAVORS["llama-30M"]("sdpa").eval()
    decoder.load_state_dict(weights, strict=True)
    core = LlamaCore(decoder, use_sdpa=True).eval()
    activations = [[] for _ in decoder.layers]
    hooks = []
    for index, layer in enumerate(decoder.layers):
        def capture(_, inputs, index=index):
            activations[index].append(inputs[0].flatten(0, 1))
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(capture))
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for sequence in calibration_inputs(args.export, args.voice, args.samples):
            core(sequence, torch.arange(sequence.shape[1])[None], core.empty_cache())
        for hook in hooks:
            hook.remove()
        for index, layer in enumerate(decoder.layers):
            codes, scales = quantize(layer.mlp.down_proj.weight, activations[index])
            groups, group, n = codes.shape
            output = args.output / f"model.layers.{index}.mlp.down_proj.w4"
            with output.open("wb") as file:
                file.write(struct.pack("<III", groups * group, n, group))
                codes.tofile(file)
                scales.tofile(file)
            print(output, flush=True)


if __name__ == "__main__":
    main()
