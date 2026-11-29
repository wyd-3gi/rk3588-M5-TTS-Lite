#!/usr/bin/env python3
"""Prepare little-endian runtime tensors for the Linux C demo."""
import argparse
import json
from pathlib import Path
import shutil
import struct

import numpy as np

WIDTH, BOOKS, VOCAB = 512, 16, 2051
MAX_FRAMES, ROPE_POSITIONS = 250, 266


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tables", type=Path, help="Folder made by export_models.py")
    cli.add_argument("rope", type=Path, help="rope.npz made by export_static_codec.py")
    cli.add_argument("voice", type=Path, help="Voice NPZ made by prepare_voice.py")
    cli.add_argument("assets", type=Path, help="Directory for runtime assets")
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    manifest = json.loads((args.tables / "manifest.json").read_text())
    if (manifest["hidden_size"], manifest["codebooks"], manifest["audio_vocab"]) != (WIDTH, BOOKS, VOCAB):
        raise ValueError("Unsupported model geometry")
    min_frames = int(manifest["min_frames"])
    if not 0 <= min_frames < MAX_FRAMES:
        raise ValueError("Invalid minimum frame count")

    text = np.load(args.tables / "text_embeddings.npy", mmap_mode="r", allow_pickle=False)
    audio = np.load(args.tables / "audio_embeddings.npy", mmap_mode="r", allow_pickle=False)
    if text.ndim != 2 or text.shape[1] != WIDTH or audio.shape != (BOOKS * VOCAB, WIDTH):
        raise ValueError("Unexpected embedding-table shape")
    with np.load(args.voice, allow_pickle=False) as voice:
        codes = voice["codes"]
        transcript = voice["transcript"].item()
        if (codes.dtype.kind not in "iu" or codes.ndim != 2 or codes.shape[1] != BOOKS
                or not 8 <= len(codes) <= manifest["max_sequence"] or np.any((codes < 0) | (codes > 2047))
                or voice["sample_rate"].item() != 24000 or not transcript.strip()
                or "\0" in transcript or "<|" in transcript):
            raise ValueError("Invalid voice pack")
    reference = transcript.encode("utf-8") + b"\0"
    if len(reference) > 65536:
        raise ValueError("Voice transcript is too long")
    prefix = audio[codes.astype(np.int64) + 1 + np.arange(BOOKS) * VOCAB].sum(axis=1)

    args.assets.mkdir(parents=True, exist_ok=True)
    np.asarray(text, dtype="<f4").tofile(args.assets / "text_embeddings.f32")
    shutil.copyfile(args.tables / "tokenizer.json", args.assets / "tokenizer.json")
    with (args.assets / "voice.bin").open("wb") as out:
        out.write(struct.pack("<4sIII", b"M5V1", len(codes), len(reference), min_frames))
        codes.astype("<i4").tofile(out)
        prefix.astype("<f4").tofile(out)
        out.write(reference)

    with np.load(args.rope, allow_pickle=False) as rope:
        phase = np.arange(ROPE_POSITIONS, dtype=np.float32)[:, None] * rope["inv_freq"]
        phase = np.concatenate((phase, phase), axis=-1)
        scale = rope["scale"]
        if phase.shape != (ROPE_POSITIONS, 64):
            raise ValueError("Invalid Codec RoPE metadata")
        with (args.assets / "codec_rope.f32").open("wb") as out:
            np.asarray(np.cos(phase) * scale, dtype="<f4").tofile(out)
            np.asarray(np.sin(phase) * scale, dtype="<f4").tofile(out)

    rng = np.random.default_rng(args.seed)
    with (args.assets / "log_noise.f32").open("wb") as out:
        for _ in range(MAX_FRAMES):
            noise = rng.exponential(size=(BOOKS, 1, VOCAB)).astype(np.float32)
            np.maximum(noise, np.finfo(np.float32).tiny, out=noise)
            np.asarray(np.log(noise), dtype="<f4").tofile(out)


if __name__ == "__main__":
    main()
