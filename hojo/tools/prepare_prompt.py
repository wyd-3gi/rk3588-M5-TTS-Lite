#!/usr/bin/env python3
"""Serialize a Hojo text prompt and cached reference-voice conditioning."""
import argparse
from pathlib import Path
import struct

import numpy as np

from hojo_common import load_official


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Official Hojo tokenizer directory")
    parser.add_argument("voice_profile", type=Path, help="NPZ with reference codes and speaker")
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream", required=True, type=Path, help="Official onnx_model.py")
    parser.add_argument("--text", required=True)
    parser.add_argument("--reference-text", default="")
    args = parser.parse_args()

    official = load_official(args.upstream)
    tokenizer = official._PromptTokenizer(str(args.model_dir))
    with np.load(args.voice_profile, allow_pickle=False) as profile:
        codes = np.asarray(profile["codes"], dtype=np.int64).reshape(-1)
        speaker = np.asarray(profile["speaker"], dtype="<f4").reshape(-1)
    if not codes.size or speaker.size != 2048 or not np.isfinite(speaker).all():
        parser.error("invalid voice profile")
    ids = official._build_ref_codec_prompt(tokenizer, args.reference_text, args.text, codes)
    ids = np.asarray(ids, dtype="<u4").reshape(-1)
    table = np.asarray(official._build_audio_token_id_to_code_table(tokenizer), dtype="<i4")
    eos = tokenizer.convert_tokens_to_ids(official.TARGET_SPEECH_END_TOKEN)
    if (not 1 <= ids.size <= 1024 or table.size != 17667 or
            np.any(ids >= table.size) or not 0 <= eos < table.size):
        parser.error("prompt or vocabulary differs from the Hojo V2 interface")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as file:
        file.write(struct.pack("<8s4I", b"HOJOPROM", ids.size, 10, 768, eos))
        file.write(ids.tobytes())
        file.write(table.tobytes())
        file.write(speaker.tobytes())
    print(args.output)


if __name__ == "__main__":
    main()
