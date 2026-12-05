#!/usr/bin/env python3
"""Generate Hojo cached voice conditioning and prompts from the reference WAV."""
import argparse
import json
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np

from hojo_common import load_official


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--texts", type=Path, default=Path("hojo/samples.json"))
    args = parser.parse_args()
    official = load_official(args.upstream)
    data = json.loads(args.texts.read_text(encoding="utf-8"))
    tokenizer = official._PromptTokenizer(str(args.models))
    encoder = official._build_ort_session(str(args.models / official.CODEC_ENCODER_NAME), "cpu", num_threads=4)
    speaker = official._build_ort_session(str(args.models / official.SPEAKER_ONNX_NAME), "cpu", num_threads=4)
    dtype = np.float16 if "float16" in encoder.get_inputs()[0].type else np.float32
    voice = SimpleNamespace(codec_encoder=encoder, speaker_encoder=speaker, enc_np_dtype=dtype,
                            enc_input_name=encoder.get_inputs()[0].name)
    codes = official.HojoTTSLightOnnx._encode_ref_codes(voice, str(args.reference))
    speaker = official.HojoTTSLightOnnx._encode_speaker(voice, str(args.reference)).astype("<f4")
    table = official._build_audio_token_id_to_code_table(tokenizer).astype("<i4")
    eos = tokenizer.convert_tokens_to_ids(official.TARGET_SPEECH_END_TOKEN)
    prompts = args.output / "prompts"
    prompts.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "voice-profile.npz", codes=codes, speaker=speaker)
    for sample, text in data["samples"].items():
        ids = official._build_ref_codec_prompt(tokenizer, data["reference_text"], text, codes)
        with (prompts / f"{sample}.bin").open("wb") as file:
            file.write(struct.pack("<8s4I", b"HOJOPROM", ids.size, 10, 768, eos))
            ids.astype("<u4").tofile(file)
            table.tofile(file)
            speaker.tofile(file)
    (args.output / "texts.json").write_text(json.dumps(data["samples"], ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
