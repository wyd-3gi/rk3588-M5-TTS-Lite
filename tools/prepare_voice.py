#!/usr/bin/env python3
"""Encode a reference once and save the portable voice prompt."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("transcript")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream))
    from infer_onnx import read_reference

    audio = read_reference(args.reference, 24000)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    encoder = ort.InferenceSession(str(args.encoder), options, providers=["CPUExecutionProvider"])
    codes = encoder.run(None, {"audio": audio[None]})[0]
    frames = (len(audio) + 1919) // 1920
    codes = codes[0, :, :frames].T.copy()
    if codes.shape != (frames, 16) or not np.all((codes >= 0) & (codes < 2048)):
        raise ValueError("Invalid reference codes")
    np.savez(args.output, codes=codes.astype(np.int64), transcript=args.transcript.strip(),
             sample_rate=24000, reference_sha256=sha256(args.reference.read_bytes()).hexdigest())
    print(f"Saved {len(codes)} frames to {args.output}")


if __name__ == "__main__":
    main()
