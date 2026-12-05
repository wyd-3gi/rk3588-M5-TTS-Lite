#!/usr/bin/env python3
"""Convert the prepared Hojo decoder ONNX buckets with Toolkit2."""
import argparse
import os
from pathlib import Path

BUCKETS = (20, 44, 68, 92, 116, 254)
COMPILER_OPTIONS = (
    "FP16_SIGMOID_MC",
    "CONV_GELU_MC",
    "EXSWISH_FP16_CHANNEL_MC",
    "SDPA_CACHE_HEAD_MC",
    "STATIC_SPLIT_VIEW",
    "SDPA_HEAD_MC",
    "NORM_WIDTH_MC",
    "NORM_WIDTH_TAIL_MC",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Rewritten bucket tree with NUM/decoder.onnx")
    parser.add_argument("output", type=Path, help="Output directory for NUM.rknn")
    parser.add_argument("--tokens", type=int, nargs="+", default=BUCKETS)
    args = parser.parse_args()
    if any(not 1 <= frames <= 1024 for frames in args.tokens):
        parser.error("each token bucket must be between 1 and 1024")
    models = [(token, args.source / str(token) / "decoder.onnx") for token in args.tokens]
    for _, model in models:
        if not model.is_file():
            parser.error(f"missing input model: {model}")

    for option in COMPILER_OPTIONS:
        os.environ[f"RKNN_V2_{option}"] = "1"
    from rknn.api import RKNN

    args.output.mkdir(parents=True, exist_ok=True)
    for token, model in models:
        output = args.output / f"{token}.rknn"
        rknn = RKNN()
        try:
            for operation, options in (
                ("config", {"target_platform": "rk3588"}),
                ("load_onnx", {"model": str(model.resolve())}),
                ("build", {"do_quantization": False}),
                ("export_rknn", {"export_path": str(output.resolve())}),
            ):
                result = getattr(rknn, operation)(**options)
                if result != 0:
                    raise RuntimeError(f"{token} frames: {operation} returned {result}")
        finally:
            rknn.release()
        print(f"Exported {output}", flush=True)


if __name__ == "__main__":
    main()
