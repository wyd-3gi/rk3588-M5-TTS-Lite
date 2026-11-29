#!/usr/bin/env python3
"""Convert the release Depth or Codec ONNX with the supplied RK3588 Toolkit."""
import argparse
import os
from pathlib import Path
import mmap
import tempfile

COMMON = ("EXSWISH_FP16_CHANNEL_MC", "SDPA_HEAD_MC")
PROFILES = {
    "depth": ("BOUNDED_GATHER", "SDPA_SHORT_HEAD_MC", "SHORT_PROJECTION_MERGE",
              "SDPA_SHORT_GROUPED_KV", "TOPK_SAMPLE_FP16", "TOPK_SAMPLE_DIRECT_CHANNELS"),
    "codec": ("CODEC_FP16_SNAKE", "DECONV_CHANNEL_MC", "DECONV_SHORT_CHANNEL_MC",
              "SDPA_CACHE_HEAD_MC", "CONV_GELU_MC", "STATIC_SPLIT_VIEW"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or not source.is_file():
        parser.error("provide an existing ONNX and a separate output path")
    selected = set(COMMON + PROFILES[args.profile])
    for option in set(COMMON).union(*PROFILES.values()):
        os.environ["RKNN_V2_" + option] = "1" if option in selected else "0"

    from rknn.api import RKNN

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rknn-", dir=output.parent) as scratch:
        os.chdir(scratch)
        rknn = RKNN()
        try:
            for fn, kwargs in (
                (rknn.config, dict(target_platform="rk3588", optimization_level=3)),
                (rknn.load_onnx, dict(model=str(source))),
                (rknn.build, dict(do_quantization=False)),
                (rknn.export_rknn, dict(export_path=str(Path(scratch) / "model.rknn"))),
            ):
                rc = fn(**kwargs)
                if rc:
                    raise RuntimeError(f"{fn.__name__} returned {rc}")
            model_path = Path(scratch) / "model.rknn"
            marker = (b"rknn.internal.TopKSampleFp16.v1" if args.profile == "depth"
                      else b"rknn.internal.SnakeFp16.v1")
            with model_path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as model:
                if model.find(marker) < 0:
                    raise RuntimeError("Expected fused audio op is missing. Check the Toolkit version and ONNX profile.")
            model_path.replace(output)
        finally:
            rknn.release()
            os.chdir(output.parent)


if __name__ == "__main__":
    main()
