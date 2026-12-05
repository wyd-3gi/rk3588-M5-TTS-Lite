#!/usr/bin/env python3
"""Pack calibrated Hojo G0/G512 W4A8 weights using the FP16 teacher activations."""
import argparse
from pathlib import Path
import struct

import numpy as np
from scipy import linalg


PROJECTIONS = ((512, 768), (512, 512), (512, 4608), (2304, 512))


def quantize(weight, inputs, group_size):
    k, n = weight.shape
    step = group_size or k
    groups = (k + step - 1) // step
    hessian = inputs.T @ inputs / len(inputs)
    weight = weight.copy()
    inactive = np.diag(hessian) < 1e-12
    hessian[inactive, inactive] = 1
    weight[inactive] = 0
    energy = np.diag(hessian).copy()
    scales = np.zeros((groups, n), np.float32)
    for group in range(groups):
        start, stop = group * step, min(k, (group + 1) * step)
        part = weight[start:stop]
        maximum = np.maximum(np.maximum(part.max(axis=0) / 7, -part.min(axis=0) / 8), 1e-12)
        best = np.full(n, np.inf)
        for ratio in np.linspace(1, 0.5, 26):
            scale = maximum * ratio
            error = part - np.clip(np.rint(part / scale), -8, 7) * scale
            loss = np.einsum("kn,k,kn->n", error, energy[start:stop], error, optimize=True)
            better = loss < best
            scales[group, better] = scale[better]
            best[better] = loss[better]

    order = np.argsort(-energy)
    matrix = weight[order].copy()
    hessian = hessian[np.ix_(order, order)]
    hessian.flat[::k + 1] += 0.05 * np.diag(hessian).mean()
    factor = linalg.cho_factor(hessian, lower=True, check_finite=False)
    inverse = linalg.cho_solve(factor, np.eye(k, dtype=np.float32), check_finite=False)
    upper = linalg.cholesky(inverse, lower=False, check_finite=False)
    codes = np.zeros((k, n), np.int8)
    for start in range(0, k, 128):
        stop = min(k, start + 128)
        block = matrix[start:stop].copy()
        errors = np.zeros_like(block)
        for offset in range(stop - start):
            index = start + offset
            original = order[index]
            scale = scales[original // step]
            code = np.clip(np.rint(block[offset] / scale), -8, 7).astype(np.int8)
            codes[original] = code
            feedback = (block[offset] - code * scale) / upper[index, index]
            errors[offset] = feedback
            block[offset:] -= upper[index, index:stop, None] * feedback[None, :]
        if stop < k:
            matrix[stop:] -= upper[start:stop, stop:].T @ errors
    return scales, codes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.weights.open("rb") as file:
        header = struct.unpack("<8s7I2f", file.read(44))
        if header[:8] != (b"HOJOFP16", 512, 2304, 4, 1, 128, 17, 17667):
            parser.error("expected the Hojo 80M FP16 weight format")
        file.seek(17667 * 512 * 4, 1)
        for layer in range(17):
            file.seek((512 + 512 + 128 + 128) * 4, 1)
            for role, (k, n) in enumerate(PROJECTIONS):
                index = 4 * layer + role
                weight = np.fromfile(file, "<f2", k * n).reshape(k, n).astype(np.float32)
                with (args.capture / f"{index}.bin").open("rb") as capture:
                    width, rows = struct.unpack("<2I", capture.read(8))
                    if width != k or not 1 <= rows <= 256:
                        raise ValueError(f"Unexpected calibration tensor {index}")
                    inputs = np.fromfile(capture, "<f4").reshape(rows, k)
                for group in ((0, 512) if k > 512 else (0,)):
                    scales, codes = quantize(weight, inputs, group)
                    output = args.output / f"g{group}" / f"{index}.bin"
                    output.parent.mkdir(parents=True, exist_ok=True)
                    with output.open("wb") as stream:
                        stream.write(struct.pack("<4I", k, n, group, len(scales)))
                        scales.astype("<f4").tofile(stream)
                        codes.tofile(stream)
                    print(output, flush=True)


if __name__ == "__main__":
    main()
