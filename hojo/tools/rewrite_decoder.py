#!/usr/bin/env python3
"""Compose the FP16-friendly gate and exponential into static Hojo decoders."""
import argparse
import copy
import io
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
import torch

BUCKETS = (20, 44, 68, 92, 116, 254)


class BinaryGate(torch.nn.Module):
    def forward(self, x):
        # Both amplifications are needed for the smallest positive FP16 value.
        clipped = torch.clamp(x.to(torch.float16), -1.0, 1.0)
        scaled = torch.clamp(clipped * 65504.0, 0.0, 1.0)
        scaled = torch.clamp(scaled * 65504.0, 0.0, 1.0)
        return torch.clamp(scaled.to(torch.float32) * 2.0 - 1.0, -1.0, 1.0)


class BoundedExp(torch.nn.Module):
    def forward(self, x):
        half = x / 2.0
        ratio = torch.sigmoid(half) / torch.sigmoid(-half)
        return torch.clamp(ratio * ratio, max=100.0)


def export_head(module, shape):
    stream = io.BytesIO()
    torch.onnx.export(module, torch.zeros(shape), stream, opset_version=17,
                      input_names=["x"], output_names=["y"], dynamo=False)
    model = onnx.load_model_from_string(stream.getvalue())
    onnx.checker.check_model(model)
    return model.graph


def inline(graph, name, source, destination):
    graph = copy.deepcopy(graph)
    prefix = f"npu_{name}/"
    mapping = {"": "", "x": source, "y": destination}

    def rename(value):
        return mapping.get(value, prefix + value)

    for node in graph.node:
        node.name = prefix + node.name
        node.input[:] = [rename(value) for value in node.input]
        node.output[:] = [rename(value) for value in node.output]
    for tensor in graph.initializer:
        tensor.name = rename(tensor.name)
    return list(graph.node), list(graph.initializer)


def rewrite(model, frames, heads):
    graph = model.graph
    where = next((node for node in graph.node if node.name == "/Where"), None)
    greater = next((node for node in graph.node if node.name == "/Greater"), None)
    source = "/fine_local/out_proj/Add_output_0"
    if (where is None or greater is None or greater.op_type != "Greater" or
            where.op_type != "Where" or greater.input[0] != source or
            greater.output[0] != where.input[0]):
        raise ValueError("Unexpected fine predictor gate in the Hojo decoder")

    nodes = []
    initializers = list(graph.initializer)
    spectra = {"mag", "phase"}

    for node in graph.node:
        if node.name == "/Greater":
            continue
        if node.name == "/Where":
            added, weights = inline(heads["binary"], "binary", source, node.output[0])
        elif node.op_type == "Exp":
            added, weights = inline(heads["exp"], "exp", node.input[0], node.output[0])
        elif node.op_type == "Squeeze" and spectra.intersection(node.output):
            name = node.output[0]
            axis = f"npu_output_axis_{name}"
            initializers.append(numpy_helper.from_array(np.array([2], np.int64), axis))
            nodes.append(helper.make_node("Unsqueeze", [node.input[0], axis], [name],
                                          name=f"npu_4d_{name}"))
            continue
        else:
            nodes.append(node)
            continue
        nodes.extend(added)
        initializers.extend(weights)

    used = {value for node in nodes for value in node.input}
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.initializer[:]
    graph.initializer.extend(tensor for tensor in initializers if tensor.name in used)
    del graph.value_info[:]
    for output in graph.output:
        shape = output.type.tensor_type.shape
        del shape.dim[:]
        for size in (1, 961, 1, frames):
            shape.dim.add().dim_value = size

    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Bucket tree with NUM/decoder.onnx")
    parser.add_argument("output", type=Path, help="Output bucket tree")
    parser.add_argument("--tokens", type=int, nargs="+", default=BUCKETS)
    args = parser.parse_args()
    if any(not 1 <= frames <= 1024 for frames in args.tokens):
        parser.error("each token bucket must be between 1 and 1024")

    heads = {
        "binary": export_head(BinaryGate(), (1, 1, 256, 256)),
        "exp": export_head(BoundedExp(), (1, 8, 1, 256)),
    }
    for frames in args.tokens:
        source = args.source / str(frames) / "decoder.onnx"
        output = args.output / str(frames) / "decoder.onnx"
        output.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(rewrite(onnx.load(source), frames, heads), output)
        print(output, flush=True)


if __name__ == "__main__":
    main()
