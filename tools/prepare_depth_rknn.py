#!/usr/bin/env python3
"""Adapt the Lite Depth frame graph to static RKNN with log-space sampling."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxsim
from onnx import TensorProto, helper, numpy_helper


def adapt(model):
    graph = model.graph
    producers = {out: node for node in graph.node for out in node.output}
    selectors = [node for node in graph.node if node.op_type == "ArgMax"]
    if len(selectors) != 16:
        raise ValueError("Expected 16 codebook selectors")
    for selector in selectors:
        quotient = producers[selector.input[0]]
        softmax = producers[quotient.input[0]]
        if quotient.op_type != "Div" or softmax.op_type != "Softmax":
            raise ValueError(f"Unexpected sampling graph at {selector.name}")
        # The normalization factor cancels in argmax. The host supplies log(noise).
        quotient.op_type = "Sub"
        quotient.input[0] = softmax.input[0]

    eos_where = next(node for node in graph.node if node.name == "/Where")
    if eos_where.input[2] != "/head0/MatMul_output_0":
        raise ValueError("Unexpected EOS masking graph")
    table = np.zeros((1, 2051), np.float32)
    table[0, 0] = -10000
    graph.initializer.append(numpy_helper.from_array(table, "eos_penalty"))
    index = list(graph.node).index(eos_where)
    graph.node.insert(index, helper.make_node("Mul", ["block_eos", "eos_penalty"], ["eos_addend"], name="eos_scale"))
    eos_where.op_type = "Add"
    eos_where.input[:] = ["/head0/MatMul_output_0", "eos_addend"]
    inputs = {value.name: value for value in graph.input}
    eos = inputs["allow_eos"]
    eos.name = "block_eos"
    eos.type.tensor_type.elem_type = TensorProto.FLOAT
    inputs["noise"].name = "log_noise"
    for node in graph.node:
        if "noise" in node.input:
            node.input[:] = ["log_noise" if name == "noise" else name for name in node.input]
    codes = next(value for value in graph.output if value.name == "codes")
    codes.name = "codes_float"
    codes.type.tensor_type.elem_type = TensorProto.FLOAT
    graph.node.append(helper.make_node("Cast", ["codes"], [codes.name], to=TensorProto.FLOAT, name="float_codes"))

    needed = {value.name for value in graph.output}
    nodes = []
    for node in reversed(graph.node):
        if needed.intersection(node.output):
            nodes.append(node)
            needed.update(node.input)
    weights = [value for value in graph.initializer if value.name in needed]
    graph.ClearField("node")
    graph.node.extend(reversed(nodes))
    graph.ClearField("initializer")
    graph.initializer.extend(weights)
    graph.ClearField("value_info")
    onnx.checker.check_model(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model, valid = onnxsim.simplify(str(args.source))
    if not valid:
        raise ValueError("Depth simplification failed")
    adapt(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)


if __name__ == "__main__":
    main()
