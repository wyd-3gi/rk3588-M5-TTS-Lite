#!/usr/bin/env python3
"""Make a four-frame Codec graph from the official stateful ONNX export."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxsim
from onnx import TensorProto, helper, numpy_helper

FRAMES = 4
HISTORY = 71


def specialize(source, output):
    model = onnx.load(source)
    graph = model.graph
    nodes = {n.name: n for n in graph.node}
    inputs = {
        nodes["/Unsqueeze_21"].output[0]: ("rope_cos", [1, 1, FRAMES, 64]),
        nodes["/Unsqueeze_22"].output[0]: ("rope_sin", [1, 1, FRAMES, 64]),
        nodes["/Unsqueeze_19"].output[0]: ("attention_mask", [1, 1, FRAMES, HISTORY + FRAMES]),
    }
    constants = {n.output[0]: numpy_helper.to_array(n.attribute[0].t)
                 for n in graph.node if n.op_type == "Constant" and len(n.attribute) == 1
                 and n.attribute[0].name == "value"}
    np.savez(output / "rope.npz", inv_freq=constants["onnx::Expand_590"].reshape(-1),
             scale=constants[nodes["/rotary_emb/Mul_1"].input[1]])
    names = {old: new for old, (new, _) in inputs.items()}
    for node in graph.node:
        node.input[:] = [names.get(n, n) for n in node.input]

    producer = {name: i for i, node in enumerate(graph.node) for name in node.output}
    required_nodes, required_values = set(), set()
    pending = [v.name for v in graph.output]
    while pending:
        name = pending.pop()
        if name in required_values:
            continue
        required_values.add(name)
        if name in producer and producer[name] not in required_nodes:
            index = producer[name]
            required_nodes.add(index)
            pending.extend(graph.node[index].input)
    kept = [node for i, node in enumerate(graph.node) if i in required_nodes]
    graph.ClearField("node")
    graph.node.extend(kept)
    kept = [value for value in graph.input if value.name in required_values]
    graph.ClearField("input")
    graph.input.extend(kept)
    graph.input.extend(helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)
                       for name, dims in inputs.values())
    for attr in graph.input:
        dims = attr.type.tensor_type.shape.dim
        if attr.name == "codes":
            dims[2].dim_value = FRAMES
        if attr.name == "past":
            dims[4].dim_value = HISTORY
    for attr in graph.output:
        dims = attr.type.tensor_type.shape.dim
        if attr.name == "audio":
            dims[2].dim_value = FRAMES * 1920
        if attr.name == "present":
            dims[4].dim_value = HISTORY
    graph.ClearField("value_info")
    onnx.checker.check_model(model)
    model, ok = onnxsim.simplify(model, perform_optimization=True)
    if not ok:
        raise RuntimeError("Static codec simplification failed")
    return model


def lower_dilated_convolutions(model):
    graph = model.graph
    weights = {value.name: value for value in graph.initializer}
    shape = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in graph.value_info}
    nodes = []
    count = 0


    def const(name, values):
        graph.initializer.append(numpy_helper.from_array(np.asarray(values, dtype=np.int64), name))
        return name


    for node in graph.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        rates = attrs.get("dilations", [])
        if node.op_type != "Conv" or len(rates) != 1 or rates[0] == 1:
            nodes.append(node)
            continue
        d = rates[0]
        n, c, length = shape[node.input[0]]
        _, out_c, out_length = shape[node.output[0]]
        weight = numpy_helper.to_array(weights[node.input[1]])
        if not (n == 1 and length > 0 and out_length > 0 and attrs["strides"] == [1] and attrs["pads"] == [0, 0]):
            raise ValueError(node.name)
        count += 1
        prefix = f"phase{count}"
        pad = -length % d
        data = node.input[0]
        if pad:
            padded = f"{prefix}_padded"
            nodes.append(helper.make_node("Pad", [data, const(f"{prefix}_pads", [0, 0, 0, 0, 0, pad])],
                                          [padded], name=f"{prefix}_pad"))
            data = padded
        reshaped = f"{prefix}_input"
        packed = f"{prefix}_packed"
        output, = node.output
        nodes.append(helper.make_node("Reshape",
            [data, const(f"{prefix}_input_shape", [1, c, (length + pad) // d, d])],
            [reshaped], name=f"{prefix}_reshape_in"))
        weight_name = f"{prefix}_weight"
        graph.initializer.append(numpy_helper.from_array(weight[:, :, :, None], weight_name))
        nodes.append(helper.make_node("Conv", [reshaped, weight_name, *node.input[2:]], [packed],
            name=f"{prefix}_conv2d", group=attrs["group"], kernel_shape=[weight.shape[2], 1],
            pads=[0, 0, 0, 0], strides=[1, 1], dilations=[1, 1]))
        expanded = f"{prefix}_expanded" if pad else output
        nodes.append(helper.make_node("Reshape",
            [packed, const(f"{prefix}_output_shape", [1, out_c, out_length + pad])],
            [expanded], name=f"{prefix}_reshape_out"))
        if pad:
            nodes.append(helper.make_node("Slice", [expanded, const(f"{prefix}_start", [0]),
                const(f"{prefix}_end", [out_length]), const(f"{prefix}_axis", [2])],
                [output], name=f"{prefix}_crop"))
    if count != 8:
        raise ValueError(f"Expected 8 dilated convolutions, saw {count}")
    graph.ClearField("node")
    graph.node.extend(nodes)
    model, ok = onnxsim.simplify(model, perform_optimization=True)
    if not ok:
        raise ValueError("Codec ONNX simplify failed")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model = specialize(args.source, args.output)
    model = lower_dilated_convolutions(model)
    onnx.checker.check_model(model)
    onnx.save(model, args.output / "codec_phase.onnx")
    print(f"Exported {len(model.graph.node)} nodes to {args.output / 'codec_phase.onnx'}")


if __name__ == "__main__":
    main()
