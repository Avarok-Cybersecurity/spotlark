"""What an engine has to compute for a model: every operation, with the shapes it really gets.

Usage: operations.py MODEL.onnx OUT.md
Constants are folded first. Shapes come from one run, since inference from the file alone can leave gaps.
"""
import collections
import math
import os
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

model_path, out_path = sys.argv[1:]
CPU = ["CPUExecutionProvider"]


def folded(path):
    with tempfile.TemporaryDirectory() as tmp:
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = os.path.join(tmp, "folded.onnx")
        ort.InferenceSession(path, options, providers=CPU)
        return onnx.load(options.optimized_model_filepath)


def values_of_one_run(model):
    """Every tensor's value for a random picture, by name."""
    names = [name for node in model.graph.node for name in node.output if name]
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    del probe.graph.output[:]
    probe.graph.output.extend(onnx.helper.make_empty_tensor_value_info(name) for name in names)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(probe.SerializeToString(), options, providers=CPU)
    feeds = {
        "images": np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32),
        "orig_target_sizes": np.array([[640.0, 640.0]], dtype=np.float32),
    }
    return feeds | dict(zip(names, session.run(names, feeds)))


def shape(value):
    return "x".join(map(str, value.shape)) or "scalar"


def attributes(node):
    found = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    shown = {k: v.decode() if isinstance(v, bytes) else v for k, v in found.items() if not hasattr(v, "raw_data")}
    return " ".join(f"{k}={v}" for k, v in sorted(shown.items())).replace("|", "/")


def multiply_adds(node, inputs, output):
    if node.op_type == "Conv":
        return output.size * math.prod(inputs[1].shape[1:])
    if node.op_type == "MatMul":
        return output.size * inputs[0].shape[-1]
    if node.op_type == "Gemm":
        flipped = any(a.name == "transA" and a.i for a in node.attribute)
        return output.size * inputs[0].shape[0 if flipped else 1]
    return 0


def most_memory_at_once(nodes, values, kept):
    last = {name: i for i, node in enumerate(nodes) for name in node.input}
    live = most = 0
    for i, node in enumerate(nodes):
        live += sum(values[n].nbytes for n in node.output if n)
        most = max(most, live)
        gone = {n for n in [*node.input, *node.output] if n and n not in kept and last.get(n, i) == i}
        live -= sum(values[n].nbytes for n in gone)
    return most


model = folded(model_path)
nodes = list(model.graph.node)
weights = {w.name: onnx.numpy_helper.to_array(w) for w in model.graph.initializer}
computed = values_of_one_run(model)
values = weights | computed
kept = set(weights) | {o.name for o in model.graph.output} | {i.name for i in model.graph.input}

variants = collections.Counter()
work = collections.Counter()
for node in nodes:
    inputs = [values[n] for n in node.input if n]
    outputs = [values[n] for n in node.output if n]
    given = ", ".join(f"{shape(values[n])}{' const' if n in weights else ''}" for n in node.input if n)
    row = (node.op_type, given, ", ".join(map(shape, outputs)), str(outputs[0].dtype), attributes(node))
    variants[row] += 1
    work[row] += multiply_adds(node, inputs, outputs[0])

counts, totals = collections.Counter(), collections.Counter()
for row, n in variants.items():
    counts[row[0]] += n
    totals[row[0]] += work[row]

lines = [
    f"# Operations of {os.path.basename(model_path)}", "",
    "Written by `bench/operations.py`; one picture of 640x640, constants folded, nothing fused.", "",
    f"- Operations: {len(nodes)}, of {len(counts)} kinds",
    f"- Weights and constants: {sum(w.nbytes for w in weights.values()) / 1e6:.1f} MB",
    f"- Multiply-adds in Conv, MatMul and Gemm: {sum(totals.values()) / 1e9:.2f} billion",
    f"- Intermediate values held at once, in file order: {most_memory_at_once(nodes, computed | weights, kept) / 1e6:.1f} MB",
    "", "| Kind | Count | Multiply-adds (million) |", "|---|---:|---:|",
    *(f"| {kind} | {n} | {totals[kind] / 1e6:.1f} |" for kind, n in counts.most_common()),
    "", "| Kind | Times | Inputs | Outputs | Type | Attributes |", "|---|---:|---|---|---|---|",
    *(f"| {k} | {n} | {i} | {o} | {t} | {a} |" for (k, i, o, t, a), n in sorted(variants.items())),
]
with open(out_path, "w", encoding="utf-8") as out:
    out.write("\n".join(lines) + "\n")
