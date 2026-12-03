"""Fold the fixed YOLOX Focus stem into a convolution before FP32 PNNX export."""

import argparse
import hashlib
from pathlib import Path
import subprocess

import numpy as np
import onnx
from onnx import helper, numpy_helper


SOURCE = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"


def focus_to_convolution(source, target):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Focus rewrite is defined for this pinned YOLOX graph")
    model = onnx.load(source)
    graph = model.graph
    stem = list(graph.node[:10])
    if [n.op_type for n in stem] != ["Slice"] * 8 + ["Concat", "Conv"]:
        raise ValueError("Unexpected Focus stem")
    convolution = stem[-1]
    original = next(t for t in graph.initializer if t.name == convolution.input[1])
    weight = numpy_helper.to_array(original)

    # The Concat order for this graph is (even, even), (odd, even),
    # (even, odd), (odd, odd). Each group contains the three input channels.
    fused = np.empty((weight.shape[0], 3, 6, 6), dtype=weight.dtype)
    for index, (row, column) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        fused[:, :, row::2, column::2] = weight[:, index * 3:(index + 1) * 3]
    original.CopyFrom(numpy_helper.from_array(fused, original.name))
    convolution.input[0] = graph.input[0].name
    for attr in convolution.attribute:
        if attr.name in {"kernel_shape", "pads", "strides"}:
            values = {"kernel_shape": [6, 6], "pads": [2, 2, 2, 2], "strides": [2, 2]}[attr.name]
            attr.CopyFrom(helper.make_attribute(attr.name, values))
    del graph.node[:9]
    used = {name for node in graph.node for name in node.input}
    initializers = [initializer for initializer in graph.initializer if initializer.name in used]
    graph.ClearField("initializer")
    graph.initializer.extend(initializers)
    onnx.checker.check_model(model)
    onnx.save(model, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("pnnx", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rewritten = args.output / "yolox-focus-convolution.onnx"
    focus_to_convolution(args.graph, rewritten)
    with (args.output / "conversion.log").open("w", encoding="utf-8") as log:
        subprocess.run([str(args.pnnx.resolve()), rewritten.name, "inputshape=[1,3,640,640]", "fp16=0",
                        "ncnnparam=yolox.param", "ncnnbin=yolox.bin"],
                       cwd=args.output, check=True, stdout=log, stderr=subprocess.STDOUT)
    if "Tensor.slice" in (args.output / "yolox.param").read_text(encoding="utf-8"):
        raise ValueError("Unsupported Focus slicing remains in the NCNN graph")


if __name__ == "__main__":
    main()
