"""Export identical public Float32 checkpoints and test graph fidelity."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from download_assets import CLASSIFIERS, checksum, load_classifier


def check_logits(reference, measured):
    if reference.shape != measured.shape or measured.dtype != np.float32 or not np.isfinite(measured).all():
        raise ValueError("Output contract failed")
    per_image = np.max(np.abs(measured - reference), axis=-1)
    bound = 0.002 + 0.001 * np.max(np.abs(reference), axis=-1)
    agree = float(np.mean(measured.argmax(axis=-1) == reference.argmax(axis=-1)))
    if np.any(per_image > bound) or agree < .99:
        raise ValueError(f"Output parity failed: {per_image.max():.6g}, Top-1 agreement {agree:.3f}")
    return {"samples": len(reference), "top1_agreement": agree, "max_abs_error": float(per_image.max())}


def to_executorch(model, x, output):
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import to_edge_transform_and_lower

    exported = torch.export.export(model, (x,))
    executable = to_edge_transform_and_lower(exported, partitioner=[XnnpackPartitioner()]).to_executorch()
    with output.open("wb") as stream:
        executable.write_to_file(stream)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--models", nargs="+", choices=CLASSIFIERS, default=CLASSIFIERS)
    p.add_argument("--exec", action="store_true")
    p.add_argument("--validation-limit", type=int, default=300)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    root = args.root.resolve()
    out = root / "assets/public-classification"
    for name in ("models", "converted/pytorch", "converted/executorch"):
        (out / name).mkdir(parents=True, exist_ok=True)
    with np.load(root / "assets/inputs.npz", allow_pickle=False) as archive:
        images = archive["tensors"][:args.validation_limit, None].copy()
    for model_id in args.models:
        model, origin, checkpoint_sha256 = load_classifier(model_id, root)
        inputs = torch.from_numpy(images[0])
        graph = out / "models" / (model_id + ".onnx")
        jit_file = out / "converted/pytorch" / (model_id + ".pt")
        with torch.no_grad():
            torch.jit.save(torch.jit.trace(model, inputs), str(jit_file))
            torch.onnx.export(model, inputs, str(graph), dynamo=True, opset_version=18,
                              external_data=False, input_names=["image"], output_names=["logits"])
            reference = np.concatenate([model(torch.from_numpy(x)).numpy() for x in images])
        onnx.checker.check_model(str(graph))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
        matched = np.concatenate([session.run(None, {"image": x})[0] for x in images])
        parity = check_logits(reference, matched)
        artifacts = [graph, jit_file]
        if args.exec:
            target = out / "converted/executorch" / (model_id + ".pte")
            to_executorch(model, inputs, target)
            artifacts.append(target)
        record = {"model": model_id, "origin": origin, "checkpoint_sha256": checkpoint_sha256,
                  "torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
                  "onnx_parity": parity,
                  "artifacts": {str(item.relative_to(out)): checksum(item) for item in artifacts}}
        (out / (model_id + ".json")).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
