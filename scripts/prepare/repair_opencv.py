"""Re-export the pinned TorchScript weights for OpenCV and verify the graph."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import onnx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from benchmark import digest, load, ort_session, output_vector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    root = args.study
    assets = root / "assets/public-classification"
    destination = root / "assets/compatibility/opencv"
    destination.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with np.load(root / "assets/inputs.npz", allow_pickle=False) as input_file:
        images = input_file["tensors"][:, None].copy()
    results = {}
    for jit in sorted((assets / "converted/pytorch").glob("*.pt")):
        model = torch.jit.load(str(jit), map_location="cpu").eval()
        original = assets / "models" / f"{jit.stem}.onnx"
        _, reference = ort_session(original, 1, optimized=False)
        scores = np.stack([output_vector(reference(x)) for x in images])
        rows = []
        for opset in (17, 13, 11):
            graph = destination / f"{jit.stem}-opset{opset}.onnx"
            record = {"opset": opset, "source_graph_sha256": digest(original), "source_torchscript_sha256": digest(jit)}
            rows.append(record)
            try:
                with torch.no_grad():
                    torch.onnx.export(model, torch.from_numpy(images[0]), str(graph), dynamo=False,
                                      opset_version=opset, input_names=["image"], output_names=["logits"])
                onnx.checker.check_model(str(graph))
                record["sha256"] = digest(graph)
                for engine in ("reference", "opencv"):
                    prediction = load(engine, graph, 1)
                    subset = images if engine == "reference" else images[:8]
                    got = np.stack([output_vector(prediction(x)).copy() for x in subset])
                    expected = scores[:len(got)]
                    error = np.abs(got - expected).max(axis=1)
                    passed = bool(np.all(error <= .002 + .001 * np.abs(expected).max(axis=1)) and
                                  np.mean(got.argmax(1) == expected.argmax(1)) >= .99)
                    record[engine] = dict(samples=len(got), max_abs=float(error.max()), passed=passed)
                    if not passed:
                        break
                if record.get("opencv", {}).get("passed"):
                    break
            except (RuntimeError, cv2.error, ValueError, onnx.checker.ValidationError) as error:
                record["error"] = str(error)[-1500:]
            print(jit.stem, record, flush=True)
        results[jit.stem] = rows
    (destination / "host-smoke.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
