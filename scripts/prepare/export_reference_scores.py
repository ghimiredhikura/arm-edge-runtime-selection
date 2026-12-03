"""Generate unoptimized ONNX Runtime reference scores for native accelerator qualification."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from benchmark import digest, ort_session, output_vector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph_dir", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with np.load(args.inputs, allow_pickle=False) as source:
        inputs = source["tensors"]
    results = {}
    for name in args.models:
        graph = args.graph_dir / (name + ".onnx")
        session, predict = ort_session(graph, 1, optimized=False)
        scores = np.stack([output_vector(predict(tensor[None])) for tensor in inputs])
        target = args.output / (name + ".npy")
        np.save(target, scores)
        results[name] = {"model_sha256": digest(graph), "scores_sha256": digest(target)}
        del session, predict
        print(name, scores.shape, flush=True)
    (args.output / "manifest.json").write_text(
        json.dumps({"inputs_sha256": digest(args.inputs), "models": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
