"""Measure a fixed ONNX graph with and without ORT graph optimization."""

import argparse
import csv
from importlib import import_module
import json
from pathlib import Path
import random

import numpy as np

from benchmark import digest, isolated_call, ort_session, output_vector


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", choices=("pi3", "pi4", "nano", "orin"))
    p.add_argument("assets", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    graph = args.assets / "models/mobilenet_v2.onnx"
    cache = args.assets / "inputs.npz"
    with np.load(cache, allow_pickle=False) as bundle:
        images = bundle["tensors"][:12, None].copy()
    temp = args.out / "timing_tensors.npy"
    np.save(temp, images)
    guard = import_module(dict(pi3="rpi_timing_health", pi4="rpi_timing_health", nano="jetson_timing_health",
                               orin="orin_timing_health")[args.board])
    for threads in (1, 4):
        result = []
        for full in (False, True):
            session, run = ort_session(graph, threads, optimized=full)
            result.append(np.stack([output_vector(run(x)) for x in images]))
            del session, run
        if not (np.allclose(*result, atol=1e-3, rtol=1e-3) and
                np.array_equal(result[0].argmax(axis=1), result[1].argmax(axis=1))):
            raise RuntimeError(f"ORT control failed parity at {threads} threads")
    rng = random.Random(args.seed)
    jobs = [(threads, optimization) for threads in (1, 4) for optimization in (False, True)]
    guard.settle()
    with (args.out / "timings.csv").open("w", newline="", encoding="utf-8") as stream, \
            (args.out / "attempts.jsonl").open("w", encoding="utf-8") as log:
        writer = csv.writer(stream)
        writer.writerow(("block", "threads", "optimization", "iteration", "latency_ns"))
        for block in range(1, 5):
            order = jobs.copy()
            rng.shuffle(order)
            for threads, optimized in order:
                options = dict(engine="onnxruntime", optimized=optimized, model_path=str(graph), threads=threads,
                               input_file=str(temp), warmup=6, samples=12, cpus=list(range(threads)))
                identity = dict(model=graph.stem, engine="onnxruntime", threads=threads, block=block,
                                optimization="full" if optimized else "disabled")
                result, _ = guard.guarded_call(isolated_call, options, list(range(threads)), log, identity)
                writer.writerows((block, threads, identity["optimization"], i, value)
                                 for i, value in enumerate(result["times"], 1))
    (args.out / "complete.json").write_text(json.dumps({"model": digest(graph), "inputs": digest(cache),
                                                       "board": args.board, "seed": args.seed}), encoding="utf-8")


if __name__ == "__main__":
    main()
