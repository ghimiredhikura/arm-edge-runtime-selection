"""Compile a MobileNetV2 graph on-device and compare TVM pipelines at fixed affinity."""

import argparse
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns

import numpy as np


def vm_predict(library):
    import tvm
    from tvm import relax

    model = tvm.runtime.load_module(str(library))
    device = tvm.cpu()
    vm = relax.VirtualMachine(model, device)
    return lambda x: vm["main"](tvm.runtime.tensor(x, device)).numpy()


def child():
    job = json.load(sys.stdin)
    data = np.load(job["file"], allow_pickle=False, mmap_mode="r")
    run = vm_predict(job["library"])
    if job["validate"]:
        logits = np.concatenate([run(data[i : i + 1]) for i in range(len(data))])
        np.save(job["validate"], logits)
        return
    for i in range(6):
        run(data[i : i + 1])
    times = []
    for i in range(12):
        batch = data[i : i + 1]
        start = perf_counter_ns()
        run(batch)
        times.append(perf_counter_ns() - start)
    print(json.dumps({"times": times}))


def timed(job, cores):
    prefix = ["taskset", "-c", ",".join(str(c) for c in cores)]
    env = dict(os.environ, TVM_NUM_THREADS=str(len(cores)), OMP_NUM_THREADS=str(len(cores)))
    result = subprocess.run([*prefix, sys.executable, "-B", __file__, "_worker"], input=json.dumps(job),
                            capture_output=True, text=True, env=env, timeout=1800)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    if job["validate"]:
        return {}
    return json.loads(next(x for x in result.stdout.splitlines() if x.startswith("{")))


def compile_model(graph, pipeline):
    import onnx
    import tvm
    from tvm import relax
    from tvm.relax.frontend.onnx import from_onnx

    module = from_onnx(onnx.load(str(graph)))
    target = tvm.target.Target("llvm")
    if pipeline == "fused":
        with target:
            module = relax.get_pipeline("zero")(module)
    return tvm.compile(module, target=target, relax_pipeline="default")


def main():
    import tvm
    from importlib import import_module
    from benchmark import digest

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", choices=("pi3", "pi4", "nano", "orin"))
    p.add_argument("assets", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True)
    graph = a.assets / "models/mobilenet_v2.onnx"
    inputs = a.assets / "inputs.npz"
    tensors = a.out / "tensors.npy"
    with np.load(inputs, allow_pickle=False) as pack:
        np.save(tensors, pack["tensors"])
        labels = pack["labels"]
    refs = np.load(a.assets / "native-reference/mobilenet_v2.npy", allow_pickle=False)
    libraries, qualification = {}, []
    for name in ("default", "fused"):
        start = perf_counter_ns()
        executor = compile_model(graph, name)
        library = a.out / f"{name}.so"
        executor.export_library(str(library))
        build_ns = perf_counter_ns() - start
        for threads in (1, 4):
            outputs = a.out / f"{name}-{threads}.npy"
            timed(dict(file=str(tensors), library=str(library), validate=str(outputs)), list(range(threads)))
            measured = np.load(outputs, allow_pickle=False)
            if measured.shape != refs.shape or measured.dtype != np.float32 or not np.isfinite(measured).all():
                raise ValueError(f"TVM output contract failed for {name} at {threads} threads")
            maximum = np.abs(measured - refs).max(axis=1)
            agreement = float(np.mean(measured.argmax(1) == refs.argmax(1)))
            drop = 100 * float(np.mean(refs.argmax(1) == labels) - np.mean(measured.argmax(1) == labels))
            if not np.all(maximum <= .002 + .001*np.abs(refs).max(axis=1)) or agreement < .99 or drop > 1:
                raise ValueError(f"TVM numerical gate failed for {name} at {threads} threads")
            qualification.append({"pipeline": name, "threads": threads, "build_ns": build_ns,
                                  "library_sha256": digest(library), "max_deviation": float(maximum.max()),
                                  "top1_agreement": agreement, "accuracy_drop_pp": drop})
        libraries[name] = library
    (a.out / "qualification.json").write_text(json.dumps(qualification, indent=2), encoding="utf-8")
    guard = import_module(dict(pi3="rpi_timing_health", pi4="rpi_timing_health", nano="jetson_timing_health",
                               orin="orin_timing_health")[a.board])
    cases = [(name, threads) for name in libraries for threads in (1, 4)]
    rng = random.Random(a.seed)
    guard.settle()
    with (a.out / "timings.csv").open("w", encoding="utf-8", newline="") as stream, \
            (a.out / "attempts.jsonl").open("w", encoding="utf-8") as log:
        writer = csv.writer(stream)
        writer.writerow(("block", "pipeline", "threads", "iteration", "latency_ns"))
        for block in range(1, 5):
            order = cases.copy()
            rng.shuffle(order)
            for name, threads in order:
                job = dict(file=str(tensors), library=str(libraries[name]), validate=None)
                identity = dict(model="mobilenet_v2", engine="tvm", threads=threads, block=block, pipeline=name)
                accepted, _ = guard.guarded_call(timed, job, list(range(threads)), log, identity)
                writer.writerows((block, name, threads, i, ns) for i, ns in enumerate(accepted["times"], 1))
    (a.out / "complete.json").write_text(json.dumps(dict(tvm=tvm.__version__, graph=digest(graph),
                                                        inputs=digest(inputs))), encoding="utf-8")


if __name__ == "__main__":
    child() if sys.argv[1:] == ["_worker"] else main()
