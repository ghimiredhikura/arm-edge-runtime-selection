"""Qualify and time static Float32 classifier engines on native Jetson TensorRT 8."""

import argparse
import ctypes as C
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import tensorrt as trt


LOGGER = trt.Logger(trt.Logger.WARNING)


def sha(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def check_cuda(code):
    if code != 0:
        raise RuntimeError("CUDA runtime status {}".format(code))


class DeviceMemory:
    def __init__(self):
        self.api = C.CDLL("/usr/local/cuda/lib64/libcudart.so")
        self.api.cudaMalloc.argtypes = (C.POINTER(C.c_void_p), C.c_size_t)
        self.api.cudaFree.argtypes = (C.c_void_p,)
        self.api.cudaMemcpy.argtypes = (C.c_void_p, C.c_void_p, C.c_size_t, C.c_int)
        self.buffers = []

    def allocate(self, n):
        ptr = C.c_void_p()
        check_cuda(self.api.cudaMalloc(C.byref(ptr), n))
        self.buffers.append(ptr)
        return ptr

    def upload(self, address, data):
        check_cuda(self.api.cudaMemcpy(address, data.ctypes.data, data.nbytes, 1))

    def download(self, data, address):
        check_cuda(self.api.cudaMemcpy(data.ctypes.data, address, data.nbytes, 2))

    def close(self):
        for ptr in self.buffers:
            check_cuda(self.api.cudaFree(ptr))


def make_engine(model, workspace_mb, input_shape=(1, 3, 224, 224)):
    with trt.Builder(LOGGER) as builder, builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)) as network, \
            trt.OnnxParser(network, LOGGER) as parser, builder.create_builder_config() as config:
        if not parser.parse(model.read_bytes()):
            raise ValueError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        if network.num_inputs != 1 or network.num_outputs != 1:
            raise ValueError("Expected one input and one output")
        input_tensor = network.get_input(0)
        if tuple(input_tensor.shape) != input_shape or input_tensor.dtype != trt.float32:
            raise ValueError("Expected static Float32 input {}".format(input_shape))
        if hasattr(config, "set_memory_pool_limit"):
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * 1024 ** 2)
        else:
            config.max_workspace_size = workspace_mb * 1024 ** 2
        if hasattr(trt.BuilderFlag, "TF32"):
            config.clear_flag(trt.BuilderFlag.TF32)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("TensorRT could not build the static engine")
        return bytes(plan)


def metadata(args):
    return {"source_model_sha256": sha(args.graph), "inputs_sha256": sha(args.inputs),
            "reference_sha256": sha(args.reference), "tensorrt": trt.__version__,
            "precision": "FP32 with TF32 disabled", "workspace_mib": args.workspace_mib}


def run_engine(engine_path, function):
    runtime = trt.Runtime(LOGGER)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None or engine.num_bindings != 2:
        raise ValueError("Invalid or incompatible TensorRT engine")
    context = engine.create_execution_context()
    entry, = [i for i in range(engine.num_bindings) if engine.binding_is_input(i)]
    exit_tensor, = [i for i in range(engine.num_bindings) if not engine.binding_is_input(i)]
    if engine.get_binding_dtype(entry) != trt.float32 or engine.get_binding_dtype(exit_tensor) != trt.float32:
        raise ValueError("TensorRT changed an external tensor dtype")
    output = np.empty(tuple(context.get_binding_shape(exit_tensor)), dtype=np.float32)
    if output.shape != (1, 1000):
        raise ValueError("TensorRT changed the output shape")
    gpu = DeviceMemory()
    try:
        pointers = [None, None]
        pointers[entry] = gpu.allocate(1 * 3 * 224 * 224 * 4)
        pointers[exit_tensor] = gpu.allocate(output.nbytes)
        addresses = [p.value for p in pointers]

        def predict(x):
            gpu.upload(pointers[entry], x)
            if not context.execute_v2(addresses):
                raise RuntimeError("TensorRT inference failed")
            gpu.download(output, pointers[exit_tensor])
            return output

        return function(predict)
    finally:
        gpu.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("check", "time"))
    p.add_argument("graph", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("reference", type=Path, help="Unoptimized ONNX Runtime scores for the same 300 inputs")
    p.add_argument("out", type=Path)
    p.add_argument("--workspace-mib", type=int, default=256)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    record = metadata(args)
    model = args.out / "model.plan"
    report = args.out / "qualification.json"
    with np.load(str(args.inputs), allow_pickle=False) as pack:
        data = pack["tensors"][:, None]
        labels = pack["labels"]
    if data.shape != (300, 1, 3, 224, 224) or data.dtype != np.float32:
        raise ValueError("The TensorRT comparison requires the validated 300-image input bundle")
    if args.phase == "check":
        model.write_bytes(make_engine(args.graph, args.workspace_mib))
        ref = np.load(str(args.reference), allow_pickle=False)
        got = run_engine(model, lambda run: np.concatenate([run(x).copy() for x in data]))
        if ref.shape != (300, 1000) or ref.dtype != np.float32 or not np.isfinite(got).all():
            raise ValueError("Reference or engine output violates the Float32 contract")
        gap = np.abs(got - ref).max(axis=1)
        thresholds = .002 + .001 * np.abs(ref).max(axis=1)
        agreement = float(np.mean(ref.argmax(1) == got.argmax(1)))
        drop = 100 * float(np.mean(ref.argmax(1) == labels) - np.mean(got.argmax(1) == labels))
        record.update(sha256=sha(model), passed=bool(np.all(gap <= thresholds) and agreement >= .99 and drop <= 1),
                      max_difference=float(gap.max()), top1_agreement=agreement, accuracy_drop_pp=drop)
        report.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(json.dumps(record), flush=True)
        return
    qualified = json.loads(report.read_text(encoding="utf-8"))
    if not qualified["passed"] or qualified["sha256"] != sha(model) or any(qualified[k] != v for k, v in record.items()):
        raise ValueError("Model, inputs and device engine must match a passing qualification")

    def collect(predict):
        timings = []
        for block in range(1, 5):
            for image in data[:6]:
                predict(image)
            for iteration, image in enumerate(data[:12], 1):
                start = perf_counter()
                predict(image)
                timings.append((block, iteration, (perf_counter() - start) * 1000))
        return timings

    times = run_engine(model, collect)
    with (args.out / "native-timing.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("block", "iteration", "input_to_output_ms"))
        writer.writerows(times)
    print("TensorRT 8 FP32 median with transfers: {:.3f} ms".format(median(t[2] for t in times)))


if __name__ == "__main__":
    main()
