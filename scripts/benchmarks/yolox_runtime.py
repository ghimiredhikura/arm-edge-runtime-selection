"""FP32 YOLOX runtime adapters for NCNN and native Jetson TensorRT 8."""

import argparse
import os
from pathlib import Path

import numpy as np

INPUT_SHAPE = (1, 3, 640, 640)
OUTPUT_SHAPE = (1, 8400, 85)


def ncnn_predictor(directory, threads):
    import ncnn

    net = ncnn.Net()
    net.opt.num_threads = threads
    net.opt.use_vulkan_compute = False
    net.opt.use_fp16_packed = False
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_arithmetic = False
    net.opt.use_bf16_storage = False
    if net.load_param(str(directory / "yolox.param")) or net.load_model(str(directory / "yolox.bin")):
        raise ValueError("NCNN could not load the FP32 YOLOX conversion")
    entry, = net.input_names()
    output, = net.output_names()

    def predict(tensor):
        extractor = net.create_extractor()
        if extractor.input(entry, ncnn.Mat(tensor[0])):
            raise ValueError("NCNN rejected the YOLOX input")
        status, result = extractor.extract(output)
        value = np.asarray(result)
        if status or value.size != np.prod(OUTPUT_SHAPE):
            raise ValueError("NCNN did not return an 8400 x 85 YOLOX output")
        return {"output": value.reshape(OUTPUT_SHAPE).copy()}

    return predict


class TensorRT:
    def __init__(self, plan):
        from jetson_trt8 import DeviceMemory, LOGGER, trt

        self.runtime = trt.Runtime(LOGGER)
        self.engine = self.runtime.deserialize_cuda_engine(plan.read_bytes())
        if self.engine is None or self.engine.num_bindings != 2:
            raise ValueError("Invalid TensorRT YOLOX plan")
        self.context = self.engine.create_execution_context()
        entry, = [i for i in range(2) if self.engine.binding_is_input(i)]
        output, = [i for i in range(2) if not self.engine.binding_is_input(i)]
        if (any(self.engine.get_binding_dtype(i) != trt.float32 for i in range(2))
                or tuple(self.context.get_binding_shape(entry)) != INPUT_SHAPE
                or tuple(self.context.get_binding_shape(output)) != OUTPUT_SHAPE):
            raise ValueError("Unexpected TensorRT YOLOX input or output")
        self.value = np.empty(OUTPUT_SHAPE, dtype=np.float32)
        self.memory = DeviceMemory()
        self.pointers = [None, None]
        self.pointers[entry] = self.memory.allocate(int(np.prod(INPUT_SHAPE)) * 4)
        self.pointers[output] = self.memory.allocate(self.value.nbytes)
        self.addresses = [ptr.value for ptr in self.pointers]
        self.entry = self.pointers[entry]
        self.output = self.pointers[output]

    def __call__(self, tensor):
        self.memory.upload(self.entry, tensor)
        if not self.context.execute_v2(self.addresses):
            raise RuntimeError("TensorRT YOLOX inference failed")
        self.memory.download(self.value, self.output)
        return {"output": self.value}

    def close(self):
        self.memory.close()


def main():
    from jetson_trt8 import make_engine, trt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--workspace-mib", type=int, default=256)
    args = parser.parse_args()
    print("TensorRT {} FP32/TF32 off, {} MiB workspace".format(trt.__version__, args.workspace_mib), flush=True)
    partial = args.plan.with_suffix(".part")
    partial.write_bytes(make_engine(args.graph, args.workspace_mib, input_shape=INPUT_SHAPE))
    os.replace(str(partial), str(args.plan))


if __name__ == "__main__":
    main()
