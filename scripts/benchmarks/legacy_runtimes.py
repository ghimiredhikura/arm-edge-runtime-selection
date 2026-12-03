"""CPU adapters for original inference engines supplied through native SDKs."""

import ctypes as c
import os

import numpy as np


class TengineOptions(c.Structure):
    _fields_ = [("num_thread", c.c_int), ("cluster", c.c_int),
                ("precision", c.c_int), ("affinity", c.c_uint64)]


def bind(lib, name, result, *args):
    function = getattr(lib, name)
    function.restype = result
    function.argtypes = args
    return function


def load_tengine(path, threads):
    native = c.CDLL(os.environ["FGCS_TENGINE_LIBRARY"])
    integer, pointer, text = c.c_int, c.c_void_p, c.c_char_p
    init = bind(native, "init_tengine", integer)
    create = bind(native, "create_graph", pointer, pointer, text, text)
    input_tensor = bind(native, "get_graph_input_tensor", pointer, pointer, integer, integer)
    output_tensor = bind(native, "get_graph_output_tensor", pointer, pointer, integer, integer)
    shape = bind(native, "set_tensor_shape", integer, pointer, c.POINTER(integer), integer)
    set_buffer = bind(native, "set_tensor_buffer", integer, pointer, pointer, integer)
    prepare = bind(native, "prerun_graph_multithread", integer, pointer, TengineOptions)
    run = bind(native, "run_graph", integer, pointer, integer)
    get_buffer = bind(native, "get_tensor_buffer", pointer, pointer)
    get_size = bind(native, "get_tensor_buffer_size", integer, pointer)

    if init() != 0:
        raise RuntimeError("Tengine initialization failed")
    graph = create(None, b"tengine", os.fsencode(path))
    if not graph:
        raise ValueError("Tengine could not load the pinned model")
    first, last = input_tensor(graph, 0, 0), output_tensor(graph, 0, 0)
    image = np.empty((1, 3, 224, 224), dtype=np.float32)
    dimensions = (integer * 4)(*image.shape)
    mask = sum(1 << core for core in os.sched_getaffinity(0))
    if not first or not last or shape(first, dimensions, 4) or set_buffer(first, image.ctypes.data, image.nbytes):
        raise ValueError("Tengine rejected the Float32 image tensor")
    if prepare(graph, TengineOptions(threads, 0, 0, mask)):
        raise ValueError("Tengine graph preparation failed")

    def predict(x):
        np.copyto(image, x)
        if run(graph, 1) or get_size(last) != 4000:
            raise ValueError("Tengine failed or returned a non-classification tensor")
        value = get_buffer(last)
        if not value:
            raise ValueError("Tengine classifier output is unavailable")
        return np.ctypeslib.as_array((c.c_float * 1000).from_address(value)).copy().reshape(1, 1000)

    return predict


def load_paddle(path, threads):
    native = c.CDLL(os.environ["FGCS_PADDLE_LIBRARY"])
    float_pointer = c.POINTER(c.c_float)
    prepare = bind(native, "fgcs_paddle_load", c.c_void_p, c.c_char_p, c.c_int)
    run = bind(native, "fgcs_paddle_predict", c.c_int, c.c_void_p, float_pointer, float_pointer)
    engine = prepare(os.fsencode(path), threads)
    if not engine:
        raise ValueError("Paddle Lite could not prepare the pinned model")
    output = np.empty((1, 1000), dtype=np.float32)

    def predict(x):
        data = np.ascontiguousarray(x, dtype=np.float32)
        if run(engine, data.ctypes.data_as(float_pointer), output.ctypes.data_as(float_pointer)):
            raise ValueError("Paddle Lite failed or returned a non-classification tensor")
        return output.copy()

    return predict


def load_armnn(path, threads):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType, load_delegate

    delegate = load_delegate(os.environ["FGCS_ARMNN_DELEGATE"],
                             {"backends": "CpuAcc", "number-of-threads": str(threads)})
    interpreter = Interpreter(model_path=str(path), num_threads=threads, experimental_delegates=[delegate],
                              experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interpreter.allocate_tensors()
    entry, = interpreter.get_input_details()
    out, = interpreter.get_output_details()
    expected = tuple(entry["shape"])
    if expected not in {(1, 3, 224, 224), (1, 224, 224, 3)} or entry["dtype"] != np.float32:
        raise ValueError("Unexpected Arm NN Float32 input layout")
    if not any(op["op_name"] == "DELEGATE" for op in interpreter._get_ops_details()):
        raise ValueError("Arm NN did not delegate the graph")

    def predict(x):
        image = x if expected[1] == 3 else np.ascontiguousarray(x.transpose(0, 2, 3, 1))
        interpreter.set_tensor(entry["index"], image)
        interpreter.invoke()
        return interpreter.get_tensor(out["index"])

    return predict
