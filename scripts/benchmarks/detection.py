"""Run common serial preprocessing, inference and decoding for YuNet and YOLOX."""

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
try:
    from time import perf_counter_ns
except ImportError:
    from time import perf_counter

    def perf_counter_ns():
        return int(perf_counter() * 10**9)

import cv2
import numpy as np


STRIDES = (8, 16, 32)


def sha(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_input(image, size, padding):
    h, w = image.shape[:2]
    ratio = min(size / h, size / w)
    compressed = cv2.resize(image, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), padding, dtype=np.uint8)
    canvas[:compressed.shape[0], :compressed.shape[1]] = compressed
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32), ratio


def predictor(name, model, threads, artifact=None):
    if name == "ncnn":
        from yolox_runtime import ncnn_predictor

        return ncnn_predictor(artifact, threads)
    if name == "tensorrt":
        from yolox_runtime import TensorRT

        return TensorRT(artifact)
    if name == "onnxruntime":
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        entry, = session.get_inputs()
        outputs = [p.name for p in session.get_outputs()]
        return lambda x: dict(zip(outputs, session.run(outputs, {entry.name: x}), strict=True))
    if name == "opencv":
        cv2.setNumThreads(threads)
        cv2.ocl.setUseOpenCL(False)
        net = cv2.dnn.readNetFromONNX(str(model), engine=cv2.dnn.ENGINE_OPENCV)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        outputs = net.getUnconnectedOutLayersNames()

        def predict(x):
            net.setInput(x)
            return dict(zip(outputs, net.forward(outputs), strict=True))

        return predict
    import openvino as ov

    core = ov.Core()
    graph = core.read_model(str(model))
    outputs = [port.any_name for port in graph.outputs]
    compiled = core.compile_model(graph, "CPU", {
        "PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1, "INFERENCE_NUM_THREADS": threads,
        "ENABLE_CPU_PINNING": False, "INFERENCE_PRECISION_HINT": "f32",
    })
    request = compiled.create_infer_request()

    def predict(x):
        result = request.infer({0: x}, share_inputs=False, share_outputs=False)
        return {name: result[index] for index, name in enumerate(outputs)}

    return predict


def prior_grid(size, stride):
    axis = np.arange(size // stride, dtype=np.float32)
    x, y = np.meshgrid(axis, axis)
    return np.stack((x, y), axis=-1).reshape(-1, 2)


def decode_yolox(raw, size):
    value, = raw.values()
    rows = value.reshape(-1, 85)
    grid = np.concatenate([prior_grid(size, s) for s in STRIDES])
    strides = np.concatenate([np.full(((size // s) ** 2, 1), s, np.float32) for s in STRIDES])
    centers = (rows[:, :2] + grid) * strides
    dims = np.exp(rows[:, 2:4]) * strides
    scores = rows[:, 4:5] * rows[:, 5:]
    return np.column_stack((centers - dims / 2, dims)), scores.max(axis=1), scores.argmax(axis=1)


def decode_yunet(raw, size):
    boxes, scores = [], []
    for s in STRIDES:
        grid = prior_grid(size, s)
        coords = raw[f"bbox_{s}"].reshape(-1, 4)
        dims = np.exp(coords[:, 2:4]) * s
        centers = (coords[:, :2] + grid) * s
        boxes.append(np.column_stack((centers - dims / 2, dims)))
        cls = np.clip(raw[f"cls_{s}"].reshape(-1), 0, 1)
        obj = np.clip(raw[f"obj_{s}"].reshape(-1), 0, 1)
        scores.append(np.sqrt(cls * obj))
    return np.concatenate(boxes), np.concatenate(scores), np.zeros(sum(map(len, scores)), dtype=int)


def detections(raw, model, size, ratio, image, cutoff):
    decoder = decode_yunet if model == "yunet" else decode_yolox
    boxes, scores, classes = decoder(raw, size)
    choose = np.flatnonzero((scores >= cutoff) & np.isfinite(boxes).all(axis=1))
    # mergesort preserves ties and is also available in the Nano's NumPy 1.13.
    choose = choose[np.argsort(-scores[choose], kind="mergesort")[:5000]]
    boxes, scores, classes = boxes[choose] / ratio, scores[choose], classes[choose]
    if not len(choose):
        return []
    if model == "yunet":
        indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), cutoff, .3)
    elif hasattr(cv2.dnn, "NMSBoxesBatched"):
        indices = cv2.dnn.NMSBoxesBatched(boxes.tolist(), scores.tolist(), classes.tolist(), cutoff, .65)
    else:
        # OpenCV 4.1 uses the same NMS kernel without the class-offset wrapper.
        max_coordinate = max(0., float(np.max(boxes[:, :2] + boxes[:, 2:])))
        shifted = boxes.astype(np.float64)
        shifted[:, :2] += ((max_coordinate + 1) * classes)[:, None]
        indices = cv2.dnn.NMSBoxes(shifted.tolist(), scores.tolist(), cutoff, .65)
    h, w = image.shape[:2]
    objects = []
    for k in np.asarray(indices, dtype=int).flat[:1000 if model == "yunet" else 100]:
        x, y, s, t = boxes[k]
        right, bottom = min(float(x + s), w), min(float(y + t), h)
        left, top = max(float(x), 0), max(float(y), 0)
        if right > left and bottom > top:
            objects.append((int(classes[k]), float(scores[k]), [left, top, right - left, bottom - top]))
    return objects


def check_output(reference, actual):
    if reference.keys() != actual.keys():
        raise ValueError(f"Output names changed: {list(actual)}")
    largest = 0.
    for key, expected in reference.items():
        value = actual[key]
        if value.shape != expected.shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Output contract failed for {key}")
        diff = float(np.max(np.abs(value - expected)))
        if diff > .002 + .001 * float(np.max(np.abs(expected))):
            raise ValueError(f"Output parity failed for {key}. Maximum difference is {diff}")
        largest = max(diff, largest)
    return largest


def reference_output(referee, tensor, cache, index):
    if cache is None:
        return referee(tensor)
    file = cache / f"{index:04d}.npz"
    if file.is_file():
        with np.load(file, allow_pickle=False) as stored:
            return dict(stored)
    output = referee(tensor)
    partial = file.with_suffix(".part")
    with partial.open("wb") as stream:
        np.savez(stream, **output)
    partial.replace(file)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("yunet", "yolox"))
    p.add_argument("engine", choices=("onnxruntime", "opencv", "openvino", "ncnn", "tensorrt"))
    p.add_argument("graph", type=Path)
    p.add_argument("dataset", type=Path, help="Dataset folder with manifest.json and JPEGs")
    p.add_argument("output", type=Path)
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--threads", type=int, choices=(1, 4), default=1)
    p.add_argument("--validate", action="store_true", help="Check every image against ONNX Runtime")
    p.add_argument("--limit", type=int)
    p.add_argument("--reference-cache", type=Path, help="Reuse one-thread ONNX Runtime outputs during validation")
    p.add_argument("--reference-source", type=Path, help="Read qualified ONNX Runtime arrays from this directory")
    p.add_argument("--reference-inputs", type=Path, help="Verify the exact native tensors used for the reference arrays")
    p.add_argument("--artifact", type=Path, help="NCNN param/bin directory or native TensorRT engine plan")
    args = p.parse_args()
    if args.size % 32 or (args.model == "yolox" and args.size != 640):
        p.error("Use a multiple of 32 for YuNet or 640 for the fixed YOLOX graph")
    if args.engine in ("ncnn", "tensorrt") and (args.artifact is None or args.model != "yolox"):
        p.error("NCNN and TensorRT need a qualified YOLOX runtime artifact")
    if args.reference_source and (not args.validate or args.reference_cache):
        p.error("Use the read-only reference source only for validation")
    if args.reference_inputs and not args.reference_source:
        p.error("An input index requires a reference source")
    selected = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
    images = selected["images"][:args.limit]
    ids = selected["category_ids"]
    if not images or any(sha(args.dataset / item["file_name"]) != item["sha256"] for item in images):
        raise ValueError("Input JPEG files do not match the declared dataset")
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:args.threads])
    cv2.setNumThreads(args.threads)
    model = predictor(args.engine, args.graph, args.threads, args.artifact)
    referee = predictor("onnxruntime", args.graph, 1) if args.validate and not args.reference_source else None
    graph_sha = sha(args.graph)
    dataset_sha = sha(args.dataset / "manifest.json")
    input_index = None
    if args.reference_inputs:
        input_index = json.loads(args.reference_inputs.read_text(encoding="utf-8"))
        if input_index["graph_sha256"] != graph_sha or input_index["manifest_sha256"] != dataset_sha:
            raise ValueError("Native input index does not match the detector graph and subset")
    cache = None
    if args.reference_cache:
        if not args.validate:
            p.error("Reference caching requires --validate")
        import onnxruntime as ort

        identity = dict(model=args.model, size=args.size, graph=graph_sha, dataset=dataset_sha,
                        onnxruntime=ort.__version__, opencv=cv2.__version__, code=sha(Path(__file__)))
        folder = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        cache = args.reference_cache / folder
        cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=False)
    padding = 0 if args.model == "yunet" else 114
    cutoff = .01
    output = []
    max_error = None
    with (args.output / "latency.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "decode_jpeg_ns", "preprocess_ns", "inference_ns", "postprocess_ns"))
        for index, entry in enumerate(images):
            begin = perf_counter_ns()
            image = cv2.imread(str(args.dataset / entry["file_name"]))
            decoded = perf_counter_ns()
            if image is None:
                raise ValueError(f"Undecodable image {entry['file_name']}")
            pixels = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if args.model == "yolox" else image
            tensor, scale = model_input(pixels, args.size, padding)
            if input_index and sha256(tensor.tobytes()).hexdigest() != input_index["tensors"][str(entry["id"])]:
                raise ValueError("Native detector input differs from the saved reference tensor")
            prepared = perf_counter_ns()
            if index == 0:
                for _ in range(6):
                    model(tensor)
                warm = perf_counter_ns() - prepared
                begin += warm
                decoded += warm
                prepared += warm
            out = model(tensor)
            inferred = perf_counter_ns()
            found = detections(out, args.model, args.size, scale, image, cutoff)
            completed = perf_counter_ns()
            writer.writerow((entry["id"], decoded-begin, prepared-decoded, inferred-prepared, completed-inferred))
            if args.validate:
                if args.reference_source:
                    with np.load(args.reference_source / "{:04d}.npz".format(index), allow_pickle=False) as data:
                        expected = dict(data)
                else:
                    expected = reference_output(referee, tensor, cache, index)
                max_error = max(check_output(expected, out), max_error or 0.)
            output.extend({"image_id": entry["id"], "category_id": ids[cls], "bbox": box, "score": score}
                          for cls, score, box in found)
    rss = None
    if sys.platform == "linux":
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (args.output / "detections.json").write_text(json.dumps(output, allow_nan=False), encoding="utf-8")
    result = {"engine": args.engine, "model": args.model, "graph_sha256": graph_sha,
              "dataset_manifest_sha256": dataset_sha, "size": args.size, "count": len(images),
              "threads": args.threads, "peak_rss_kib": rss, "reference_max_difference": max_error,
              "opencv_version": cv2.__version__, "numpy_version": np.__version__,
              "kind": "output-validation" if args.validate else "timing"}
    if cache is not None:
        result["reference_cache_id"] = cache.name
    if args.engine == "ncnn":
        result["runtime_artifacts"] = {name: sha(args.artifact / name) for name in ("yolox.param", "yolox.bin")}
    if args.engine == "tensorrt":
        import tensorrt

        result["tensorrt_version"] = tensorrt.__version__
        result["runtime_artifacts"] = {"plan": sha(args.artifact)}
        model.close()
    if args.reference_inputs:
        result["reference_inputs_sha256"] = sha(args.reference_inputs)
    (args.output / "complete.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
