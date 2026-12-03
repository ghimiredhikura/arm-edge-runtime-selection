"""Qualify YOLOX and measure its request latency through a single-worker service."""

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import csv
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from queue import Queue
from statistics import median
import subprocess
import sys
from threading import Thread
from time import sleep, perf_counter_ns
from urllib.request import Request, urlopen

import cv2
import numpy as np

from detection import check_output, detections, model_input, predictor, sha


SIZE = 640
MAX_JPEG = 16 * 1024 * 1024
ENGINES = ("onnxruntime", "opencv", "openvino", "ncnn", "tensorrt", "ort-cuda", "openvino-gpu")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def gpu_predictor(engine, graph, threads):
    if engine == "ort-cuda":
        import onnxruntime as ort

        if os.name == "nt":
            ort.preload_dlls(directory="")
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("CUDAExecutionProvider is unavailable")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        session = ort.InferenceSession(str(graph), options,
                                       providers=[("CUDAExecutionProvider", {"use_tf32": "0"})])
        session.disable_fallback()
        if session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("The YOLOX graph did not initialize on CUDA")
        name = session.get_inputs()[0].name
        names = [item.name for item in session.get_outputs()]
        return lambda x: dict(zip(names, session.run(names, {name: x})))
    import openvino as ov

    core = ov.Core()
    if not any(name == "GPU" or name.startswith("GPU.") for name in core.available_devices):
        raise RuntimeError("The OpenVINO GPU plugin cannot see a GPU")
    model = core.read_model(str(graph))
    compiled = core.compile_model(model, "GPU",
                                  {"PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1,
                                   "INFERENCE_PRECISION_HINT": "f32"})
    if not all(name.startswith("GPU") for name in compiled.get_property("EXECUTION_DEVICES")):
        raise RuntimeError("Unexpected execution device in the OpenVINO GPU configuration")
    request = compiled.create_infer_request()
    names = [port.any_name for port in model.outputs]

    def predict(x):
        result = request.infer({0: x}, share_inputs=False, share_outputs=False)
        return {name: result[i] for i, name in enumerate(names)}

    return predict


def load_engine(engine, graph, threads, artifact):
    cv2.setNumThreads(threads)
    cv2.ocl.setUseOpenCL(False)
    if engine in ("ort-cuda", "openvino-gpu"):
        return gpu_predictor(engine, graph, threads)
    if engine in ("ncnn", "tensorrt") and not artifact:
        raise ValueError(f"{engine} requires a qualified artifact")
    return predictor(engine, graph, threads, artifact)


def image_data(dataset, limit=None):
    manifest = read(dataset / "manifest.json")
    images = []
    for item in manifest["images"][:limit]:
        path = dataset / item["file_name"]
        if sha(path) != item["sha256"]:
            raise ValueError(f"Input file differs from the manifest: {path.name}")
        images.append((item["id"], path.read_bytes()))
    return manifest, images


def prepare(jpeg):
    start = perf_counter_ns()
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode JPEG")
    done = perf_counter_ns()
    tensor, scale = model_input(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), SIZE, 114)
    return image, tensor, scale, done - start, perf_counter_ns() - done


def execute(model, jpeg, arrived):
    started = perf_counter_ns()
    image, tensor, scale, decode_ns, preprocess_ns = prepare(jpeg)
    infer_start = perf_counter_ns()
    raw = model(tensor)
    infer_end = perf_counter_ns()
    boxes = detections(raw, "yolox", SIZE, scale, image, .01)
    ended = perf_counter_ns()
    result = {"queue_ns": started - arrived, "decode_ns": decode_ns, "preprocess_ns": preprocess_ns,
              "inference_ns": infer_end - infer_start, "postprocess_ns": ended - infer_end,
              "boxes": [[int(category), float(score), [float(v) for v in box]] for category, score, box in boxes]}
    if sys.platform == "linux":
        import resource
        result["server_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result


def qualification(args, model, manifest, samples):
    reference = None if args.reference_source else predictor("onnxruntime", args.graph, 1)
    index = read(args.reference_index) if args.reference_index else None
    if index and (index["graph_sha256"] != sha(args.graph) or
                  index["manifest_sha256"] != sha(args.dataset / "manifest.json")):
        raise ValueError("The native input index refers to a different graph or image set")
    detection_rows, max_difference = [], 0.
    for i, (key, jpeg) in enumerate(samples):
        image, tensor, scale, _, _ = prepare(jpeg)
        if index and sha256(tensor.tobytes()).hexdigest() != index["tensors"][str(key)]:
            raise ValueError(f"Native preprocessing changed the reference tensor for image {key}")
        if args.reference_source:
            with np.load(args.reference_source / f"{i:04d}.npz", allow_pickle=False) as stored:
                expected = dict(stored)
        else:
            expected = reference(tensor)
        raw = model(tensor)
        max_difference = max(max_difference, check_output(expected, raw))
        detection_rows.extend(dict(image_id=key, category_id=manifest["category_ids"][cls],
                                   bbox=box, score=score)
                              for cls, score, box in detections(raw, "yolox", SIZE, scale, image, .01))
    write(args.output / "detections.json", detection_rows)
    with (args.output / "latency.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id",))
        writer.writerows((key,) for key, _ in samples)
    write(args.output / "complete.json",
          dict(kind="output-validation", model="yolox", engine=args.engine, size=SIZE, count=len(samples),
               reference_max_difference=max_difference, threads=args.threads, graph_sha256=sha(args.graph),
               dataset_manifest_sha256=sha(args.dataset / "manifest.json"),
               opencv_version=cv2.__version__, numpy_version=np.__version__))


class Loop:
    def __init__(self, model, first):
        _, tensor, _, _, _ = prepare(first)
        for _ in range(6):
            model(tensor)
        self.model = model
        self.queue = Queue()
        self.thread = Thread(target=self.consume, daemon=True)
        self.thread.start()

    def consume(self):
        while True:
            work = self.queue.get()
            if work is None:
                break
            jpeg, arrived, result = work
            try:
                result.set_result(execute(self.model, jpeg, arrived))
            except (RuntimeError, ValueError, cv2.error) as error:
                result.set_exception(error)

    def submit(self, jpeg):
        result = Future()
        self.queue.put((jpeg, perf_counter_ns(), result))
        return result.result()

    def close(self):
        self.queue.put(None)
        self.thread.join()


def endpoint(loop, bind, port, token):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if token and self.headers.get("Authorization") != f"Bearer {token}":
                self.send_error(401)
                return
            if self.path != "/infer":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_JPEG:
                    self.send_error(400)
                    return
                result = loop.submit(self.rfile.read(size))
                data = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (RuntimeError, ValueError, cv2.error):
                self.send_error(422)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((bind, port), Handler)


def schedule(count, rate, pattern):
    if pattern == "steady":
        return [index / rate for index in range(count)]
    # Four-frame bursts with the same mean offered rate as the steady stream.
    return [(index // 4) * 4 / rate + (index % 4) * .08 / rate for index in range(count)]


def request(address, token, jpeg, due, key, position):
    started = perf_counter_ns()
    headers = {"Content-Type": "image/jpeg"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urlopen(Request(address + "/infer", data=jpeg, headers=headers), timeout=120) as response:
            row = json.load(response)
        row["detections"] = len(row.pop("boxes"))
        row["ok"] = True
    except (OSError, ValueError) as error:
        row = dict(ok=False, error=str(error))
    ended = perf_counter_ns()
    return dict(row, image_id=key, position=position, client_start_delay_ns=max(0, started - due),
                client_latency_ns=ended - due, client_http_ns=ended - started)


def drive(args, address, token, samples):
    arrivals = schedule(args.requests, args.rate, args.pattern)
    started = perf_counter_ns()
    with ThreadPoolExecutor(max_workers=64) as clients:
        pending = []
        for i, elapsed in enumerate(arrivals):
            due = started + round(elapsed * 1e9)
            sleep(max(0, (due - perf_counter_ns()) / 1e9))
            key, jpeg = samples[i % len(samples)]
            pending.append(clients.submit(request, address, token, jpeg, due, key, i))
        results = [p.result() for p in pending]
    seconds = (perf_counter_ns() - started) / 1e9
    passed = [r for r in results if r["ok"]]
    values = [r["client_latency_ns"] / 1e6 for r in passed]
    hits = sum(r["client_latency_ns"] <= args.deadline * 1e6 for r in passed)
    metrics = dict(requests=len(results), responses=len(passed), deadline_ms=args.deadline,
                   deadline_hits=hits, elapsed_s=seconds, deadline_goodput=hits / seconds,
                   median_ms=median(values) if values else None,
                   p95_ms=float(np.quantile(values, .95)) if values else None,
                   p99_ms=float(np.quantile(values, .99)) if values else None,
                   pattern=args.pattern, rate=args.rate)
    rss = [r["server_peak_rss_kib"] for r in passed if "server_peak_rss_kib" in r]
    if rss:
        metrics["peak_worker_rss_mib"] = max(rss) / 1024
    write(args.output / "requests.json", results)
    write(args.output / "summary.json", metrics)
    print(json.dumps(metrics), flush=True)


def local_service(args, token, samples):
    server_out = args.output / "server"
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "serve",
               str(args.dataset), str(server_out), "--engine", args.engine,
               "--graph", str(args.graph), "--threads", str(args.threads)]
    if args.artifact:
        command.extend(("--artifact", str(args.artifact)))
    with (args.output / "server.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as server:
            try:
                ready = server_out / "endpoint.json"
                limit = perf_counter_ns() + 120_000_000_000
                while not ready.is_file():
                    if server.poll() is not None or perf_counter_ns() > limit:
                        raise RuntimeError(f"The local service failed to start. See {log.name}")
                    sleep(.10)
                drive(args, read(ready)["endpoint"], token, samples)
            finally:
                server.terminate()
                server.wait(timeout=15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("qualify", "local", "serve", "client"))
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", choices=ENGINES)
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--reference-source", type=Path)
    parser.add_argument("--reference-index", type=Path)
    parser.add_argument("--threads", type=int, choices=(1, 4), default=4)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--endpoint")
    parser.add_argument("--requests", type=int, default=600)
    parser.add_argument("--rate", type=float, default=.6)
    parser.add_argument("--deadline", type=float, default=2000)
    parser.add_argument("--pattern", choices=("steady", "burst"), default="steady")
    args = parser.parse_args()
    if args.requests <= 0 or args.rate <= 0 or args.deadline <= 0:
        parser.error("The request count, rate and deadline must be positive")
    if args.action in ("qualify", "local", "serve") and (not args.graph or not args.engine):
        parser.error("Set a graph and engine for inference")
    if args.action == "client" and not args.endpoint:
        parser.error("The client requires an endpoint")
    if args.reference_index and not args.reference_source:
        parser.error("An input index requires a frozen reference")
    token = os.environ.get("FGCS_VISION_TOKEN")
    if args.action == "serve" and args.bind != "127.0.0.1" and not token:
        parser.error("Set FGCS_VISION_TOKEN before binding to the LAN")
    if hasattr(os, "sched_getaffinity") and args.action in ("qualify", "serve"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:args.threads])
    manifest, samples = image_data(args.dataset, 1 if args.action == "serve" else None)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.action == "client":
        drive(args, args.endpoint, token, samples)
        return
    if args.action == "local":
        local_service(args, token, samples)
        return
    model = load_engine(args.engine, args.graph, args.threads, args.artifact)
    if args.action == "qualify":
        qualification(args, model, manifest, samples)
        return
    loop = Loop(model, samples[0][1])
    server = endpoint(loop, args.bind, args.port, token)
    address = f"http://{args.bind}:{server.server_address[1]}"
    pending = args.output / "endpoint.part"
    write(pending, dict(endpoint=address, engine=args.engine, graph_sha256=sha(args.graph), threads=args.threads))
    pending.replace(args.output / "endpoint.json")
    print(address, flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        loop.close()


if __name__ == "__main__":
    main()
