"""Trace runtime execution and time paired fixed-graph controls without profiling."""

import argparse
from datetime import timedelta
import importlib
import json
import os
from pathlib import Path
import random
from shutil import copy2
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from benchmark import GATE, digest, dump, isolated_call, load, ort_session, output_vector
from selection_budget_measure import CPUS, GUARDS, read, verify


CONV = "convnext_tiny"
REP = "repvit_m0_9"
FACTORS = {"onnxruntime": ("default", "optimization-disabled"),
           "opencv": ("default", "winograd-disabled"), "openvino": ("default",)}
COMPARATORS = {"mnn": ("default",), "litert": ("default",)}


def opencv(path, threads, setting, trace):
    import cv2

    cv2.setNumThreads(threads)
    cv2.ocl.setUseOpenCL(False)
    net = cv2.dnn.readNetFromONNX(str(path))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    if setting == "winograd-disabled":
        net.enableWinograd(False)

    def predict(tensor):
        net.setInput(tensor)
        return net.forward()

    def events():
        _, times = net.getPerfProfile()
        scale = 1e6 / cv2.getTickFrequency()
        return [dict(name=name, operator=net.getLayer(net.getLayerId(name)).type,
                     duration_us=float(ticks) * scale)
                for name, ticks in zip(net.getLayerNames(), times, strict=True)]

    return predict, events if trace else None


def openvino(path, threads, trace):
    import openvino as ov

    options = {"PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1, "INFERENCE_NUM_THREADS": threads,
               "ENABLE_CPU_PINNING": False, "INFERENCE_PRECISION_HINT": "f32"}
    if trace:
        options["PERF_COUNT"] = "YES"
    compiled = ov.Core().compile_model(str(path), "CPU", options)
    request = compiled.create_infer_request()

    def events():
        return [dict(name=row.node_name, operator=row.node_type, kernel=row.exec_type,
                     status=str(row.status), duration_us=row.real_time / timedelta(microseconds=1))
                for row in request.profiling_info]

    return lambda x: request.infer({0: x}, share_inputs=False, share_outputs=False)[0], events if trace else None


def worker():
    job = json.load(sys.stdin)
    os.sched_setaffinity(0, job["cpus"])
    path = Path(job["model_path"])
    engine, threads, setting = job["engine"], job["threads"], job["setting"]
    tensors = np.load(job["input_file"], mmap_mode="r", allow_pickle=False)
    stage = job["stage"]
    started = perf_counter_ns()
    finish = events = None
    if engine == "onnxruntime":
        graph = job.get("graph") if stage == "trace" else None
        session, predict = ort_session(path, threads, optimized=setting == "default",
                                       graph=graph, profile=job.get("trace_path"))
        finish = session.end_profiling
    elif engine == "opencv":
        predict, events = opencv(path, threads, setting, stage == "trace")
    elif engine == "openvino":
        predict, events = openvino(path, threads, stage == "trace")
    else:
        predict = load(engine, path, threads)
    setup = perf_counter_ns() - started
    if stage == "qualification":
        outputs = [output_vector(predict(np.array(x[None], copy=True))).copy() for x in tensors]
        np.save(job["output"], np.stack(outputs))
        result = {"outputs": len(outputs)}
    else:
        for _ in range(6):
            predict(np.array(tensors[0], copy=True))
        times, layer_profiles, outputs = [], [], []
        for x in tensors:
            tensor = np.array(x, copy=True)
            t0 = perf_counter_ns()
            value = predict(tensor)
            times.append(perf_counter_ns() - t0)
            if stage == "trace":
                outputs.append(output_vector(value).copy())
                if events:
                    layer_profiles.append(events())
        result = {"times": times, "setup_ns": setup}
        if stage == "trace":
            np.save(job["output"], np.stack(outputs))
            if layer_profiles:
                dump(Path(job["layer_path"]), layer_profiles)
            if engine == "onnxruntime":
                result["trace"] = Path(finish()).name
    print(json.dumps(result, allow_nan=False))


def custom_call(job, cpus):
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "worker"]
    start = perf_counter_ns()
    child = subprocess.run(command, input=json.dumps(dict(job, cpus=cpus)), text=True,
                           capture_output=True, timeout=1200 if job["stage"] == "qualification" else 180)
    elapsed = perf_counter_ns() - start
    if child.returncode:
        raise RuntimeError(child.stderr.strip() or child.stdout.strip())
    record = next((line for line in child.stdout.splitlines() if line.startswith("{")), None)
    if record is None:
        raise RuntimeError("The runtime worker did not return its measurement record")
    return dict(json.loads(record), worker_wall_ns=elapsed)


def parity(reference, actual, labels):
    if reference.shape != actual.shape or not np.isfinite(actual).all():
        return {"pass": False, "reason": "invalid shape or nonfinite values"}
    delta = np.abs(reference - actual).max(axis=1)
    bound = GATE["absolute"] + GATE["relative_to_max_logit"] * np.abs(reference).max(axis=1)
    expected = reference.argmax(axis=1)
    found = actual.argmax(axis=1)
    agreement = float(np.mean(found == expected))
    drop = float(100 * (np.mean(expected == labels) - np.mean(found == labels)))
    return dict(pass_=bool(np.all(delta <= bound)) and agreement >= .99 and drop <= 1.0,
                max_logit_error=float(delta.max()), top1_agreement=agreement, top1_drop_pp=drop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    plan = read(args.plan)
    verify(plan)
    if args.resume_from and (digest(args.resume_from.parent / "mechanism-inputs.json") != digest(args.plan)):
        raise ValueError("The recovery manifest differs from the interrupted experiment")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    guard = importlib.import_module(GUARDS[plan["board"]])
    with np.load(plan["inputs"], allow_pickle=False) as data:
        labels = data["labels"].copy()
        qualify = out / "qualification-tensors.npy"
        timing = out / "timing-tensors.npy"
        tensors = data["tensors"]
        np.save(qualify, tensors)
        np.save(timing, tensors[:12, None])
    del tensors
    models = [m for m in (REP, CONV) if m in plan["cases"]]
    admitted, rejected, refs = {}, {}, {}
    for model in models:
        ref_path = out / f"{model}-reference.npy"
        recalculate = not args.resume_from or not (args.resume_from / ref_path.name).is_file()
        if recalculate:
            isolated_call(
                dict(engine="reference", model_path=plan["cases"][model]["onnxruntime"],
                     input_file=str(qualify), threads=1, cpus=CPUS, validation_output=str(ref_path)),
                CPUS[:1], timeout=1800)
        else:
            copy2(args.resume_from / ref_path.name, ref_path)
        refs[model] = np.load(ref_path, allow_pickle=False)
        if refs[model].shape != (len(labels), 1000) or not np.isfinite(refs[model]).all():
            raise ValueError("The full 300-image reference was not generated")
        engines = dict(FACTORS, **(COMPARATORS if model == CONV else {}))
        for engine, settings in engines.items():
            if engine not in plan["cases"][model]:
                continue
            for threads in (1, 4):
                for setting in settings:
                    key = f"{model}-{engine}-{threads}t-{setting}"
                    job = dict(engine=engine, model=model, model_path=plan["cases"][model][engine],
                               threads=threads, setting=setting, input_file=str(qualify), stage="qualification",
                               output=str(out / f"{key}-qualified.npy"))
                    try:
                        prior = args.resume_from / Path(job["output"]).name if args.resume_from else None
                        if prior and prior.is_file():
                            copy2(prior, job["output"])
                        else:
                            custom_call(job, CPUS[:threads])
                        actual = np.load(job["output"], allow_pickle=False)
                        quality = parity(refs[model], actual, labels)
                        if quality.get("pass_"):
                            admitted[key] = (dict(job, input_file=str(timing), stage="timing"), quality)
                        else:
                            rejected[key] = quality
                    except (RuntimeError, subprocess.SubprocessError) as error:
                        rejected[key] = dict(reason=str(error))
                    print("qualification", key, "passed" if key in admitted else "excluded", flush=True)
    dump(out / "qualification.json",
         dict(accepted={key: quality for key, (_, quality) in admitted.items()}, rejected=rejected))
    if not admitted:
        raise ValueError("No mechanism path passed qualification")
    guard.settle()
    rng = random.Random(46291)
    by_key = {key: [] for key in admitted}
    exhausted = set()
    with (out / "attempts.jsonl").open("x", encoding="utf-8") as log:
        for block in range(1, 5):
            order = list(admitted)
            rng.shuffle(order)
            for position, key in enumerate(order, 1):
                if key in exhausted:
                    continue
                job, _ = admitted[key]
                identifier = {k: job[k] for k in ("model", "engine", "threads", "setting")}
                try:
                    record, _ = guard.guarded_call(custom_call, job, CPUS[:job["threads"]], log,
                                                   dict(identifier, block=block, position=position))
                    by_key[key].append(record)
                except (RuntimeError, subprocess.SubprocessError) as error:
                    exhausted.add(key)
                    print("timing excluded", key, error, flush=True)
            print("timing block", block, flush=True)
    timings = {key: {"median_ms": median(median(r["times"]) for r in rows) / 1e6,
                     "blocks": rows}
               for key, rows in by_key.items() if len(rows) == 4}
    dump(out / "timing.json", dict(paths=timings, incomplete=sorted(exhausted)))
    traces = {}
    for key in timings:
        job, _ = admitted[key]
        if job["engine"] not in FACTORS:
            continue
        trace = dict(job, stage="trace", output=str(out / f"{key}-profiled.npy"))
        if job["engine"] == "onnxruntime":
            trace.update(graph=str(out / f"{key}-graph.onnx"), trace_path=str(out / f"{key}-trace"))
        else:
            trace["layer_path"] = str(out / f"{key}-layers.json")
        try:
            result = custom_call(trace, CPUS[:job["threads"]])
            result["parity"] = parity(refs[job["model"]][:12], np.load(trace["output"]), labels[:12])
            traces[key] = result
        except (RuntimeError, subprocess.SubprocessError) as error:
            traces[key] = dict(error=str(error))
    dump(out / "traces.json", traces)
    dump(out / "summary.json", dict(board=plan["board"], timing_count=len(timings),
                                    qualification_count=len(admitted), trace_count=len(traces)))


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        worker()
    else:
        main()
