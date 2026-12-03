"""Validate detection paths and collect repeated, guarded board timings."""

import argparse
from importlib import import_module
import json
import random
import shutil
from pathlib import Path
import subprocess
import sys
from detection import perf_counter_ns, sha


TOOLS = Path(__file__).resolve().parent
CONFIGS = (("yunet", "wider", 320), ("yunet", "wider", 640), ("yolox", "coco", 640))
ENGINES = ("onnxruntime", "opencv", "openvino")
THREADS = (1, 4)


def execute(job):
    env = shutil.which("taskset")
    cpus = ",".join(str(c) for c in range(job["threads"]))
    command = [env, "-c", cpus, sys.executable, "-B", str(TOOLS / "detection.py"),
               job["model"], job["engine"], str(job["graph"]), str(job["dataset"]),
               str(job["output"]), "--size", str(job["size"]), "--threads", str(job["threads"])]
    if job["validate"]:
        reference = job.get("reference_source")
        command += ["--validate", "--reference-source", str(reference)] if reference else [
            "--validate", "--reference-cache", str(job["reference_cache"])]
        if job.get("reference_inputs"):
            command += ["--reference-inputs", str(job["reference_inputs"])]
    else:
        command += ["--limit", "24"]
    if job.get("artifact"):
        command += ["--artifact", str(job["artifact"])]
    start = perf_counter_ns()
    timeout = 3600 if job["validate"] and job["model"] == "yolox" else 1800
    completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               universal_newlines=True, timeout=timeout)
    elapsed = perf_counter_ns() - start
    (job["log"]).write_text(completed.stdout + "\n" + completed.stderr, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError("Detection worker exited with {}".format(completed.returncode))
    return {"wall_ns": elapsed}


def measured(job, _):
    if job["output"].exists():
        n = len(list(job["output"].parent.glob(job["output"].name + ".rejected-*"))) + 1
        job["output"].replace(job["output"].with_name(job["output"].name + ".rejected-{}".format(n)))
    return execute(job)


def retained_qualification(job):
    output = job["output"]
    manifest = job["dataset"] / "manifest.json"
    marker = output / "complete.json"
    if marker.is_file():
        complete = json.loads(marker.read_text(encoding="utf-8"))
        matching = dict(kind="output-validation", model=job["model"], size=job["size"],
                        engine=job["engine"], threads=job["threads"], graph_sha256=sha(job["graph"]),
                        dataset_manifest_sha256=sha(manifest))
        count = len(json.loads(manifest.read_text(encoding="utf-8"))["images"])
        if (all(complete.get(key) == value for key, value in matching.items())
                and complete.get("count") == count and complete.get("reference_max_difference") is not None
                and (output / "detections.json").is_file() and (output / "latency.csv").is_file()):
            return True
    if output.exists():
        number = len(list(output.parent.glob(output.name + ".incomplete-*"))) + 1
        output.rename(output.with_name(f"{output.name}.incomplete-{number}"))
        log = job["log"]
        if log.is_file():
            log.rename(log.with_name(f"{log.stem}.incomplete-{number}{log.suffix}"))
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", choices=("pi3", "pi4", "nano", "orin"))
    p.add_argument("assets", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--resume-qualification", action="store_true")
    p.add_argument("--models", nargs="+", choices=("yunet", "yolox"),
                   help="Limit the standard CPU lane to selected models")
    artifacts_arg = p.add_mutually_exclusive_group()
    artifacts_arg.add_argument("--ncnn-yolox", type=Path, help="Test NCNN alongside three matched CPU paths")
    artifacts_arg.add_argument("--tensorrt-yolox", type=Path, help="Test native TensorRT with the common YOLOX pipeline")
    p.add_argument("--reference-source", type=Path)
    p.add_argument("--reference-inputs", type=Path)
    args = p.parse_args()
    reviewer = args.ncnn_yolox or args.tensorrt_yolox
    if reviewer and not args.reference_source:
        p.error("Matched YOLOX runs require --reference-source with the qualified outputs")
    if args.tensorrt_yolox and args.board in ("pi3", "pi4"):
        p.error("The native TensorRT lane requires a Jetson")
    if reviewer and args.models:
        p.error("The NCNN and TensorRT lanes already fix the model to YOLOX")
    if args.resume_qualification and any(args.out.glob("block-*")):
        p.error("Qualification may only resume before timing starts")
    args.out.mkdir(parents=True, exist_ok=args.resume_qualification)
    guard = import_module(dict(pi3="rpi_timing_health", pi4="rpi_timing_health", nano="jetson_timing_health",
                               orin="orin_timing_health")[args.board])
    jobs = []
    qualification = []
    configs = (("yolox", "coco", 640),) if reviewer else CONFIGS
    if args.models:
        configs = tuple(config for config in configs if config[0] in args.models)
    engines = ("tensorrt",) if args.tensorrt_yolox else ENGINES + ("ncnn",) if args.ncnn_yolox else ENGINES
    allocations = (4,) if reviewer else THREADS
    for model, dataset, size in configs:
        for engine in engines:
            for threads in allocations:
                name = "{}-{}-{}-{}t".format(model, size, engine, threads)
                output = args.out / "qualification" / name
                output.parent.mkdir(exist_ok=True)
                job = dict(model=model, engine=engine, threads=threads, size=size,
                           graph=args.assets / "models" / (model + ".onnx"),
                           dataset=args.assets / "datasets" / dataset, validate=True,
                           output=output, log=output.with_suffix(".log"), reference_cache=args.out / "reference-cache",
                           reference_source=args.reference_source,
                           reference_inputs=args.reference_inputs,
                           artifact={"ncnn": args.ncnn_yolox, "tensorrt": args.tensorrt_yolox}.get(engine))
                try:
                    if not (args.resume_qualification and retained_qualification(job)):
                        execute(job)
                    jobs.append((name, job))
                    qualification.append(dict(name=name, passed=True))
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    qualification.append(dict(name=name, passed=False, reason=str(error)))
                print(qualification[-1], flush=True)
    (args.out / "qualification.json").write_text(json.dumps(qualification, indent=2), encoding="utf-8")
    if not jobs:
        raise RuntimeError("No detector path passed qualification")
    guard.settle()
    rng = random.Random(args.seed)
    accepted = []
    excluded = set()
    with (args.out / "attempts.jsonl").open("w", encoding="utf-8") as log:
        for block in range(1, 5):
            order = jobs.copy()
            rng.shuffle(order)
            block_dir = args.out / "block-{}".format(block)
            block_dir.mkdir()
            for name, template in order:
                if name in excluded:
                    continue
                output = block_dir / name
                job = dict(template, validate=False, output=output, log=output.with_suffix(".log"))
                info = {k: job[k] for k in ("model", "size", "engine", "threads")}
                info["block"] = block
                try:
                    guard.guarded_call(measured, job, list(range(job["threads"])), log, info)
                except RuntimeError as error:
                    if args.board != "pi3" or not isinstance(error, guard.TimingRejected) or not error.attempted:
                        raise
                    excluded.add(name)
                    print("Excluded {} after exhausting its timing attempts".format(name), flush=True)
                    continue
                accepted.append(dict(info, file=output.relative_to(args.out).as_posix()))
                print("Accepted block {} {}".format(block, name), flush=True)
    def route(row):
        return "{}-{}-{}-{}t".format(row["model"], row["size"], row["engine"], row["threads"])

    if excluded:
        (args.out / "timing-exclusions.json").write_text(json.dumps(sorted(excluded)), encoding="utf-8")
    complete = [row for row in accepted if route(row) not in excluded]
    (args.out / "accepted.json").write_text(json.dumps(complete, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
