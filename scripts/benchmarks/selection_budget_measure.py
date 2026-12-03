"""Collect fresh guarded profiles for the runtime-selection budget comparison."""

import argparse
import importlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import subprocess

import numpy as np

from benchmark import digest, dump, isolated_call, telemetry


GUARDS = {"pi3": "rpi_timing_health", "pi4": "rpi_timing_health",
          "nano": "jetson_timing_health", "orin": "orin_timing_health"}
PROFILES = {"screen": (1, 2, 3), "A": (4, 6, 12), "B": (4, 6, 12)}
CPUS = [0, 1, 2, 3]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(plan):
    for name, expected in plan["versions"].items():
        actual = version(name)
        if actual != expected:
            raise ValueError(f"{name} is {actual}, expected {expected}")
    for name, expected in plan["files"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Unexpected asset checksum: {name}")
    if not set(CPUS) <= os.sched_getaffinity(0):
        raise ValueError("The four specified CPU cores are unavailable")
    if plan.get("swap_policy") == "record-only" and (
            plan["board"] != "pi3" or os.environ.get("FGCS_PI_SWAP_GUARD") != "0"):
        raise ValueError("The Pi 3B+ swap observation policy was not enabled")


def swap_counts():
    return {key: int(value) for key, value in
            (line.split() for line in Path("/proc/vmstat").read_text().splitlines())
            if key in ("pswpin", "pswpout")}


def observed_call(job, cpus):
    before = swap_counts()
    result = isolated_call(job, cpus)
    after = swap_counts()
    result["swap_pages"] = {key: after[key] - value for key, value in before.items()}
    return result


def run_profiles(plan, output, arrays, phase, cases, guard):
    blocks, warmup, samples = PROFILES[phase]
    seed = plan["seeds"][phase]
    schedule = random.Random(seed)
    rows, unavailable = [], set()
    call = observed_call if plan.get("swap_policy") == "record-only" else isolated_call
    with (output / f"{phase}-attempts.jsonl").open("x", encoding="utf-8") as attempts:
        for block in range(1, blocks + 1):
            order = list(cases)
            schedule.shuffle(order)
            for position, (model, engine) in enumerate(order, 1):
                if (model, engine) in unavailable:
                    continue
                case = dict(model=model, engine=engine, threads=4, block=block, position=position)
                job = dict(engine=engine, model_path=plan["cases"][model][engine],
                           threads=4, input_file=str(arrays[phase]), warmup=warmup,
                           samples=samples, cpus=CPUS)
                try:
                    result, _ = guard.guarded_call(call, job, CPUS, attempts, case)
                except (RuntimeError, subprocess.SubprocessError) as error:
                    if attempts.tell() == 0:
                        raise
                    print(f"{phase} {model} {engine} excluded: {error}", flush=True)
                    unavailable.add((model, engine))
                    continue
                rows.append(dict(case, **result))
            print(f"{phase} block {block}/{blocks}: {len(rows)} accepted workers", flush=True)
    dump(output / f"{phase}.json", dict(seed=seed, blocks=blocks, warmup=warmup,
                                      samples=samples, cases=cases, rows=rows,
                                      incomplete=sorted(unavailable),
                                      swap_policy=plan.get("swap_policy", "standard")))
    return [path for path in cases if path not in unavailable]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("phase", choices=("profile", "held-out"))
    args = parser.parse_args()
    plan = read(args.plan)
    verify(plan)
    guard = importlib.import_module(GUARDS[plan["board"]])
    args.output.mkdir(parents=True, exist_ok=True)
    stages = ("A", "screen") if args.phase == "profile" else ("B",)
    for phase in stages:
        if (args.output / f"{phase}.json").exists():
            raise FileExistsError(f"Use a new output directory for a repeat of {phase}")
    if args.phase == "held-out":
        frozen = args.output / "frozen-plan.json"
        frozen_plan = read(frozen)
        if digest(args.output / "A.json") != frozen_plan["profile_sha256"][plan["board"]]:
            raise ValueError("The held-out session must use the frozen profile")
        observed = read(args.output / "A.json")
        cases = [tuple(x) for x in observed["cases"] if x not in observed["incomplete"]]
    else:
        cases = [(model, engine) for model, engines in plan["cases"].items() for engine in engines]
    if not cases:
        raise ValueError("No cases remain for timing")
    dump(args.output / f"{args.phase}-environment.json",
         dict(plan_sha256=digest(args.plan), telemetry=telemetry(CPUS)))
    arrays = {phase: (args.output / f"tensor-{phase}.npy").resolve() for phase in stages}
    with np.load(plan["inputs"], allow_pickle=False) as data:
        prepared = data["tensors"]
        for phase, path in arrays.items():
            # A and B use independently shuffled orders of the same benchmark inputs.
            indices = list(range(12))
            random.Random(plan["seeds"][phase]).shuffle(indices)
            np.save(path, prepared[indices, None].copy())
    del prepared
    guard.settle()
    for phase in stages:
        cases = run_profiles(plan, args.output, arrays, phase, cases, guard)


if __name__ == "__main__":
    main()
