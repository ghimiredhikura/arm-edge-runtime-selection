"""Execute shortlist policies with a live wall-clock cap and time held-out paths."""

from argparse import ArgumentParser
import importlib
from pathlib import Path
import random
from statistics import median
import subprocess
from time import perf_counter_ns

import numpy as np

from benchmark import digest, dump, isolated_call
from selection_budget_measure import CPUS, GUARDS, PROFILES, read, run_profiles, swap_counts, verify


POLICIES = ("source_two", "generic_two", "screen")


def execute(job, cpus):
    swap_before = swap_counts() if job["observe_swap"] else None
    started = perf_counter_ns()
    deadline = started + job["cap_ns"]
    probes = []

    def probe(engine, short):
        remaining = deadline - perf_counter_ns()
        if remaining <= 0:
            return
        config = dict(engine=engine, model_path=job["candidates"][engine], threads=4,
                      input_file=job["input_file"], cpus=cpus,
                      warmup=2 if short else 6, samples=3 if short else 12)
        try:
            result = isolated_call(config, cpus, timeout=remaining / 1e9)
        except subprocess.TimeoutExpired:
            probes.append(dict(engine=engine, short=short, status="timeout",
                               end_ns=perf_counter_ns()-started))
            return
        end = perf_counter_ns() - started
        status = "completed" if end <= job["cap_ns"] else "late"
        probes.append(dict(engine=engine, short=short, status=status, end_ns=end,
                           worker_wall_ns=result["worker_wall_ns"], times=result["times"]))

    def complete():
        return [row for row in probes if row["status"] == "completed"]

    for engine in job["order"]:
        assumed = len(probes)
        probe(engine, job["policy"] == "screen")
        if len(probes) == assumed or probes[-1]["status"] != "completed":
            break
    if job["policy"] == "screen" and complete():
        winner = min(complete(), key=lambda row: (median(row["times"]), row["engine"]))["engine"]
        probe(winner, False)
    valid = complete()
    eligible = [row for row in valid if not row["short"]] or valid
    lowest = min(eligible, key=lambda row: (median(row["times"]), row["engine"]), default=None)
    elapsed = perf_counter_ns() - started
    swap = {k: v-swap_before[k] for k, v in swap_counts().items()} if swap_before is not None else None
    return dict(probes=probes, selected=lowest["engine"] if lowest else None,
                elapsed_ns=elapsed, swap_pages=swap)


def prepare_tensors(path, inputs, seed):
    with np.load(inputs, allow_pickle=False) as data:
        indices = list(range(12))
        random.Random(seed).shuffle(indices)
        np.save(path, data["tensors"][indices, None].copy())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    manifest = read(args.manifest)
    verify(manifest)
    guard = importlib.import_module(GUARDS[manifest["board"]])
    if "start_temperature_millic" in manifest:
        if manifest["board"] not in ("pi3", "pi4") or manifest["start_temperature_millic"] != 55_000:
            raise ValueError("Unexpected operating envelope for the Raspberry Pi comparison")
        guard.MAX_START_MILLIC = manifest["start_temperature_millic"]
    guard.settle()
    profiles = manifest["live"]
    schedule = random.Random(manifest["seeds"]["live"])
    rows = []
    with (args.out / "live-attempts.jsonl").open("x", encoding="utf-8") as attempts:
        for rep in range(1, 3):
            tensors = (args.out / f"live-inputs-{rep}.npy").resolve()
            prepare_tensors(tensors, manifest["inputs"], manifest["seeds"]["live"] + rep)
            order = [(model, policy) for model in profiles for policy in POLICIES]
            schedule.shuffle(order)
            for model, policy in order:
                plan = profiles[model]
                identity = dict(model=model, engine=policy, threads=4, repetition=rep)
                job = dict(policy=policy, order=plan[policy], cap_ns=plan["cap_s"] * 10**9,
                           candidates=manifest["cases"][model], input_file=str(tensors),
                           observe_swap=manifest.get("swap_policy") == "record-only")
                result, _ = guard.guarded_call(execute, job, CPUS, attempts, identity)
                rows.append(dict(identity, **result))
                print(f"{rep} {model} {policy}: {result['selected']}", flush=True)
    dump(args.out / "live.json", dict(manifest_sha256=digest(args.manifest), rows=rows))

    stage = "C"
    PROFILES[stage] = PROFILES["B"]
    reference = (args.out / "heldout-inputs.npy").resolve()
    prepare_tensors(reference, manifest["inputs"], manifest["seeds"][stage])
    cases = [(model, engine) for model, plan in profiles.items() for engine in plan["eligible"]]
    run_profiles(manifest, args.out, {stage: reference}, stage, cases, guard)


if __name__ == "__main__":
    main()

