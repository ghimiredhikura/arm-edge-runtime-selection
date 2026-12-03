"""Complete two guarded timing sessions without repeatedly unstable paths."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from rpi_timing_health import MAX_ATTEMPTS, exhausted_worker


def exhausted_attempts(attempt_file):
    if not attempt_file.is_file():
        return []
    rows = [json.loads(line) for line in attempt_file.read_text(encoding="utf-8").splitlines()]
    return exhausted_worker(rows, ("model", "engine", "threads", "block", "position"))


def exhausted(attempt_file):
    last = exhausted_attempts(attempt_file)
    if last:
        return ":".join(str(last[-1][key]) for key in ("model", "engine", "threads"))


def archive_session(folder):
    n = 1
    while folder.with_name(f"{folder.name}.kept-{n:02}").exists():
        n += 1
    folder.rename(folder.with_name(f"{folder.name}.kept-{n:02}"))


def collect(args, benchmark_args):
    qualified = json.loads((args.work / "qualification/qualification.json").read_text(encoding="utf-8"))
    limit = 2 if {r["model"] for r in qualified} == {"convnext_tiny"} else MAX_ATTEMPTS
    env = dict(os.environ, FGCS_PI_TIMING_ATTEMPTS=str(limit))
    eligible = {f'{r["model"]}:{r["engine"]}:{r["threads"]}' for r in qualified if r["passed"]}
    exclusions = {exhausted(path) for path in args.work.glob("session-*.kept-*/worker-attempts.jsonl")}
    exclusions &= eligible
    # Retain any unfinished timing from the first attempt. Qualification can be reused
    # because benchmark.py checks the exact input, runtime, and artifact identity again.
    for letter in ("A", "B"):
        folder = args.work / f"session-{letter}"
        if folder.exists():
            failed = exhausted(folder / "worker-attempts.jsonl")
            if failed in eligible:
                exclusions.add(failed)
            archive_session(folder)
    while eligible - exclusions:
        for letter, seed in zip(("A", "B"), (args.seed_a, args.seed_b), strict=True):
            folder = args.work / f"session-{letter}"
            command = [sys.executable, "-B", "-u", str(Path(__file__).with_name("benchmark.py")),
                       "run", str(args.models), str(args.inputs), str(folder),
                       "--preflight", str(args.work / "qualification"),
                       "--session", letter, "--seed", seed,
                       "--blocks", "4", "--warmup", "6", "--samples", "12", "--guard-pi-timing",
                       *benchmark_args]
            for case in sorted(exclusions):
                command.extend(("--exclude-pi-path", case))
            print(f"Session {letter}: {len(eligible - exclusions)} paths", flush=True)
            result = subprocess.run(command, env=env)
            if result.returncode == 0:
                continue
            failed = exhausted(folder / "worker-attempts.jsonl")
            if failed not in eligible - exclusions:
                return result.returncode
            exclusions.add(failed)
            print(f"Excluded {failed} after {limit} invalid attempts; restart A/B", flush=True)
            for prior in ("A", "B"):
                previous = args.work / f"session-{prior}"
                if previous.exists():
                    archive_session(previous)
            break
        else:
            return 0
    print("No path remains eligible for timing", flush=True)
    return 3


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("seed_a")
    parser.add_argument("seed_b")
    args, forwarded = parser.parse_known_args()
    raise SystemExit(collect(args, forwarded))
