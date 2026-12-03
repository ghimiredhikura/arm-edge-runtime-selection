"""Freeze target-testing policies using Session A and score them in Session B."""

import argparse
import csv
import json
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import mean, median, quantiles

from selection import fastest, load, save, session

DEADLINES = (25, 50, 100, 200)
REQUIRED = 3
ANCHORS = ("mobilenet_v2", "resnet18", "mobilenet_v3_small", "repvit_m0_9")
BASELINE = ("onnxruntime", "opencv", "openvino")


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def summarize_session(folder, letter):
    medians, meta, checksum = session(folder, letter)
    by_path = defaultdict(lambda: defaultdict(list))
    clocks = defaultdict(int)
    samples = defaultdict(list)
    rng = Random(meta["seed"])
    cases = sorted((model, engine, threads) for (model, threads), engines in medians.items() for engine in engines)
    expected = {}
    for block in range(1, 1 + meta["blocks"]):
        order = cases.copy()
        rng.shuffle(order)
        expected.update({(block, pos): case for pos, case in enumerate(order, 1)})
    with (folder / "timings.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            block, position, threads = (int(row[key]) for key in ("block", "position", "threads"))
            key = (row["model"], row["engine"], threads)
            if expected[block, position] != key:
                raise ValueError("Timed calls are not in the frozen block order")
            ns = int(row["latency_ns"])
            by_path[key][block].append(ns / 1e6)
            samples[block, position].append(ns)
    with (folder / "worker-attempts.jsonl").open() as stream:
        attempts = [json.loads(line) for line in stream]
    verified = {}
    for row in attempts:
        if row["accepted"]:
            pos = row["block"], row["position"]
            path = row["model"], row["engine"], row["threads"]
            wall_ns = row["result"]["worker_wall_ns"]
            if pos in verified or expected[pos] != path or row["result"]["times"] != samples[pos] or wall_ns <= 0:
                raise ValueError("Accepted worker and timing rows disagree")
            verified[pos] = row
            clocks[path] += wall_ns
    if verified.keys() != expected.keys():
        raise ValueError("A timing position lacks an accepted worker")
    blocks = {key: [median(rows) for _, rows in sorted(items.items())] for key, items in by_path.items()}
    return medians, meta, checksum, blocks, clocks, len(attempts) - len(verified)


def freeze(folder, output):
    times, meta, digest_a, blocks, clocks, rejected = summarize_session(folder, "A")
    models = sorted(meta["identity"]["models"])
    trials, skipped = [], []
    eligible = meta["identity"]["engines"]
    for mode, engines in (("all-qualified", eligible), ("three-runtime-sensitivity", BASELINE)):
        for kind, source, target in [
            ("model", (anchor, 4), (model, 4)) for anchor in ANCHORS if anchor in models for model in models if model != anchor
        ] + [("threads", (model, 1), (model, 4)) for model in models]:
            original = times.get(source, {})
            local = times.get(target, {})
            shared = set(engines) & original.keys() & local.keys()
            if len(shared) < 3 or (mode == "three-runtime-sensitivity" and shared != set(engines)):
                skipped.append(dict(mode=mode, change=kind, source=source, target=target, shared=sorted(shared)))
                continue
            order = sorted(shared, key=lambda engine: (original[engine], engine))
            fixed = {
                "reuse": {"tested": [], "choice": order[0]},
                "top_two": {"tested": order[:2], "choice": fastest(order[:2], local)},
                "exhaustive": {"tested": order, "choice": fastest(order, local)},
            }
            random_two = [{"tested": pair, "choice": fastest(pair, local)} for pair in combinations(order, 2)]
            adaptive = {}
            latencies = {engine: blocks[target[0], engine, target[1]] for engine in order}
            for limit in DEADLINES:
                tested = []
                for engine in order:
                    tested.append(engine)
                    if sum(value <= limit for value in latencies[engine]) >= REQUIRED:
                        break
                choice = tested[-1] if sum(v <= limit for v in latencies[tested[-1]]) >= REQUIRED else fastest(tested, local)
                adaptive[str(limit)] = {"tested": tested, "choice": choice}
            trials.append(dict(mode=mode, change=kind, source=source, target=target, source_order=order,
                               target_a_ms={e: local[e] for e in order}, target_a_blocks_ms=latencies,
                               fixed=fixed, random_two=random_two, adaptive=adaptive,
                               worker_cost_ns={e: clocks[target[0], e, target[1]] for e in order}))
    if not trials:
        raise ValueError("No deployment changes have a complete qualified candidate set")
    save(output, dict(deadlines=list(DEADLINES), minimum_blocks=REQUIRED, session_a=meta, session_a_sha256=digest_a,
                      rejected_a=rejected, trials=trials, skipped=skipped))
    print(f"Locked {len(trials)} protocol comparisons from A", flush=True)


def score_case(trial, independently, costs, deadline):
    best = min(median(blocks) for blocks in independently.values())
    meets = {engine: sum(x <= deadline for x in sequence) >= REQUIRED for engine, sequence in independently.items()}

    def score(policy):
        engine = policy["choice"]
        return dict(tested=len(policy["tested"]), worker_seconds=sum(costs[key] for key in policy["tested"]) / 1e9,
                    choice=engine, deadline_met=int(meets[engine]),
                    ratio=median(independently[engine]) / best)

    policies = {label: score(policy) for label, policy in trial["fixed"].items()}
    policies["adaptive"] = score(trial["adaptive"][str(deadline)])
    random_rows = [score(policy) for policy in trial["random_two"]]
    policies["random_two"] = {metric: mean(row[metric] for row in random_rows)
                              for metric in ("tested", "worker_seconds", "deadline_met", "ratio")}
    return {"deadline_ms": deadline, "any_runtime_met_deadline": any(meets.values()), "policies": policies}


def summary(trials):
    tables = {}
    if not trials:
        return tables
    for limit in DEADLINES:
        rows = [test for trial in trials for test in trial["scores"] if test["deadline_ms"] == limit]
        policies = {}
        for label in rows[0]["policies"]:
            values = [row["policies"][label] for row in rows]
            ratios = [row["ratio"] for row in values]
            policies[label] = dict(hits=sum(row["deadline_met"] for row in values),
                                   mean_tests=mean(row["tested"] for row in values),
                                   mean_worker_s=mean(row["worker_seconds"] for row in values),
                                   median_ratio=median(ratios),
                                   p90_ratio=quantiles(ratios, n=10, method="inclusive")[-1] if len(ratios) > 1 else ratios[0],
                                   worst_ratio=max(ratios))
        tables[str(limit)] = dict(decisions=len(rows), feasible=sum(t["any_runtime_met_deadline"] for t in rows),
                                 policies=policies)
    return tables


def score(plan_path, folder, output):
    plan = load(plan_path)
    times, meta, digest_b, blocks, clocks, rejected = summarize_session(folder, "B")
    previous = plan["session_a"]
    if (plan["deadlines"] != list(DEADLINES) or plan["minimum_blocks"] != REQUIRED
            or plan["session_a_sha256"] == digest_b or previous["seed"] == meta["seed"]
            or previous["utc"] >= meta["utc"] or any(previous[key] != meta[key] for key in
                                                   ("identity", "qualification_sha256", "cpu_governors", "setup",
                                                    "blocks", "samples", "warmup"))
            or previous.get("cpu_max_khz") != meta.get("cpu_max_khz")):
        raise ValueError("Session B must follow Session A with the same qualified setup and a different seed")
    for trial in plan["trials"]:
        model, threads = trial["target"]
        independent = {engine: blocks[model, engine, threads] for engine in trial["source_order"]}
        trial["target_b_blocks_ms"] = independent
        trial["scores"] = [score_case(trial, independent, trial["worker_cost_ns"], limit) for limit in DEADLINES]
    groups = {mode: [row for row in plan["trials"] if row["mode"] == mode]
              for mode in ("all-qualified", "three-runtime-sensitivity")}
    save(output, dict(trials=plan["trials"], skipped=plan["skipped"],
                      summary={key: summary(rows) for key, rows in groups.items()},
                      rejected_a=plan["rejected_a"], rejected_b=rejected, session_b_sha256=digest_b))
    print(f"Scored {len(plan['trials'])} frozen choices with independent Session B", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score"))
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    {"freeze": freeze, "score": score}[args.action](*args.paths)


if __name__ == "__main__":
    main()
