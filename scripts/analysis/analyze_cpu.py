"""Reproduce the matched CPU results from accepted board measurements."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations, permutations
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median, quantiles, stdev
from tempfile import TemporaryDirectory

import score_cpu


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def p95(values):
    return quantiles(values, n=20, method="inclusive")[18] if len(values) > 1 else values[0]


def verify(board):
    if any((board / f"{step}.exit").read_text().strip() != "0" for step in ("check", "run")):
        raise ValueError(f"{board.name}: incomplete experiment")
    for phase in ("check", "run") if board.name == "pi3" else ():
        original, tested, restored = ((board / f"pi3-{phase}-{k}-max-khz.txt").read_text().strip()
                                      for k in ("original", "test", "restored"))
        if original != restored or tested != "1000000":
            raise ValueError(f"{board.name}: CPU ceiling was not recorded and restored")
    return reproduce(board)


def reproduce(board):
    source, target = board / "session-A", board / "session-B"
    plan, scores = load(board / "locked-plan.json"), load(board / "scores.json")
    with TemporaryDirectory() as directory:
        frozen, replicate = Path(directory) / "freeze.json", Path(directory) / "scores.json"
        score_cpu.freeze(source, frozen)
        score_cpu.score(frozen, target, replicate)
        if load(frozen) != plan or load(replicate) != scores:
            raise ValueError(f"{board.name}: selection results do not reproduce")
    return plan, scores


def verify_followon(board):
    if (board / "results/public-classification.exit").read_text().strip() != "0":
        raise ValueError(f"{board.name}: incomplete public classification")
    root = board / "results/public-classification"
    for phase, command in (("qualification", "check"), ("session-A", "run"), ("session-B", "run")):
        if load(root / phase / "complete.json")["command"] != command:
            raise ValueError(f"{board.name}: incomplete {phase}")
    return root


def verify_samples(board, qualified, sessions=("A", "B")):
    directory = board / "qualification"
    metadata = load(directory / "environment.json")
    checksum = score_cpu.digest(directory / "qualification.json")
    for letter in sessions:
        environment = load(board / f"session-{letter}/environment.json")
        if environment["qualification_sha256"] != checksum or environment["identity"] != metadata["identity"]:
            raise ValueError(f"{board}: timing does not match the tied qualification")
    points = defaultdict(dict)
    with (directory / "validation.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["model"], row["engine"], int(row["threads"])
            if row["image"] in points[key]:
                raise ValueError(f"{board}: duplicate validation row for {key}")
            points[key][row["image"]] = row
    gate = metadata["identity"]["gate"]
    reference = {}
    for record in qualified:
        if not record["passed"]:
            continue
        name = record["model"], record["engine"], record["threads"]
        samples = points[name]
        if len(samples) != 300:
            raise ValueError(f"{board}: expected 300 labeled inputs for {name}")
        labels = [int(row["label"]) for row in samples.values()]
        expected = [int(row["reference_top1"]) for row in samples.values()]
        predicted = [int(row["predicted_top1"]) for row in samples.values()]
        model_refs = {image: [lab, ref] for image, lab, ref in zip(samples, labels, expected, strict=True)}
        if reference.setdefault(name[0], model_refs) != model_refs:
            raise ValueError(f"{board}: candidate reference labels changed for {name[0]}")
        diffs = [float(row["max_abs_logit_diff"]) for row in samples.values()]
        limits = [float(row["diff_limit"]) for row in samples.values()]
        agreed = sum(a == b for a, b in zip(expected, predicted)) / len(samples)
        loss = 100 * (sum(a == b for a, b in zip(labels, expected)) -
                      sum(a == b for a, b in zip(labels, predicted))) / len(samples)
        if (not all(isfinite(d) and 0 <= d <= limit for d, limit in zip(diffs, limits)) or
                agreed < gate["min_top1_agreement"] or loss > gate["max_accuracy_drop_pp"] or
                agreed != record["top1_agreement"] or max(diffs) != record["max_abs_logit_diff"]):
            raise ValueError(f"{board}: raw admission rows do not support the passing result for {name}")
    return reference


def metrics(board, excluded=()):
    qualified = load(board / "qualification/qualification.json")
    eligible = {(s["model"], s["engine"], s["threads"]) for s in qualified if s["passed"]}
    eligible.difference_update(excluded)
    records = []
    for letter in ("A", "B"):
        schedule = load(board / f"session-{letter}/schedule.json")
        by_route = defaultdict(list)
        with (board / f"session-{letter}/worker-attempts.jsonl").open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        for row in rows:
            if row["accepted"]:
                by_route[row["model"], row["engine"], row["threads"]].append(row["result"])
        if by_route.keys() != eligible or len(schedule) != sum(map(len, by_route.values())):
            raise ValueError(f"{board.name}: timing and qualification coverage differ")
        for (model, engine, threads), calls in sorted(by_route.items()):
            blocks = [median(r["times"]) / 1e6 for r in calls]
            times = [t / 1e6 for r in calls for t in r["times"]]
            if len(blocks) != 4 or len(times) != 48:
                raise ValueError("An accepted configuration has incomplete repeated timing")
            records.append({
                "session": letter, "model": model, "engine": engine, "threads": threads,
                "median_of_block_medians_ms": median(blocks), "p95_over_calls_ms": p95(times),
                "mean_ms": mean(times), "serial_inference_fps": 1000 / mean(times),
                "block_cv_pct": 100 * stdev(blocks) / mean(blocks),
                "median_peak_worker_rss_mib": median(r["peak_rss_kib"] for r in calls) / 1024,
                "median_model_setup_ms": median(r["setup_ns"] for r in calls) / 1e6,
            })
    return qualified, records


def transfer(sessions, eligible_models):
    trials = []
    aliases = {"opencv": "opencv-python-headless", "mnn": "MNN", "paddle_lite": "paddlelite",
               "litert": "ai-edge-litert", "pytorch": "torch"}
    for source, target in permutations(sorted(sessions), 2):
        source_a, source_env, *_ = sessions[source][0]
        target_a, target_env, _, target_blocks, costs, _ = sessions[target][0]
        target_b = sessions[target][1][3]
        si, ti = source_env["identity"], target_env["identity"]
        if any(si.get(key) != ti.get(key) for key in ("inputs", "models", "converted_models", "engine_models", "gate")):
            raise ValueError(f"Mismatched paired comparison artifacts for {source} and {target}")
        sv, tv = si["versions"], ti["versions"]
        for model, threads in sorted(source_a.keys() & target_a.keys()):
            if (*sorted((source, target)), model) not in eligible_models:
                continue
            ref, dst = source_a[model, threads], target_a[model, threads]
            shared = {engine for engine in ref.keys() & dst.keys()
                      if sv[aliases.get(engine, engine)] == tv[aliases.get(engine, engine)]}
            if len(shared) < 3:
                continue
            order = sorted(shared, key=lambda engine: (ref[engine], engine))
            fixed = {
                "reuse": dict(tested=[], choice=order[0]),
                "top_two": dict(tested=order[:2], choice=score_cpu.fastest(order[:2], dst)),
                "exhaustive": dict(tested=order, choice=score_cpu.fastest(order, dst)),
            }
            random_two = [dict(tested=pair, choice=score_cpu.fastest(pair, dst))
                          for pair in combinations(order, 2)]
            block_ms = {engine: target_blocks[model, engine, threads] for engine in order}
            adaptive = {}
            for limit in score_cpu.DEADLINES:
                stop = next((i for i, engine in enumerate(order, 1)
                             if sum(x <= limit for x in block_ms[engine]) >= score_cpu.REQUIRED), None)
                adaptive[str(limit)] = dict(tested=order[:stop],
                                            choice=order[stop - 1] if stop else score_cpu.fastest(order, dst))
            trial = dict(source_board=source, target_board=target, model=model, threads=threads,
                         source_order=order, fixed=fixed, random_two=random_two, adaptive=adaptive,
                         target_a_blocks_ms=block_ms)
            target_costs = {engine: costs[model, engine, threads] for engine in order}
            independent = {engine: target_b[model, engine, threads] for engine in order}
            trial["scores"] = [score_cpu.score_case(trial, independent, target_costs, deadline)
                               for deadline in score_cpu.DEADLINES]
            trials.append(trial)
    return dict(trials=trials, summary=score_cpu.summary(trials))


def tables(root, followon=False):
    results = {}
    sessions = {}
    references = {}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        if followon:
            stage = folder / "results/public-classification.exit"
            if not stage.is_file() or stage.read_text().strip() != "0":
                continue
            run = verify_followon(folder)
            plan, scores = reproduce(run)
        else:
            if not (folder / "scores.json").is_file():
                continue
            run = folder
            plan, scores = verify(run)
        qualified, timing = metrics(run)
        references[folder.name] = verify_samples(run, qualified)
        sessions[folder.name] = tuple(score_cpu.summarize_session(run / f"session-{letter}", letter)
                                      for letter in ("A", "B"))
        results[folder.name] = {"environment": plan["session_a"], "qualification": qualified,
                                "timing": timing, "selection": scores}
    if not results:
        raise ValueError("No complete board runs to analyze")
    measured = [set((r["model"], r["engine"], r["threads"]) for r in board["timing"]) for board in results.values()]
    common = sorted(set.intersection(*measured))
    agreement = []
    for source, target in combinations(sorted(references), 2):
        left, right = references[source], references[target]
        for model in sorted(left.keys() & right.keys()):
            first, second = left[model], right[model]
            if first.keys() != second.keys() or any(first[key][0] != second[key][0] for key in first):
                raise ValueError(f"{source} and {target} do not share labels for {model}")
            agreement.append(dict(boards=[source, target], model=model, inputs=len(first),
                                  matches=sum(first[key][1] == second[key][1] for key in first)))
    eligible = {(*row["boards"], row["model"]) for row in agreement if row["matches"] / row["inputs"] >= .99}
    return {"boards": results, "shared_model_runtime_threads": common,
            "board_reference_agreement": agreement, "cross_board_selection": transfer(sessions, eligible)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--followon", action="store_true", help="Analyze the public classifier suite")
    args = parser.parse_args()
    data = tables(args.evidence, followon=args.followon)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for key, board in data["boards"].items():
        print(f"{key}: {len(board['timing']) // 2} qualified paths and two verified sessions")


if __name__ == "__main__":
    main()
