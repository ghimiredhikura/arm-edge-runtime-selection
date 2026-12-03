"""Freeze comparable shortlist decisions and score them after fresh held-out timing."""

import argparse
from collections import defaultdict
from functools import cache
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
import random
from statistics import mean, median


BOARDS = ("pi3", "pi4", "nano", "orin")
COMMON = {"onnxruntime", "opencv", "openvino", "mnn", "ncnn"}
LIMITS = (25, 50, 100, 200)
RUN = "selection-budget-v1"
OBSERVATION = "selection-budget-swap-v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def historical(project):
    results = project / "results"
    peers = [read(results / "three-board-v1" / f"{kind}-v1.json") for kind in ("anchors", "public")]
    groups = {board: [p["boards"][board]["timing"] for p in peers] for board in BOARDS[1:]}
    older = read(results / "pi3bplus-v1/verified-results.json")
    expanded = read(results / "pi3bplus-expanded-v1/verified-results.json")
    groups["pi3"] = [older["timing"]] + [rec["timing"] for key, rec in expanded["classifiers"].items()
                                      if not key.startswith(("seven-", "legacy/"))]
    ranks = defaultdict(dict)
    for board, parts in groups.items():
        for part in parts:
            for row in part:
                if row["session"] == "A" and row["threads"] == 4:
                    ranks[board, row["model"]][row["engine"]] = row["median_of_block_medians_ms"]
    return ranks


def measurements(folder, phase):
    path = folder / f"{phase}.json"
    recorded = read(path)
    by_case = defaultdict(list)
    def identity(row):
        return (row["model"], row["engine"], row["block"], row["position"])

    attempts = [json.loads(line) for line in (folder / f"{phase}-attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    accepted = [identity(row) for row in attempts if row["accepted"]]
    expected = [identity(row) for row in recorded["rows"]]
    if sorted(accepted) != sorted(expected) or len(expected) != len(set(expected)):
        raise ValueError(f"Missing guarded evidence in {path}")
    for row in recorded["rows"]:
        if len(row["times"]) != recorded["samples"] or any(x <= 0 for x in row["times"]):
            raise ValueError(f"Invalid latency stream in {path}")
        if recorded.get("swap_policy") == "record-only" and (
                set(row.get("swap_pages", {})) != {"pswpin", "pswpout"} or
                any(x < 0 for x in row["swap_pages"].values())):
            raise ValueError(f"Swap activity is missing or invalid in {path}")
        by_case[row["model"], row["engine"]].append(row)
    values = defaultdict(dict)
    planned = {tuple(case) for case in recorded["cases"]}
    incomplete = {tuple(case) for case in recorded["incomplete"]}
    if not incomplete <= planned or not set(by_case) <= planned:
        raise ValueError(f"Unexpected path in {path}")
    for model, engine in sorted(planned - incomplete):
        rows = by_case[model, engine]
        if sorted(r["block"] for r in rows) != list(range(1, recorded["blocks"] + 1)):
            raise ValueError(f"Missing complete blocks for {model}, {engine} in {path}")
        medians = [median(r["times"]) / 1e6 for r in rows]
        values[model][engine] = dict(median_ms=median(medians), block_medians_ms=medians,
                                     worker_s=sum(r["worker_wall_ns"] for r in rows) / 1e9,
                                     workers_with_swap=sum(any(r.get("swap_pages", {}).values()) for r in rows))
    return values


def ranking(durations):
    return sorted(durations, key=lambda e: (durations[e], e))


def generic_order(history, board, model, candidates):
    prior = defaultdict(list)
    for (b, m), timings in history.items():
        if b == board or m == model or len(timings) < 2:
            continue
        for index, engine in enumerate(ranking(timings)):
            prior[engine].append(index / (len(timings) - 1))
    return sorted(candidates, key=lambda e: (mean(prior[e]) if prior[e] else 1.0, e))


def choice(order, full, cap=math.inf, short=(), screened=None):
    spent, completed = 0., []
    for engine in short:
        cost = screened[engine]["worker_s"]
        if spent + cost > cap + 1e-9:
            spent = cap
            break
        completed.append(engine)
        spent += cost
    if short:
        best_short = min(completed, key=lambda e: (screened[e]["median_ms"], e), default=None)
        order = [best_short] if best_short else []
    profiled = []
    for engine in order:
        cost = full[engine]["worker_s"]
        if spent + cost > cap + 1e-9:
            spent = cap
            break
        profiled.append(engine)
        spent += cost
    selected = min(profiled, key=lambda e: (full[e]["median_ms"], e), default=None)
    if selected is None and short:
        selected = best_short
    return dict(selected=selected, worker_s=spent, full_probes=profiled, short_probes=completed)


def freeze(project, evidence):
    history = historical(project)
    profiles = {b: measurements(evidence / b, "A") for b in BOARDS}
    screens = {b: measurements(evidence / b, "screen") for b in BOARDS}
    cases = []
    for target, models in profiles.items():
        for model in read(evidence / target / "inputs.json")["models"]:
            full = models.get(model, {})
            eligible = set(full)
            generic = generic_order(history, target, model, eligible)
            for source in BOARDS:
                if source == target:
                    continue
                historic = history[source, model]
                order = [e for e in ranking(historic) if e in eligible and e in COMMON]
                if len(order) < 2:
                    cases.append(dict(source=source, target=target, model=model, skipped="fewer than two shared candidates"))
                    continue
                unranked = [e for e in generic if e not in order]
                mixed = [order[0], unranked[0]] if unranked else order[:2]
                short = [e for e in sorted(eligible) if e in screens[target][model]]
                random.Random(29881).shuffle(short)
                budget = sum(full[e]["worker_s"] for e in order[:2])
                variants = {}
                for name, cap in (("two_slots", math.inf), ("equal_worker_time", budget)):
                    policies = {
                        "reuse": dict(selected=order[0], worker_s=0., full_probes=[], short_probes=[]),
                        "source_two": choice(order[:2], full, cap),
                        "generic_two": choice(generic[:2], full, cap),
                        "source_and_unranked": choice(mixed, full, cap),
                        "screen": choice([], full, cap, short, screens[target][model]),
                    }
                    variants[name] = policies
                cases.append(dict(source=source, target=target, model=model, source_order=order,
                                  target_candidates=sorted(eligible), worker_budget_s=budget,
                                  unranked_candidate=unranked[0] if unranked else None, choices=variants))
    write(evidence / "frozen-plan.json",
          dict(profile_sha256={b: digest(evidence / b / "A.json") for b in BOARDS}, cases=cases))


def score(evidence, output):
    frozen = read(evidence / "frozen-plan.json")
    heldout = {b: measurements(evidence / b, "B") for b in BOARDS}
    groups = defaultdict(list)
    complete_groups = defaultdict(list)
    for b, expected in frozen["profile_sha256"].items():
        if digest(evidence / b / "A.json") != expected:
            raise ValueError(f"The frozen Session A changed on {b}")
    records = []
    for case in frozen["cases"]:
        if "skipped" in case:
            records.append(case)
            continue
        full = heldout[case["target"]].get(case["model"], {})
        pool = {e: full[e] for e in case["target_candidates"] if e in full}
        shared = {e: pool[e] for e in case["source_order"] if e in pool}
        if not pool or not shared:
            records.append(dict(case, skipped="incomplete held-out pool"))
            continue
        optimum = min(entry["median_ms"] for entry in pool.values())
        shared_best = min(entry["median_ms"] for entry in shared.values())
        feasible = {d: any(sum(v <= d for v in entry["block_medians_ms"]) >= 3
                          for entry in pool.values()) for d in LIMITS}
        heldout_scores = {}
        for regime, policies in case["choices"].items():
            metrics = {}
            for name, policy in policies.items():
                observed = pool.get(policy["selected"])
                result = dict(policy, full_ratio=None, shared_ratio=None,
                              feasible_deadlines=feasible, deadline_hits={d: False for d in LIMITS})
                if observed:
                    result.update(full_ratio=observed["median_ms"] / optimum,
                                  shared_ratio=observed["median_ms"] / shared_best,
                                  deadline_hits={d: sum(v <= d for v in observed["block_medians_ms"]) >= 3
                                                 for d in LIMITS})
                metrics[name] = result
                groups[regime, name].append(result)
                if set(pool) == set(case["target_candidates"]):
                    complete_groups[regime, name].append(result)
            heldout_scores[regime] = metrics
        records.append(dict(case, heldout=heldout_scores, full_target_winner=min(pool, key=lambda e: pool[e]["median_ms"]),
                            missing_heldout=sorted(set(case["target_candidates"]) - pool.keys())))
    summary = summarize(groups)
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, dict(summary=summary, complete_pool_summary=summarize(complete_groups), decisions=records,
                       frozen_plan_sha256=digest(evidence / "frozen-plan.json")))
    print(f"Scored {len(records)} decisions for {evidence.name}.")


def summarize(groups):
    table = defaultdict(dict)
    for (regime, name), rows in groups.items():
        ratios = [r["full_ratio"] for r in rows if r["full_ratio"] is not None]
        table[regime][name] = dict(
            decisions=len(rows), observed=len(ratios), within_10=sum(r <= 1.1 + 1e-12 for r in ratios),
            median_ratio=median(ratios) if ratios else None, mean_worker_s=mean(r["worker_s"] for r in rows),
            feasible={d: sum(r["feasible_deadlines"][d] for r in rows) for d in LIMITS},
            deadline_hits={d: sum(r["deadline_hits"][d] for r in rows) for d in LIMITS})
    return table


LIMIT = 1.1 + 1e-12
LIVE = "live-shortlist-v1"
POLICY_NAMES = ("source_two", "generic_two", "screen")


def near_best(ratio):
    return ratio is not None and ratio <= LIMIT


def pair_baseline(case, profile, heldout):
    fastest = min(row["median_ms"] for row in heldout.values())
    scores = []
    for order in permutations(case["target_candidates"], 2):
        decision = choice(order, profile, case["worker_budget_s"])
        winner = decision["selected"]
        hit = winner in heldout and heldout[winner]["median_ms"] / fastest <= LIMIT
        scores.append((hit, decision["worker_s"], winner is not None))
    return dict(hit=mean(r[0] for r in scores), seconds=mean(r[1] for r in scores),
                selection=mean(r[2] for r in scores))


def budget_summary(project, run):
    folder = project / "evidence" / run
    result = read(project / "results" / run / "verified-results.json")
    if digest(folder / "frozen-plan.json") != result["frozen_plan_sha256"]:
        raise ValueError(f"The saved choices do not match the scoring plan in {run}")
    cases = [r for r in result["decisions"] if "heldout" in r]
    profiles, references = ({board: measurements(folder / board, session) for board in BOARDS}
                            for session in ("A", "B"))
    screens = {board: measurements(folder / board, "screen") for board in BOARDS}

    @cache
    def screen_order_sensitivity(board, model, cap):
        full = profiles[board][model]
        heldout = references[board][model]
        short = screens[board][model]
        fastest = min(row["median_ms"] for row in heldout.values())
        winners = [choice((), full, cap, order, short)["selected"]
                   for order in permutations(sorted(short.keys() & full.keys()))]
        return dict(
            orders=len(winners),
            selection_rate=mean(winner is not None for winner in winners),
            hit_rate=mean(winner in heldout and heldout[winner]["median_ms"] / fastest <= LIMIT
                          for winner in winners),
        )

    raw = []
    for row in cases:
        if row["missing_heldout"]:
            raise ValueError("The paired analysis requires the complete held-out pool")
        board, model = row["target"], row["model"]
        full = references[board][model]
        random_pair = pair_baseline(row, profiles[board][model], full)
        screen_orders = screen_order_sensitivity(board, model, row["worker_budget_s"])
        leave_one_out = {}
        for block in range(4):
            values = {e: median(v["block_medians_ms"][:block] + v["block_medians_ms"][block+1:])
                      for e, v in full.items()}
            best = min(values.values())
            hits = {}
            for policy, pick in row["choices"]["equal_worker_time"].items():
                winner = pick["selected"]
                hits[policy] = winner in values and near_best(values[winner] / best)
            leave_one_out[str(block + 1)] = hits
        raw.append(dict(source=row["source"], target=board, model=model,
                        random_pair=random_pair, screen_orders=screen_orders, blocks_except=leave_one_out,
                        scores=row["heldout"]["equal_worker_time"]))
    target_rows = defaultdict(list)
    for row in raw:
        target_rows[row["target"], row["model"]].append(row)
    policies = raw[0]["scores"]
    results = {}
    for policy in policies:
        values = [r["scores"][policy] for r in raw]
        results[policy] = dict(
            near_best=sum(near_best(v["full_ratio"]) for v in values),
            all_directions=sum(all(near_best(r["scores"][policy]["full_ratio"]) for r in group)
                               for group in target_rows.values()),
            omit_block=[sum(r["blocks_except"][str(b)][policy] for r in raw)
                        for b in range(1, 5)],
        )
        if policy in ("reuse", "source_two"):
            results[policy]["near_best_shared_scoring"] = sum(
                near_best(v["shared_ratio"]) for v in values)
    screen_hit_rates = [r["screen_orders"]["hit_rate"] for r in raw]
    margin_counts = {}
    for margin in (0.05, 0.10, 0.20):
        limit = 1 + margin + 1e-12
        counts = {}
        for policy in policies:
            ratios = [r["scores"][policy]["full_ratio"] for r in raw]
            counts[policy] = sum(ratio is not None and ratio <= limit for ratio in ratios)
        margin_counts[f"{margin:.2f}"] = counts
    return dict(decisions=len(raw), targets=len(target_rows), policies=results,
                random_pair=dict(expected_hits=sum(r["random_pair"]["hit"] for r in raw),
                                 mean_worker_s=mean(r["random_pair"]["seconds"] for r in raw),
                                 expected_selections=sum(r["random_pair"]["selection"] for r in raw)),
                screen_order_sensitivity=dict(expected_hits=sum(screen_hit_rates),
                                              minimum_hit_rate=min(screen_hit_rates),
                                              maximum_hit_rate=max(screen_hit_rates)),
                near_best_by_margin=margin_counts,
                cases=raw)


def live_summary(project):
    root = project / "evidence" / LIVE
    rows = []
    incomplete = []
    operating_checks = {}

    def identity(row):
        return row["model"], row["engine"], row["repetition"]

    for board in BOARDS:
        folder = root / board
        manifest = read(folder / "inputs.json")
        capture = read(folder / "live.json")
        if (folder / "run.exit").read_text().strip() != "0":
            raise ValueError(f"Unsuccessful live run on {board}")
        if digest(folder / "inputs.json") != capture["manifest_sha256"]:
            raise ValueError(f"Wrong live plan on {board}")
        attempts = [json.loads(line) for line in (folder / "live-attempts.jsonl").read_text().splitlines()]
        accepted = {identity(r): r["result"] for r in attempts if r["accepted"]}
        expected = {(m, p, i) for m in manifest["live"] for p in POLICY_NAMES for i in (1, 2)}
        if (set(accepted) != expected or sum(r["accepted"] for r in attempts) != len(expected)
                or {identity(r) for r in capture["rows"]} != expected
                or len(capture["rows"]) != len(expected)):
            raise ValueError(f"Incomplete guarded live policies on {board}")
        if board == "pi3" and (folder / "restored-max-khz.txt").read_text().strip() != "1400000":
            raise ValueError("Pi 3B+ clock ceiling was not restored")
        heldout = measurements(folder, "C")
        repeat_attempts = [json.loads(line) for line in (folder / "C-attempts.jsonl").read_text().splitlines()]
        repeat_results = {(r["model"], r["engine"], r["block"], r["position"]): r["result"]
                          for r in repeat_attempts if r["accepted"]}
        reference_runs = read(folder / "C.json")
        if (reference_runs["seed"] != manifest["seeds"]["C"]
                or reference_runs["blocks"] != 4 or reference_runs["samples"] != 12):
            raise ValueError(f"Unexpected held-out timing protocol on {board}")
        for row in reference_runs["rows"]:
            observed = repeat_results[row["model"], row["engine"], row["block"], row["position"]]
            if any(row[k] != value for k, value in observed.items()):
                raise ValueError(f"Reported held-out latency differs from the guard evidence on {board}")
        valid_records = [r for r in attempts + repeat_attempts if r["accepted"]]
        temperatures = [r[when]["temperature_millic"] for r in valid_records for when in ("before", "after")]
        operating_checks[board] = dict(accepted_policies=len(accepted),
                                       accepted_workers=sum(r["accepted"] for r in repeat_attempts),
                                       rejected_attempts=len(attempts + repeat_attempts) - len(valid_records),
                                       peak_boundary_temperature_c=max(temperatures) / 1000)
        if manifest.get("swap_policy") == "record-only":
            operating_checks[board]["intervals_with_swap"] = sum(
                any(r["result"]["swap_pages"].values()) for r in valid_records
            )
        for model, plan in manifest["live"].items():
            if set(heldout.get(model, {})) != set(plan["eligible"]):
                incomplete.append([board, model])
        for row in capture["rows"]:
            model, policy, repeat = identity(row)
            policy_run = accepted[model, policy, repeat]
            if any(row[k] != v for k, v in policy_run.items()):
                raise ValueError("Live outcome differs from its guard evidence")
            plan = manifest["live"][model]
            cap = plan["cap_s"] * 10**9
            probes = row["probes"]
            for probe in probes:
                status = probe["status"]
                end = probe["end_ns"]
                if status not in ("completed", "timeout", "late") or not 0 < end <= row["elapsed_ns"]:
                    raise ValueError("Invalid live worker event")
                if status == "completed" and (end > cap or
                        len(probe["times"]) != (3 if probe["short"] else 12) or min(probe["times"]) <= 0):
                    raise ValueError("A late or incomplete worker contributed to the choice")
            scheduled = [p["engine"] for p in probes if policy != "screen" or p["short"]]
            if scheduled != plan[policy][:len(scheduled)]:
                raise ValueError("Live worker order differs from the plan")
            valid = [p for p in probes if p["status"] == "completed"]
            selection = [p for p in valid if not p["short"]] or valid
            winner = min(selection, key=lambda p: (median(p["times"]), p["engine"]), default=None)
            if row["selected"] != (winner["engine"] if winner else None):
                raise ValueError("Live choice differs from the valid workers")
            if [board, model] in incomplete:
                continue
            full = heldout[model]
            best = min(v["median_ms"] for v in full.values())
            ratio = full[row["selected"]]["median_ms"] / best if row["selected"] else None
            last_two = {e: median(v["block_medians_ms"][2:]) for e, v in full.items()}
            late_ratio = last_two[row["selected"]] / min(last_two.values()) if row["selected"] else None
            rows.append(dict(board=board, model=model, policy=policy, repeat=repeat, cap_s=plan["cap_s"],
                             choice=row["selected"], ratio=ratio, elapsed_s=row["elapsed_ns"] / 1e9,
                             ratio_last_two_blocks=late_ratio,
                             best_engine=min(full, key=lambda e: full[e]["median_ms"]),
                             cutoff=any(p["status"] != "completed" for p in probes)))
    targets = {(r["board"], r["model"]) for r in rows}
    summary = {}
    for policy in POLICY_NAMES:
        values = [r for r in rows if r["policy"] == policy]
        by_target = defaultdict(list)
        for row in values:
            by_target[row["board"], row["model"]].append(near_best(row["ratio"]))
        summary[policy] = dict(
            launches=len(values),
            selected=sum(r["choice"] is not None for r in values),
            near_best=sum(near_best(r["ratio"]) for r in values),
            both=sum(all(hits) for hits in by_target.values()),
            mean_wall_s=mean(r["elapsed_s"] for r in values),
            any_cutoff=sum(r["cutoff"] for r in values),
            longest_overrun_s=max(max(0, r["elapsed_s"] - r["cap_s"]) for r in values),
        )
    return dict(targets=len(targets), incomplete_targets=incomplete, policies=summary,
                operating_checks=operating_checks, rows=rows)


def queue_summary(project):
    """Estimate burst queueing from the matched steady per-request processing times."""
    root = project / "evidence" / RUN
    stages = ("decode_ns", "preprocess_ns", "inference_ns", "postprocess_ns")
    rows = []
    for board in ("pi4", "orin"):
        lanes = ("service-cpu", "service-gpu") if board == "orin" else ("service-cpu",)
        for lane in lanes:
            for session in ("first", "repeat"):
                for steady in sorted((root / board / lane / session).glob("*-steady")):
                    engine = steady.name.removesuffix("-steady")
                    burst = steady.with_name(f"{engine}-burst")
                    baseline, observed = (read(p / "requests.json") for p in (steady, burst))
                    images = [r["image_id"] for r in baseline]
                    if (len(baseline) != 600 or images != [r["image_id"] for r in observed]
                            or not all(r["ok"] for r in baseline + observed)):
                        raise ValueError(f"Unmatched request streams for {board} {engine} {session}")
                    rate = read(steady / "summary.json")["rate"]
                    if rate != read(burst / "summary.json")["rate"]:
                        raise ValueError("The paired request streams have different offered rates")
                    arrival_ms = [(4*(i//4) + .08*(i % 4))*1000/rate for i in range(len(baseline))]
                    service_ms = [sum(r[key] for key in stages)/1e6 for r in baseline]
                    waiting_ms = [0.]
                    for i in range(1, len(baseline)):
                        gap = arrival_ms[i] - arrival_ms[i-1]
                        waiting_ms.append(max(0., waiting_ms[-1] + service_ms[i-1] - gap))
                    predicted = median(waiting_ms)
                    measured = median(r["queue_ns"]/1e6 for r in observed)
                    rows.append(dict(board=board, engine=engine, session=session,
                                     predicted_median_ms=predicted, measured_median_ms=measured,
                                     absolute_error_ms=abs(predicted-measured)))
    return rows


def audit(project):
    for run in (RUN,OBSERVATION):
        audit=budget_summary(project,run)
        write(project/"results"/run/"reviewer-checks.json",audit)
        print(run,{k:v for k,v in audit.items() if k!="cases"},flush=True)
    queue = queue_summary(project)
    write(project/"results"/RUN/"queue-check.json",queue)
    for session in ("first","repeat"):
        errors = [r["absolute_error_ms"] for r in queue if r["session"]==session and r["engine"]!="tensorrt"]
        print("Queue approximation",session, "median absolute error (ms)",median(errors),
              "maximum (ms)",max(errors),flush=True)
    if all((project/"evidence"/LIVE/b/"C.json").is_file() for b in BOARDS):
        report=live_summary(project)
        folder=project/"results"/LIVE
        folder.mkdir(exist_ok=True)
        write(folder/"verified-results.json",report)
        print(LIVE,{k:v for k,v in report.items() if k!="rows"},flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score", "audit"))
    parser.add_argument("project", type=Path)
    parser.add_argument("--run", choices=(RUN, OBSERVATION), default=RUN)
    args = parser.parse_args()
    if args.action == "audit":
        audit(args.project)
        return
    evidence = args.project / "evidence" / args.run
    if args.action == "freeze":
        if (evidence / "frozen-plan.json").exists():
            raise FileExistsError("The frozen timing choices already exist")
        freeze(args.project, evidence)
    else:
        score(evidence, args.project / "results" / args.run / "verified-results.json")


if __name__ == "__main__":
    main()
