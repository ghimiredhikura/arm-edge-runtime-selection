"""Combine labeled detection quality and guarded application timing blocks."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median, quantiles
import subprocess
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def analyze(board, assets):
    complete = load(board / "accepted.json")
    accepted = defaultdict(list)
    for path in complete:
        accepted[path["model"], path["size"], path["engine"], path["threads"]].append(path)
    qualification = load(board / "qualification.json")
    declared = {record["name"] for record in qualification if record["passed"]}
    exclusions = board / "timing-exclusions.json"
    excluded = set(load(exclusions)) if exclusions.is_file() else set()
    if not excluded <= declared:
        raise ValueError(f"{board}: timing exclusions disagree with qualification")
    declared -= excluded
    measured = {f"{model}-{size}-{engine}-{threads}t" for model, size, engine, threads in accepted}
    if declared != measured:
        raise ValueError(f"{board}: detection timing coverage differs from qualification")
    with (board / "attempts.jsonl").open(encoding="utf-8") as stream:
        attempts = [json.loads(line) for line in stream]
    accepted_keys = ("model", "size", "engine", "threads", "block")
    for name in excluded:
        from rpi_timing_health import exhausted_worker
        route_attempts = [row for row in attempts if name == "{model}-{size}-{engine}-{threads}t".format(**row)]
        if not exhausted_worker(route_attempts, accepted_keys):
            raise ValueError(f"{board}: no exhausted timing attempt record for {name}")
    interval_keys = [tuple(row[k] for k in accepted_keys) for row in attempts
                     if row["accepted"] and "{model}-{size}-{engine}-{threads}t".format(**row) not in excluded]
    if sorted(interval_keys) != sorted(tuple(row[k] for k in accepted_keys) for row in complete):
        raise ValueError(f"{board}: detector timing positions differ from guarded worker records")
    reports = []
    for (model, size, engine, threads), rows in sorted(accepted.items()):
        name = f"{model}-{size}-{engine}-{threads}t"
        source = board / "qualification" / name
        dataset = assets / "datasets" / ("wider" if model == "yunet" else "coco")
        if sorted(row["block"] for row in rows) != [1, 2, 3, 4]:
            raise ValueError(f"{board}: incomplete timing blocks for {name}")
        subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("score_detection.py")),
                        str(dataset), str(source)], check=True, capture_output=True, text=True)
        accuracy = load(source / "analysis.json")
        validated = load(source / "complete.json")
        if validated["kind"] != "output-validation" or validated["reference_max_difference"] is None:
            raise ValueError(f"{source}: detector output qualification is missing")
        recordings, peak_rss = [], []
        for row in rows:
            folder = board / row["file"]
            spec = load(folder / "complete.json")
            timings = csv_rows(folder / "latency.csv")
            if spec["kind"] != "timing" or len(timings) != 24 or spec["peak_rss_kib"] is None:
                raise ValueError(f"{folder}: invalid timing stream")
            if any(spec[k] != validated[k] for k in ("engine", "model", "size", "threads",
                                                      "graph_sha256", "dataset_manifest_sha256")):
                raise ValueError(f"{folder}: detector timing differs from the qualified setup")
            peak_rss.append(spec["peak_rss_kib"])
            recordings.extend(timings)
        columns = [name for name in recordings[0] if name.endswith("_ns")]
        values = [sum(int(row[k]) for k in columns) / 1e6 for row in recordings]
        reports.append(dict(model=model, size=size, engine=engine, threads=threads,
                            accuracy=accuracy, median_pipeline_ms=median(values),
                            p95_pipeline_ms=quantiles(values, n=20, method="inclusive")[18],
                            mean_pipeline_fps=1000/mean(values),
                            median_peak_rss_mib=median(peak_rss)/1024,
                            mean_stage_ms={k[:-3]: mean(int(r[k]) for r in recordings)/1e6 for k in columns}))
    result = dict(qualification=qualification, report=reports,
                  rejected_attempts=sum(not row["accepted"] for row in attempts))
    if excluded:
        result["timing_exclusions"] = sorted(excluded)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("assets", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    measure = {}
    for board in sorted(args.evidence.iterdir()):
        detections = board / "results/detection"
        if detections.is_dir() and (detections / "accepted.json").exists():
            measure[board.name] = analyze(detections, args.assets)
    if not measure:
        raise ValueError("No completed detection timings were found")
    args.output.write_text(json.dumps(measure, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Analyzed {sum(len(r['report']) for r in measure.values())} detector paths")


if __name__ == "__main__":
    main()
