"""Calculate subset detection accuracy with the official COCO evaluation API."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
    metadata = json.loads((args.run / "complete.json").read_text(encoding="utf-8"))
    chosen = sorted(p["id"] for p in manifest["images"])
    with (args.run / "latency.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if metadata["count"] != len(chosen) or sorted(int(r["image_id"]) for r in rows) != chosen:
        p.error("Accuracy scoring requires the complete declared image list")
    target = COCO(str(args.dataset / "ground-truth.json"))
    output = json.loads((args.run / "detections.json").read_text(encoding="utf-8"))
    if output:
        predicted = target.loadRes(output)
        evaluator = COCOeval(target, predicted, "bbox")
        evaluator.params.imgIds = chosen
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        ap, ap50 = map(float, evaluator.stats[:2])
    else:
        ap = ap50 = 0.0
    score = {"dataset": manifest["dataset"], "images": len(chosen), "AP_0.50_0.95": ap, "AP_0.50": ap50,
             "scope": "COCO bbox evaluation on the declared subset"}
    if metadata["kind"] == "timing":
        durations = [sum(int(row[k]) for k in row if k.endswith("_ns")) / 1e6 for row in rows]
        score["median_pipeline_ms"] = median(durations)
        score["p95_pipeline_ms"] = float(np.percentile(durations, 95))
        score["mean_serial_pipeline_fps"] = 1000 / mean(durations)
    (args.run / "analysis.json").write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
