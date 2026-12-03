"""Recompute the paper's analyses, tables and figures from bundled measurements."""

import argparse
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "analysis" / script), *map(str, args)], check=True)


def check_headlines(results):
    audit = read(results / "selection-budget-v1/reviewer-checks.json")
    live = read(results / "live-shortlist-v1/verified-results.json")
    queue = read(results / "selection-budget-v1/queue-check.json")
    source = audit["policies"]["source_two"]
    wider = ("generic_two", "source_and_unranked", "screen")
    observed = (
        audit["decisions"], source["near_best_shared_scoring"], source["near_best"],
        *(audit["policies"][name]["near_best"] for name in wider),
        live["targets"], live["policies"]["generic_two"]["both"],
        *(round(median(row["absolute_error_ms"] for row in queue
                      if row["session"] == session and row["engine"] != "tensorrt"))
          for session in ("first", "repeat")),
    )
    if observed != (30, 29, 14, 24, 24, 24, 8, 7, 16, 31):
        raise ValueError(f"Unexpected headline results: {observed}")


def reproduce(output):
    with TemporaryDirectory(prefix="arm-edge-replay-") as tmp:
        work = Path(tmp)
        shutil.copytree(ROOT / "data", work / "results")
        shutil.copytree(ROOT / "evidence", work / "evidence")
        for mode in ("selection-budget-v1", "selection-budget-swap-v1"):
            for plan in (ROOT / "assets" / "plans" / mode).glob("*.json"):
                shutil.copyfile(plan, work / "evidence" / mode / plan.stem / "inputs.json")
            run("selection_budget_analysis.py", "freeze", work, "--run", mode)
            run("selection_budget_analysis.py", "score", work, "--run", mode)
        run("selection_budget_analysis.py", "audit", work)
        check_headlines(work / "results")
        generated = work / "generated"
        run("manuscript_analysis.py", work / "results/three-board-v1", generated)

        reports = (
            "three-board-v1/manuscript-analysis.json",
            "selection-budget-v1/verified-results.json",
            "selection-budget-swap-v1/verified-results.json",
            "selection-budget-v1/reviewer-checks.json",
            "selection-budget-swap-v1/reviewer-checks.json",
            "selection-budget-v1/queue-check.json",
            "live-shortlist-v1/verified-results.json",
        )
        shutil.copytree(generated, output, dirs_exist_ok=True)
        for name in reports:
            target = output / "analysis" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(work / "results" / name, target)
    print(f"Report checks passed. Figures 3–6, numerical tables, and analyses are in {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    output = args.output.resolve()
    if any(output.is_relative_to(ROOT / name) for name in ("data", "evidence", "assets", "scripts")):
        parser.error("Choose a separate output directory for generated files")
    reproduce(output)
