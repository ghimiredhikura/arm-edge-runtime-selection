"""Regenerate manuscript figures, tables and analysis from the verified ARM runs."""

import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np

from selection_budget_analysis import measurements


PEER_NAMES = {"pi4": "Pi 4B", "nano": "Nano", "orin": "Orin"}
BOARD_NAMES = {"pi3": "Pi 3B+", **PEER_NAMES}
MODELS = {"mobilenet_v2": "MobileNetV2", "shufflenet_v2_x1_0": "ShuffleNetV2 1.0×",
          "squeezenet1_1": "SqueezeNet 1.1", "efficientnet_b0": "EfficientNet-B0",
          "resnet18": "ResNet18", "resnet50": "ResNet50", "mobilenet_v3_small": "MobileNetV3-Small",
          "repvit_m0_9": "RepViT-M0.9", "convnext_tiny": "ConvNeXt-Tiny"}
ENGINES = {"onnxruntime": "ONNX Runtime", "opencv": "OpenCV DNN", "openvino": "OpenVINO",
           "mnn": "MNN", "ncnn": "NCNN", "litert": "LiteRT", "pytorch": "PyTorch", "executorch": "ExecuTorch"}

ENGINE_NAMES = {
    **ENGINES, "onnxruntime": "ONNX Runtime", "armnn": "Arm NN",
    "paddle_lite": "Paddle Lite", "tengine": "Tengine Lite", "tensorrt": "TensorRT",
}
SUITES = {"anchors": "Five candidates", "public": "Eight candidates"}
COMMON_ENGINES = ("onnxruntime", "opencv", "openvino", "mnn", "ncnn")
MODEL_ORDER = ("mobilenet_v2", "mobilenet_v3_small", "shufflenet_v2_x1_0", "squeezenet1_1",
               "efficientnet_b0", "repvit_m0_9", "resnet18", "resnet50", "convnext_tiny")
CHANGES = {"board": "Board", "model": "Model", "threads": "CPU allocation"}
LIMITS = (25, 50, 100, 200)
POLICIES = ("reuse", "top_two", "adaptive", "random_two", "exhaustive")
POLICY_STYLE = {
    "reuse": ("Reuse", "#a64b32", "--"),
    "top_two": ("Source top two", "#245b88", "-"),
    "adaptive": ("Deadline-guided", "#21765d", "-."),
}
DETECTORS = {("yunet", 320): "YuNet 320", ("yunet", 640): "YuNet 640", ("yolox", 640): "YOLOX 640"}


FIGURE_WIDTH = 7.1
BLUE, ORANGE, GREEN = '#22577d', '#963d24', '#2c695a'
INK, GRID = '#233340', '#d9dee3'


def apply_style():
    # Fall back to a metric-compatible font when Calibri is unavailable.
    for family in ('Calibri', 'Carlito', 'DejaVu Sans'):
        try:
            findfont(family, fallback_to_default=False)
            break
        except ValueError:
            continue
    matplotlib.rcParams.update({
        'font.family': family, 'font.size': 8.3, 'text.color': INK,
        'axes.titlesize': 9.2, 'axes.labelcolor': INK,
        'xtick.color': INK, 'ytick.color': INK,
        'axes.spines.right': False, 'axes.spines.top': False,
        'axes.axisbelow': True, 'grid.color': GRID, 'grid.linewidth': .6,
        'pdf.fonttype': 42,
    })



def save(fig, path):
    fig.savefig(path, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pi3_results(results):
    baseline = load(results / "pi3bplus-v1/verified-results.json")
    expanded = load(results / "pi3bplus-expanded-v1/verified-results.json")
    if any(expanded[f"{lane}_exit"] != 0 for lane in ("core", "queue", "runtime-recovery")):
        raise ValueError("Pi 3B+ benchmark queue is incomplete")

    classifiers = expanded["classifiers"]
    primary = [baseline] + [report for name, report in classifiers.items()
                            if not name.startswith(("seven-", "legacy/"))]
    timing = [row for report in primary for row in report["timing"]]
    seven_timing = [row for name, report in classifiers.items() if name.startswith("seven-")
                    for row in report["timing"]]
    for name, report in expanded["transfer"].items():
        if "error" in report:
            raise ValueError(f"Unmatched Pi 3B+ artifacts for {name}: {report['error']}")
    transfers = [t for t in baseline["transfer_trials"] if "pi3" in (t["source_board"], t["target_board"])]
    transfers += [t for name, report in expanded["transfer"].items()
                  if not name.startswith("seven-") for t in report["trials"]]
    identities = {(t["source_board"], t["target_board"], t["model"], t["threads"]) for t in transfers}
    if len(identities) != len(transfers) or any(len(t["source_order"]) < 3 for t in transfers):
        raise ValueError("Duplicate transfer decisions or insufficient shared candidates")
    seven_transfers = [t for name, report in expanded["transfer"].items()
                       if name.startswith("seven-") for t in report["trials"]]
    return {
        "timing": timing, "seven_timing": seven_timing,
        "transfers": transfers, "seven_transfers": seven_transfers,
        "classification_reports": primary + [report for name, report in classifiers.items()
                                              if name.startswith(("seven-", "legacy/"))],
        "coverage": expanded["table_3"],
        "detectors": {lane: expanded["detectors"][lane]["report"] for lane in ("yunet", "yolox-four-retry")},
        "controls": {"cpu_optimization": expanded["controls"]["ort-optimization"],
                     "tvm_compilation": expanded["controls"]["tvm"]},
        "legacy": {name: classifiers[f"legacy/{name}"] for name in ("original-anchors", "armnn-classifier")},
    }


def qualification_stats(reports):
    qualified = []
    for data in reports:
        by_path = {(q["model"], q["engine"], q["threads"]): q for q in data["qualification"]}
        valid = [row for row in data["timing"] if row["session"] == "B"]
        for row in valid:
            evidence = by_path[row["model"], row["engine"], row["threads"]]
            if not evidence["passed"]:
                raise ValueError("A timed classification path failed output qualification")
            qualified.append(evidence)
    return {
        "paths": len(qualified), "measured_calls": 96 * len(qualified),
        "min_top1_agreement": min(q["top1_agreement"] for q in qualified),
        "max_abs_logit_diff": max(q["max_abs_logit_diff"] for q in qualified),
        "min_reference_top1": min(q["reference_top1_accuracy"] for q in qualified),
        "max_reference_top1": max(q["reference_top1_accuracy"] for q in qualified),
    }


def write_table(folder, name, rows, span_width=None, group_by=None):
    if span_width:
        chunks = []
        for label, group in groupby(rows, key=lambda row: row[0]):
            data = [list(row) for row in group]
            if len(data) > 1:
                data[0][0] = rf"\multirow{{{len(data)}}}{{{span_width}}}{{{label}}}"
                for row in data[1:]:
                    row[0] = ""
            chunks.append(data)
    elif group_by is not None:
        chunks = [list(group) for _, group in groupby(rows, key=group_by)]
    else:
        chunks = [rows]
    blocks = ["\n".join(" & ".join(map(str, row)) + r" \\" for row in group) for group in chunks]
    content = "\n\\tablegroup\n".join(blocks)
    (folder / f"{name}.tex").write_text(content + "\n\\bottomrule\n", encoding="utf-8")


def value(timing):
    return timing["median_of_block_medians_ms"]


def number(x, digits=2):
    return f"{x:.{digits}f}"


def latex_model(m):
    return MODELS[m].replace("×", r"$\times$")


def settings(dataset, mode="all-qualified"):
    board = dataset["cross_board_selection"]["trials"]
    within = [t for b in dataset["boards"].values() for t in b["selection"]["trials"] if t["mode"] == mode]
    return {key: board if key == "board" else [t for t in within if t["change"] == key] for key in CHANGES}


def summarize(trials):
    if not trials or any(tuple(x["deadline_ms"] for x in t["scores"]) != LIMITS for t in trials):
        raise ValueError("The selection comparisons have an incomplete deadline grid")
    stats = {}
    for i, limit in enumerate(LIMITS):
        rows = [t["scores"][i] for t in trials]
        stats[limit] = {
            "feasible": sum(t["any_runtime_met_deadline"] for t in rows),
            "policies": {},
        }
        for policy in POLICIES:
            values = [row["policies"][policy] for row in rows]
            ratios = [x["ratio"] for x in values]
            stats[limit]["policies"][policy] = {
                "within_10": sum(x <= 1.1 + 1e-12 for x in ratios) if policy != "random_two" else None,
                "worst_ratio": max(ratios),
                "hits": sum(x["deadline_met"] for x in values),
                "worker_s": mean(x["worker_seconds"] for x in values),
                "profiles": mean(x["tested"] for x in values),
            }
    return {"cases": len(trials), "deadlines": stats}


def perf_stats(board):
    index = {k: {(r["model"], r["engine"], r["threads"]): r for r in board["timing"] if r["session"] == k}
             for k in ("A", "B")}
    if index["A"].keys() != index["B"].keys():
        raise ValueError("Classification timing sessions do not share the same coverage")
    groups = defaultdict(list)
    speed = []
    for (m, e, t), row in index["B"].items():
        groups[m, t].append(row)
        if t == 1 and (m, e, 4) in index["B"]:
            speed.append(value(row) / value(index["B"][m, e, 4]))
    compared = [rows for rows in groups.values() if len(rows) >= 2]
    spread = median(max(map(value, rows)) / min(map(value, rows)) for rows in compared)
    repeatability = median(100 * abs(value(index["A"][key]) - value(row))
                           / mean((value(index["A"][key]), value(row))) for key, row in index["B"].items())
    winners = defaultdict(int)
    for rows in compared:
        winners[min(rows, key=value)["engine"]] += 1
    return {
        "paths": len(index["B"]), "spread": spread, "repeatability_pct": repeatability,
        "speedup_median": median(speed), "speedup_min": min(speed), "speedup_max": max(speed),
        "winners": dict(winners),
    }


@matplotlib.rc_context({"hatch.linewidth": .30})
def latency_matrix(classifiers, pi3, output):
    engines = (*COMMON_ENGINES, "litert", "pytorch", "executorch")
    short_labels = {"onnxruntime": "ORT", "opencv": "OpenCV"}
    labels = [short_labels.get(engine, ENGINE_NAMES[engine]) for engine in engines]
    extended_models = {"mobilenet_v3_small", "repvit_m0_9", "convnext_tiny"}
    board_rows = {"pi3": pi3["timing"]}
    board_rows.update({board: [r for suite in classifiers.values() for r in suite["boards"][board]["timing"]]
                       for board in PEER_NAMES})
    timed = {b: {(r["model"], r["engine"]): value(r) for r in rows
                 if r["session"] == "B" and r["threads"] == 4} for b, rows in board_rows.items()}
    matrices = np.array([[[timed[b].get((m, e), np.nan) for e in engines] for m in MODEL_ORDER] for b in BOARD_NAMES])
    bounds = np.log10(np.nanmin(matrices)), np.log10(np.nanmax(matrices))
    empty_color = "#f1f2f3"
    diagonal_hatch = dict(edgecolor="#bac2cc", hatch="//////", linewidth=0)
    hatch_inset = .045
    palette = plt.get_cmap("Blues").with_extremes(bad=empty_color)
    fig, axes = plt.subplots(2, 2, figsize=(FIGURE_WIDTH, 4.72), sharey=True)
    fig.subplots_adjust(left=.174, right=.889, top=.945, bottom=.167, wspace=.095, hspace=.425)
    for ax, (board, matrix) in zip(axes.flat, zip(BOARD_NAMES, matrices, strict=True), strict=True):
        log_ms = np.log10(matrix)
        heat = ax.imshow(log_ms, cmap=palette, aspect="auto", interpolation="nearest", vmin=bounds[0], vmax=bounds[1])
        ax.set_title(BOARD_NAMES[board], pad=5)
        ax.set_xticks(range(len(engines)), labels,
                      rotation=46, ha="right", rotation_mode="anchor", fontsize=7.2)
        ax.set_yticks(range(len(MODEL_ORDER)), [MODELS[m] for m in MODEL_ORDER], fontsize=7.7)
        ax.tick_params(axis="both", length=0, pad=4)
        ax.set_xticks(np.arange(.5, len(engines) - .5), minor=True)
        ax.set_yticks(np.arange(.5, len(MODEL_ORDER) - .5), minor=True)
        ax.grid(which="minor", color="white", linewidth=.65)
        ax.tick_params(which="minor", length=0)
        for i, durations in enumerate(matrix):
            comparable = durations[:-2] if board == "pi3" else durations
            best = int(np.nanargmin(comparable)) if np.count_nonzero(np.isfinite(comparable)) >= 2 else -1
            for e, ms in enumerate(durations):
                if np.isnan(ms):
                    if e < len(COMMON_ENGINES) or MODEL_ORDER[i] in extended_models:
                        ax.text(e, i, "-", ha="center", va="center", color=INK, fontsize=7)
                    else:
                        side = 1 - 2 * hatch_inset
                        ax.add_patch(Rectangle((e - .5 + hatch_inset, i - .5 + hatch_inset),
                                               side, side, facecolor="none", **diagonal_hatch))
                    continue
                ax.text(e, i, f"{ms:.1f}" if ms < 100 else f"{ms:.0f}", ha="center", va="center",
                        color="white" if heat.norm(log_ms[i, e]) > .60 else INK,
                        fontsize=6.9, weight="bold" if e == best else "normal",
                        style="italic" if board == "pi3" and e >= len(engines) - 2 else "normal")
        for spine in ax.spines.values():
            spine.set_visible(False)
    cax = fig.add_axes((.911, .255, .015, .53))
    ticks = [n for n in (5, 10, 20, 50, 100, 200, 500, 1000) if bounds[0] <= np.log10(n) <= bounds[1]]
    bar = fig.colorbar(heat, cax=cax, ticks=np.log10(ticks))
    bar.ax.set_yticklabels([str(n) for n in ticks])
    bar.set_label("Latency (ms)")
    bar.outline.set_linewidth(.45)
    key = fig.add_axes((.218, .023, .62, .054))
    key.set_axis_off()
    key.add_patch(Rectangle((0, .24), .04, .52, facecolor=empty_color, edgecolor="none"))
    key.text(.02, .5, "-", ha="center", va="center", fontsize=7)
    key.text(.055, .5, "Planned path without valid timing", va="center", fontsize=7.7)
    key.add_patch(Rectangle((.53, .24), .04, .52, facecolor=empty_color, **diagonal_hatch))
    key.text(.585, .5, "Outside the comparison", va="center", fontsize=7.7)
    save(fig, output)


def transfer_plot(trials, pi3, output):
    panels = [(f"{CHANGES[change]} change", [t for cases in trials.values() for t in cases[change]])
              for change in CHANGES]
    panels.append(("Board with Pi 3B+", pi3["transfers"]))
    fig, axes = plt.subplots(1, 4, figsize=(FIGURE_WIDTH, 2.45), sharex=True, sharey=True)
    for ax, (label, group) in zip(axes, panels, strict=True):
        ax.set_title(f"{label} ({len(group)})", fontsize=8.3)
        ax.axvline(1.10, color="#78848c", linestyle=":", linewidth=.9)
        ax.grid(axis="y")
        for key, (label, color, style) in POLICY_STYLE.items():
            values = sorted(t["scores"][2]["policies"][key]["ratio"] for t in group)
            x = [1.0, *values, 2.0]
            y = [0.0, *(i / len(values) for i in range(1, len(values)+1)), 1.]
            ax.step(x, y, where="post", label=label, color=color, linestyle=style, lw=1.4)
        ax.set(xlim=(.995, 1.94), ylim=(-.035, 1.045), xticks=(1., 1.4, 1.8))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].set_ylabel("Share of decisions")
    fig.supxlabel("Session B latency relative to the fastest eligible runtime", y=.135, fontsize=8.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.54, .004), ncol=3, frameon=False)
    fig.subplots_adjust(left=.095, right=.985, top=.88, bottom=.265, wspace=.16)
    save(fig, output)


def pipeline_plot(leaders, gpu, output):
    stages = ("decode_jpeg", "preprocess", "inference", "postprocess")
    colors = ("#576a7d", "#358e90", "#235886", "#a8573b")
    fig, axes = plt.subplots(2, 2, figsize=(FIGURE_WIDTH, 3.75))
    panels = [(name + " px, CPU", BOARD_NAMES, [leaders[b, *det] for b in BOARD_NAMES])
              for det, name in DETECTORS.items()]
    panels.append(("YOLOX 640 px, native GPU", gpu, list(gpu.values())))
    handles = []
    for a, (name, boards, rows) in zip(axes.flat, panels, strict=True):
        segments = [row["mean_stage_ms"] for row in rows]
        total = np.array([sum(cols.values()) for cols in segments])
        offset = np.zeros(len(segments))
        handles = []
        for stage, color in zip(stages, colors, strict=True):
            ratios = np.array([entry[stage] for entry in segments]) / total
            handles.append(a.barh(range(len(segments)), ratios, left=offset, color=color, height=.54))
            offset += ratios
        a.set_yticks(range(len(segments)), [BOARD_NAMES[b] for b in boards])
        a.invert_yaxis()
        a.set_title(name, fontsize=9.0)
        a.set(xlim=(0, 1.20), xticks=(0., .5, 1.))
        a.xaxis.set_major_formatter(PercentFormatter(1.0))
        for row, ms in enumerate(total):
            a.text(1.025, row, f"{ms:.1f}", va="center", fontsize=8)
    fig.supxlabel("Share of mean pipeline latency (total shown at right in ms)", y=.12, fontsize=8.7)
    fig.legend(handles, ("JPEG decode", "Preprocessing", "Inference", "Postprocessing"),
               loc="lower center", bbox_to_anchor=(.53, .02), ncol=4, frameon=False)
    fig.subplots_adjust(left=.09, right=.985, top=.9, bottom=.25, wspace=.24, hspace=.65)
    save(fig, output)


def output_tables(classifiers, decisions, detectors, controls, legacy, validation, pi3, coverage_extra, folder):
    coverage_rows = [
        ("common_cpu_classification", "CPU classification", "Nine classifiers",
         "Five common runtimes", 90),
        ("additional_cpu_classification", "CPU classification", "MobileNetV3-Small, RepViT-M0.9, ConvNeXt-Tiny",
         "LiteRT, PyTorch, ExecuTorch", 18),
        ("seven_runtime_candidate_set", "Candidate set", r"ShuffleNetV2 1.0\timesx, ResNet18",
         "Common five, Paddle Lite, Tengine Lite", 28),
        ("mobilenetv2_alternative_runtimes", "Runtime choice", "MobileNetV2",
         "ONNX Runtime, Paddle Lite, Tengine Lite", 6),
        ("armnn_delegate_comparison", "CPU delegate", "MobileNetV3-Small",
         "Arm NN, LiteRT, ONNX Runtime", 6),
        ("yunet_cpu", "CPU detection", "YuNet 320 and 640 px", "ONNX Runtime, OpenCV DNN, OpenVINO", 12),
        ("yolox_cpu", "CPU detection", "YOLOX 640 px", "YuNet runtimes plus NCNN (4 threads)", 7),
        ("cpu_controls", "Optimization", "MobileNetV2", "ONNX Runtime and TVM settings", 8),
    ]
    coverage = []
    for key, comparison, models, runtimes, planned in coverage_rows:
        count = len(pi3["coverage"][key]["paths"])
        observed = str(planned) if count == planned else f"{count}/{planned}"
        coverage.append([comparison, models, runtimes, observed, planned, planned, planned])
    coverage.append(["Native GPU", "Three classifiers and YOLOX 640 px",
                     "TensorRT FP32", "---", "---", 4, 4])
    coverage.extend(coverage_extra)
    sections = (
        ("CPU classification", "Candidate set", "Runtime choice", "CPU delegate", "Profiling budget"),
        ("Optimization", "CPU controls"),
        ("CPU detection", "Native GPU"),
        ("Request service",),
    )
    section_by_comparison = {name: number for number, section in enumerate(sections) for name in section}
    coverage.sort(key=lambda row: section_by_comparison[row[0]])
    write_table(folder, "coverage", coverage, group_by=lambda row: section_by_comparison[row[0]])
    primary = {"pi3": {"timing": pi3["timing"]}}
    primary.update({b: {"timing": [r for suite in classifiers.values()
                                    for r in suite["boards"][b]["timing"]]} for b in PEER_NAMES})
    pools = {
        "common": {b: {"timing": [r for r in primary[b]["timing"] if r["engine"] in COMMON_ENGINES]}
                   for b in BOARD_NAMES},
        "public": classifiers["public"]["boards"],
        "seven": {"pi3": {"timing": pi3["seven_timing"]}, **validation["seven_engine"]["boards"]},
    }
    performance, rows = {}, []
    for pool, label in (("common", "Common five"), ("public", "Eight candidates"),
                        ("seven", "Seven candidates")):
        performance[pool] = {}
        for board, short in BOARD_NAMES.items():
            if board not in pools[pool]:
                continue
            stat = perf_stats(pools[pool][board])
            performance[pool][board] = stat
            wins = ", ".join(f"{ENGINE_NAMES[e]} {n}" for e, n in stat["winners"].items())
            rows.append([label, short, stat["paths"], number(stat["spread"]),
                         number(stat["repeatability_pct"]), number(stat["speedup_median"]), wins])
    write_table(folder, "cpu_summary", rows, span_width="*")

    rows, deadline_rows = [], []
    suite_names = {"anchors": "5", "public": "8"}
    short_changes = {"board": "board", "model": "model", "threads": "CPU"}
    for suite, groups in decisions.items():
        for change, record in groups.items():
            d = record["deadlines"]
            pol = d[100]["policies"]
            rows.append([SUITES[suite], CHANGES[change], record["cases"],
                         *(pol[p]["within_10"] for p in ("reuse", "top_two", "adaptive")),
                         " / ".join(number(100 * (pol[p]["worst_ratio"] - 1), 1) for p in ("reuse", "top_two")),
                         " / ".join(number(pol[p]["worker_s"], 1) for p in ("top_two", "exhaustive"))])
            feasible = d[100]["feasible"]
            deadline_rows.append([f"{suite_names[suite]} {short_changes[change]}", " / ".join(str(d[i]["feasible"]) for i in LIMITS),
                                  *(f"{feasible - pol[p]['hits']:.1f}" if p == "random_two"
                                    else str(feasible - pol[p]["hits"])
                                    for p in ("reuse", "top_two", "adaptive", "random_two"))])
    write_table(folder, "selection", rows, span_width="*")
    for label, trials_ in (("3--5 with Pi 3B+", pi3["transfers"]), ("7 with Pi 3B+", pi3["seven_transfers"])):
        d = summarize(trials_)["deadlines"]
        feasible = d[100]["feasible"]
        deadline_rows.append([label, " / ".join(str(d[i]["feasible"]) for i in LIMITS),
                              *(str(feasible - d[100]["policies"][p]["hits"])
                                for p in ("reuse", "top_two", "adaptive")),
                              f"{feasible - d[100]['policies']['random_two']['hits']:.1f}"])
    write_table(folder, "deadlines", deadline_rows,
                group_by=lambda row: "Pi 3B+" if "Pi 3B+" in row[0] else row[0].split()[0])

    def count_near_best(trials, metric):
        hits = sum(trial[metric] <= 1.10 for trial in trials)
        return f"{hits}/{len(trials)}"

    rows = []
    for change in ("board", "model"):
        matched = [trial for suite in validation["matched"].values() for trial in suite[change]["trials"]]
        rows.append(["Common candidates", CHANGES[change], "5", "---", count_near_best(matched, "ratio"), "---"])
    for candidates, size in (("five", 5), ("seven", 7)):
        for change, record in validation["seven_engine"]["comparisons"][candidates].items():
            trials = record["trials"]
            rows.append(["ShuffleNetV2, ResNet18", CHANGES[change], size,
                         count_near_best(trials, "reuse_ratio"), count_near_best(trials, "ratio"), "---"])
    for label, direction, trials_, size in (
        ("Transfers with Pi 3B+", "Into Pi 3B+", [t for t in pi3["transfers"] if t["target_board"] == "pi3"], "3--5"),
        ("Transfers with Pi 3B+", "From Pi 3B+", [t for t in pi3["transfers"] if t["source_board"] == "pi3"], "3--5"),
        ("Transfers with Pi 3B+", "Both directions", pi3["seven_transfers"], "7"),
    ):
        case = summarize(trials_)
        policy = case["deadlines"][100]["policies"]
        reuse, top_two = (f"{policy[p]['within_10']}/{case['cases']}" for p in ("reuse", "top_two"))
        rows.append([label, direction, size, reuse, top_two, "---"])
    portable = [trial for suite in validation["portable"].values() for trial in suite["trials"]]
    rows.append(["Unique board targets", "Board", "5 or 8", "---",
                 count_near_best(portable, "worst_source_ratio"), count_near_best(portable, "portable_ratio")])
    write_table(folder, "selection_checks", rows, span_width="*")

    leaders = {}
    gpu = {b: validation["detection"][b]["detector-gpu"]["report"][0] for b in ("nano", "orin")}
    rows = []
    metrics = ("median_pipeline_ms", "p95_pipeline_ms", "mean_pipeline_fps", "median_peak_rss_mib")

    def detector_row(name, board, engine, record):
        return [name, board, engine, *(number(record[key]) for key in metrics),
                number(record["accuracy"]["AP_0.50"], 3)]

    detector_rows = {"pi3": pi3["detectors"]["yunet"] + pi3["detectors"]["yolox-four-retry"]}
    for board in PEER_NAMES:
        detector_rows[board] = [r for r in detectors[board]["report"] if r["model"] == "yunet"]
        detector_rows[board] += validation["detection"][board]["detector-cpu"]["report"]

    for (det, size), name in DETECTORS.items():
        candidates = {board: [r for r in detector_rows[board] if
                              (r["model"], r["size"], r["threads"]) == (det, size, 4)] for board in BOARD_NAMES}
        for board, short in BOARD_NAMES.items():
            top = min(candidates[board], key=lambda r: r["median_pipeline_ms"])
            leaders[board, det, size] = top
            rows.append(detector_row(name, short, ENGINE_NAMES[top["engine"]], top))
        if det == "yolox":
            for board, short in BOARD_NAMES.items():
                eligible = [r for r in candidates[board] if r["median_peak_rss_mib"] <= 256]
                limited = min(eligible, key=lambda r: r["median_pipeline_ms"])
                rows.append(detector_row(name + " (RSS limit)", short, ENGINE_NAMES[limited["engine"]], limited))
            for board, record in gpu.items():
                rows.append(detector_row(name + " (GPU)", BOARD_NAMES[board], "TensorRT", record))
    write_table(folder, "detectors", rows, span_width="*")

    maps = {b: {(r["model"], r["engine"]): r for suite in item.values()
                for r in suite["timing"] if r["session"] == "B" and r["threads"] == 4}
            for b, item in {"pi3": pi3["legacy"], **legacy}.items()}
    rows = []
    for model in ("mobilenet_v2", "mobilenet_v3_small"):
        for engine in ("onnxruntime", "paddle_lite", "tengine", "litert", "armnn"):
            path = model, engine
            if path in maps["pi4"]:
                rows.append([latex_model(model), ENGINE_NAMES[engine],
                             *(number(value(maps[b][path])) if path in maps[b] else "---" for b in BOARD_NAMES)])
    write_table(folder, "additional_engines", rows, span_width="=")

    cpu_controls = {"pi3": pi3["controls"], **controls}
    write_table(folder, "controls",
                [[short, *(number(cpu_controls[b][k]["measurements"][t]["median_speedup"], 3)
                           for k in ("cpu_optimization", "tvm_compilation") for t in ("1", "4"))]
                 for b, short in BOARD_NAMES.items()],
                group_by=lambda row: row[0].startswith("Pi "))
    write_table(folder, "tensorrt",
                [[latex_model(m), *(number(controls[b]["native_tensorrt"]["models"][m]["timing"][k])
                                   for b in ("nano", "orin") for k in ("median_ms", "p95_ms"))]
                 for m in ("mobilenet_v2", "shufflenet_v2_x1_0", "resnet18")])
    return performance, leaders, gpu


def selection_budget_table(results, folder):
    modes = ("selection-budget-v1", "selection-budget-swap-v1")
    reports = [load(results / mode / "verified-results.json") for mode in modes]
    summaries = [r["summary"]["equal_worker_time"] for r in reports]
    audits = [load(results / mode / "reviewer-checks.json") for mode in modes]
    live = load(results / "live-shortlist-v1/verified-results.json")
    labels = {
        "reuse": "Reuse source winner",
        "source_two": "Source top two",
        "generic_two": "Generic pair",
        "source_and_unranked": "Source leader and unranked candidate",
        "screen": "Short target screen",
    }
    rows = []
    for policy, label in labels.items():
        row = [label]
        for summary in summaries:
            value = summary[policy]
            row.extend((f"{value['within_10']}/{value['decisions']}", number(value["mean_worker_s"], 2)))
        executed = live["policies"].get(policy)
        if executed:
            row.extend((f"{executed['near_best']}/{executed['launches']}", f"{executed['both']}/{live['targets']}"))
        else:
            row.extend(("---", "---"))
        rows.append(row)
    random_pair = ["Random pair (expected)"]
    for audit in audits:
        value = audit["random_pair"]
        random_pair.extend((f"{value['expected_hits']:.1f}/{audit['decisions']}", number(value["mean_worker_s"], 2)))
    rows.append(random_pair + ["---", "---"])
    write_table(folder, "profiling_budget", rows,
                group_by=lambda row: row[0] in {"Reuse source winner", "Source top two"})
    summary = {mode: report["summary"] for mode, report in zip(modes, reports, strict=True)}
    summary["live-shortlist-v1"] = {key: value for key, value in live.items() if key != "rows"}
    return summary


def mechanism_table(controls, folder):
    models = (("pi3", "repvit_m0_9"), ("pi4", "repvit_m0_9"),
              ("pi4", "convnext_tiny"), ("orin", "convnext_tiny"))
    rows = []
    for board, model in models:
        row = [BOARD_NAMES[board], latex_model(model)]
        row.extend(number(controls[board][f"{model}-{engine}-{threads}t-default"]["median_ms"])
                   for engine in ("opencv", "openvino") for threads in (1, 4))
        rows.append(row)
    write_table(folder, "thread_controls", rows, group_by=lambda row: row[1])


def mechanism_timings(evidence):
    root = evidence / "selection-budget-v1"
    return {
        board: {
            path: {"median_ms": median(median(block) for block in blocks) / 1e6}
            for path, blocks in load(root / board / "mechanism-calls.json").items()
        }
        for board in ("pi3", "pi4", "orin")
    }


def request_metrics(folder):
    setup = load(folder / "summary.json")
    requests = load(folder / "requests.json")
    successful = [row["client_latency_ns"] / 1e6 for row in requests if row["ok"]]
    hits = sum(latency <= setup["deadline_ms"] for latency in successful)
    return {
        **setup, "requests": len(requests), "responses": len(successful), "deadline_hits": hits,
        "deadline_goodput": hits / setup["elapsed_s"], "median_ms": median(successful),
        "p95_ms": float(np.quantile(successful, .95)),
    }


def service_measurements(evidence, session_gaps):
    budget = evidence / "selection-budget-v1"
    reports = {}
    for board, gap in session_gaps.items():
        runs = {}
        for lane in sorted((budget / board).glob("service-*")):
            runs[lane.name] = {
                session: {folder.name: request_metrics(folder)
                          for folder in sorted((lane / session).iterdir()) if folder.is_dir()}
                for session in ("first", "repeat")
            }
        reports[board] = {"runs": runs, "gap_between_sessions_s": gap}
    mini = {folder.name: request_metrics(folder)
            for folder in sorted((evidence / "mini-pc-vision-v1").iterdir())}
    return reports, mini


def focused_coverage(evidence, controls, service):
    profiles = {}
    for board in BOARD_NAMES:
        root = evidence / "selection-budget-v1" / board
        a, b = (measurements(root, session) for session in ("A", "B"))
        profiles[board] = sum(len(set(paths) & b.get(model, {}).keys()) for model, paths in a.items())
    root = evidence / "selection-budget-swap-v1/pi3"
    a, b = (measurements(root, session) for session in ("A", "B"))
    swap_paths = sum(len(set(paths) & b.get(model, {}).keys()) for model, paths in a.items())
    arm_service = {board: sum(len(sessions["repeat"]) for sessions in report["runs"].values())
                   for board, report in service.items()}
    return [
        ["Profiling budget", "ResNet18, MobileNetV3-Small, RepViT-M0.9",
         "Five or eight runtimes (4 threads)",
         rf"{profiles['pi3']}/21 ({swap_paths}\textsuperscript{{a}})",
         *(profiles[b] for b in PEER_NAMES)],
        ["CPU controls", "RepViT-M0.9, ConvNeXt-Tiny", "Thread and runtime settings",
         *(len(controls[b]) if b in controls else "---" for b in BOARD_NAMES)],
        ["Request service", "YOLOX 640 px", "Four CPU runtimes and Orin TensorRT",
         *(arm_service.get(b, "---") for b in BOARD_NAMES)],
    ]


def service_plot(service, mini, output):
    fig, axes = plt.subplots(1, 3, figsize=(FIGURE_WIDTH, 2.35),
                             gridspec_kw={"width_ratios": (1.05, 1.05, 1.02)})
    patterns = (("steady", BLUE, "o", -.13), ("burst", ORANGE, "D", .13))
    cpu_engines = ("ncnn", "openvino", "onnxruntime", "opencv")
    for ax, board, engines, title in (
            (axes[0], "pi4", cpu_engines, "(a) Pi 4B, 2 s deadline"),
            (axes[1], "orin", (*cpu_engines, "tensorrt"), "(b) Orin, 450 ms deadline")):
        lanes = service[board]["runs"]
        for y, engine in enumerate(engines):
            lane = lanes["service-gpu" if engine == "tensorrt" else "service-cpu"]
            for pattern, color, marker, shift in patterns:
                key = f"{engine}-{pattern}"
                first, repeat = (lane[s][key]["deadline_hits"] / lane[s][key]["requests"]
                                 for s in ("first", "repeat"))
                ax.plot([first, repeat], [y + shift] * 2, color=color, linewidth=1.5)
                ax.plot(repeat, y + shift, marker=marker, markersize=4.1, color=color, linestyle="none")
        ax.set(title=title, xlabel="Requests meeting deadline", xlim=(0, 1.065),
               ylim=(len(engines) - .50, -.55), xticks=(0, .5, 1),
               yticks=tuple(range(len(engines))),
               yticklabels=tuple(ENGINE_NAMES[e] for e in engines))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0, pad=4)
    ax = axes[2]
    for y, pattern in enumerate(("steady", "burst")):
        loopback = mini[f"loopback-{pattern}"]["p95_ms"]
        lan = mini[f"lan-{pattern}"]["p95_ms"]
        ax.plot([loopback, lan], [y, y], color=INK, linewidth=.85, alpha=.60)
        ax.plot(loopback, y, marker="o", markersize=4.3, color=BLUE)
        ax.plot(lan, y, marker="s", markersize=4.3, color=GREEN)
    ax.set(title="(c) Mini PC, 450 ms deadline", xlabel="Request p95 (ms)", xlim=(110, 205),
           ylim=(1.48, -.48), xticks=(120, 150, 180), yticks=(0, 1),
           yticklabels=("Steady", "Burst"))
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0, pad=4)
    for i, (color, marker, label) in enumerate(((BLUE, "o", "Steady"), (ORANGE, "D", "Four-frame bursts"),
                                                (BLUE, "o", "Loopback"), (GREEN, "s", "LAN"))):
        x = (.237, .358, .760, .881)[i]
        axes[0].plot(x, .045, transform=fig.transFigure, marker=marker, markersize=4.1,
                     color=color, clip_on=False, linestyle="none")
        fig.text(x + .016, .045, label, va="center", fontsize=8)
    fig.subplots_adjust(left=.137, right=.99, top=.87, bottom=.27, wspace=.70)
    save(fig, output)


def main(results, manuscript):
    figures, tables = manuscript / "figs", manuscript / "tables"
    for folder in (figures, tables):
        folder.mkdir(parents=True, exist_ok=True)
    classifiers = {name: load(results / f"{name}-v1.json") for name in SUITES}
    detectors, controls, legacy = (load(results / f"{name}-v1.json") for name in ("detection", "controls", "original-engines"))
    validation = load(results.parent / "reviewer-v1/verified-results.json")
    pi3 = pi3_results(results.parent)
    if any(set(records) != set(PEER_NAMES) for records in (detectors, controls, legacy, *(d["boards"] for d in classifiers.values()))):
        raise ValueError("The full candidate comparisons require Pi 4B, Nano, and Orin")
    trials = {key: settings(value) for key, value in classifiers.items()}
    decisions = {key: {kind: summarize(rows) for kind, rows in groups.items()} for key, groups in trials.items()}
    evidence = results.parent.parent / "evidence"
    control_paths = mechanism_timings(evidence)
    gaps = load(results.parent / "selection-budget-v1/service-session-gaps.json")
    service, mini = service_measurements(evidence, gaps)
    coverage = focused_coverage(evidence, control_paths, service)
    performance, leaders, gpu = output_tables(classifiers, decisions, detectors, controls, legacy, validation,
                                              pi3, coverage, tables)
    profiling_budget = selection_budget_table(results.parent, tables)
    mechanism_table(control_paths, tables)
    sensitivity = {key: {kind: summarize(rows) for kind, rows in settings(d, "three-runtime-sensitivity").items()
                          if kind != "board"} for key, d in classifiers.items()}
    reports = [report for suite in classifiers.values() for report in suite["boards"].values()]
    reports += list(validation["seven_engine"]["boards"].values())
    for board in legacy.values():
        anchors = board["original-anchors"]
        reports.append({**anchors, "timing": [r for r in anchors["timing"] if r["model"] == "mobilenet_v2"]})
        reports.append(board["armnn-classifier"])
    reports += pi3["classification_reports"]
    qualification = qualification_stats(reports)
    (results / "manuscript-analysis.json").write_text(
        json.dumps({"performance": performance, "selection": decisions, "sensitivity": sensitivity,
                    "qualification": qualification, "pi3_transfers": summarize(pi3["transfers"]),
                    "pi3_seven_transfers": summarize(pi3["seven_transfers"]),
                    "profiling_budget": profiling_budget,
                    "service_repeat_gap_s": {b: row["gap_between_sessions_s"] for b, row in service.items()}},
                   indent=2) + "\n",
        encoding="utf-8")
    apply_style()
    latency_matrix(classifiers, pi3, figures / "classifier-latency.pdf")
    transfer_plot(trials, pi3, figures / "selection-transfer.pdf")
    pipeline_plot(leaders, gpu, figures / "pipeline-times.pdf")
    service_plot(service, mini, figures / "service-deadlines.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("manuscript", type=Path)
    args = parser.parse_args()
    main(args.results, args.manuscript)
