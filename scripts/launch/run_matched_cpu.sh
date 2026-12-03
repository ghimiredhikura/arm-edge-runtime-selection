#!/bin/sh
set -eu

lane=$1
board=$2
assets=$3
output=$4
torch_path=$5
legacy=$6
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
case "$board" in
    pi4) guard=--guard-pi-timing; seed_a=47519; seed_b=60169 ;;
    nano) guard=--guard-nano-timing; seed_a=29581; seed_b=38453 ;;
    orin) guard=--guard-orin-timing; seed_a=12617; seed_b=70501 ;;
    *) exit 2 ;;
esac

case "$lane" in
    deadline)
        test "$board" = orin
        export PYTHONPATH="$torch_path"
        models="$assets/public-classification/models"
        set -- --models-to-test convnext_tiny --threads-to-test 4 \
            --engine-models "$assets/public-classification/overrides" \
            --engines onnxruntime opencv openvino mnn ncnn litert pytorch executorch
        sessions=C
        ;;
    seven)
        export FGCS_TENGINE_LIBRARY="$legacy/results/kits/tengine/build/source/libtengine-lite.so"
        export FGCS_PADDLE_LIBRARY="$legacy/results/kits/paddle-bridge.so"
        export LD_LIBRARY_PATH="$legacy/results/kits/paddle/cxx/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        test -s "$FGCS_TENGINE_LIBRARY" && test -s "$FGCS_PADDLE_LIBRARY"
        target="$output/artifacts"
        mkdir -p "$target/models" "$target/converted"
        for engine in mnn ncnn; do
            ln -s "$assets/converted/$engine" "$target/converted/$engine"
        done
        for engine in tengine paddle_lite; do
            ln -s "$legacy/bundle/anchors/converted/$engine" "$target/converted/$engine"
        done
        for model in shufflenet_v2_x1_0 resnet18; do
            ln -s "$assets/models/$model.onnx" "$target/models/$model.onnx"
        done
        models="$target/models"
        set -- --models-to-test shufflenet_v2_x1_0 resnet18 \
            --engines onnxruntime opencv openvino mnn ncnn tengine paddle_lite
        sessions="A B"
        ;;
    *) exit 2 ;;
esac

mkdir -p "$output"
progress() { printf '%s %s\n' "$(date -u '+%FT%TZ')" "$*" > "$output/progress.txt"; }
progress qualification
python -u "$here/../benchmarks/benchmark.py" check "$models" "$assets/inputs.npz" "$output/qualification" \
    --setup "$board $lane FP32 CPU" "$@"
python - "$output/qualification/qualification.json" <<'PY'
import json
from pathlib import Path
import sys

rows = json.loads(Path(sys.argv[1]).read_text())
if not rows or not all(row["passed"] for row in rows):
    raise SystemExit("The full declared matrix must pass output qualification")
PY
for session in $sessions; do
    case "$session" in
        A) seed=$seed_a ;;
        B) seed=$seed_b ;;
        C) seed=89173 ;;
    esac
    progress "session-$session"
    python -u "$here/../benchmarks/benchmark.py" run "$models" "$assets/inputs.npz" "$output/session-$session" \
        --setup "$board $lane FP32 CPU" "$@" --preflight "$output/qualification" \
        --session "$session" --seed "$seed" --blocks 4 --warmup 6 --samples 12 "$guard"
    if [ "$session" = A ]; then
        python -u "$here/../analysis/score_cpu.py" freeze "$output/session-A" "$output/locked-plan.json"
    fi
done
if [ "$lane" = seven ]; then
    python -u "$here/../analysis/score_cpu.py" score "$output/locked-plan.json" "$output/session-B" "$output/scores.json"
fi
progress complete
