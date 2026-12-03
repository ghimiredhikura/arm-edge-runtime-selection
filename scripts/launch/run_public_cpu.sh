#!/bin/sh
set -eu
assets=$1
input=$2
out=$3
guard=$4
setup=$5
seed_a=$6
seed_b=$7
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$out"
progress() { printf '%s %s\n' "$(date -u '+%FT%TZ')" "$*" > "$out/progress.txt"; }
collect() {
    phase=$1
    output=$2
    shift 2
    python -u "$here/../benchmarks/benchmark.py" "$phase" "$assets/models" "$input" "$output" \
        --models-to-test mobilenet_v3_small repvit_m0_9 convnext_tiny \
        --engines onnxruntime opencv openvino mnn ncnn litert pytorch executorch \
        --engine-models "$assets/overrides" \
        --setup "$setup" "$@"
}

progress qualification
collect check "$out/qualification"
progress session-A
collect run "$out/session-A" --preflight "$out/qualification" \
    --session A --seed "$seed_a" --blocks 4 --warmup 6 --samples 12 "$guard"
python -u "$here/../analysis/score_cpu.py" freeze "$out/session-A" "$out/locked-plan.json"
progress session-B
collect run "$out/session-B" --preflight "$out/qualification" \
    --session B --seed "$seed_b" --blocks 4 --warmup 6 --samples 12 "$guard"
python -u "$here/../analysis/score_cpu.py" score "$out/locked-plan.json" "$out/session-B" "$out/scores.json"
progress complete
