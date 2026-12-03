#!/bin/sh
set -eu

operator=$1
root=$2
out=$3
stage=${4:-full}
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
python="$root/.venv-cpu/bin/python"
assets="$root/assets"
bundle="$out/assets"
limit=/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq
setup='Raspberry Pi 3B+ capped at 1.0 GHz, FP32 CPU'

as_operator() {
    runuser -u "$operator" -- env PATH="$root/.venv-cpu/bin:$PATH" PYTHONPATH="${overlay:-}" \
        FGCS_PI_SWAP_GUARD=1 "$@"
}
progress() { printf '%s %s\n' "$(date -u '+%FT%TZ')" "$*" > "$out/progress.txt"; }
clock_before=$(cat "$limit")
test "$clock_before" = 1400000
printf '%s\n' "$clock_before" > "$out/original-max-khz.txt"
restore() {
    printf '%s\n' "$clock_before" > "$limit"
    cat "$limit" > "$out/restored-max-khz.txt"
    test "$(cat "$limit")" = "$clock_before"
}
trap restore EXIT
trap 'exit 128' HUP INT TERM
printf '%s\n' 1000000 > "$limit"
test "$(cat "$limit")" = 1000000
cat "$limit" > "$out/test-max-khz.txt"
as_operator "$python" -B - "$here/../benchmarks" > "$out/power-preflight.json" <<'PY'
import json
import sys
sys.path.insert(0, sys.argv[1])
from rpi_timing_health import settle

print(json.dumps(settle(start_seconds=15)))
PY

lane() {
    name=$1
    shift
    if [ -e "$out/$name.exit" ]; then
        return 0
    fi
    progress "$name"
    rc=0
    "$@" > "$out/$name.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$out/$name.exit"
}

classifiers() {
    work="$out/$1"
    source=$2
    model=$3
    seed_a=$4
    seed_b=$5
    timeout=$6
    shift 6
    set -- --models-to-test "$model" --engines "$@" --setup "$setup"
    if [ -d "$source/overrides" ]; then
        set -- "$@" --engine-models "$source/overrides"
    fi
    as_operator mkdir -p "$work" || return
    if [ ! -s "$work/qualification/complete.json" ]; then
        as_operator "$python" -B -u "$here/../benchmarks/benchmark.py" check "$source/models" "$assets/inputs.npz" \
            "$work/qualification" "$@" --qualification-timeout "$timeout" || return
    fi
    as_operator "$python" -B -u "$here/../benchmarks/pi3_timing.py" "$work" "$source/models" "$assets/inputs.npz" \
        "$seed_a" "$seed_b" "$@"
}

install_torch() {
    staging="$out/install-tmp"
    as_operator mkdir -p "$staging" || return
    as_operator env TMPDIR="$staging" "$python" -m pip install --no-cache-dir --disable-pip-version-check --only-binary=:all: \
        --target "$out/torch-overlay" --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' || return
    as_operator env TMPDIR="$staging" "$python" -m pip install --no-cache-dir --disable-pip-version-check --only-binary=:all: --no-deps \
        --target "$out/torch-overlay" --index-url https://download.pytorch.org/whl/cpu 'executorch==1.6.0+cpu' || return
    overlay="$out/torch-overlay"
    as_operator "$python" -c 'import torch; from executorch.runtime import Runtime; print(torch.__version__)'
}

yolox_ncnn() {
    (cd "$bundle" && sha256sum -c yolox-reference.sha256 --quiet) || return
    as_operator "$python" -B -u "$here/../benchmarks/application_board.py" pi3 "$bundle/applications" "$out/yolox-four" \
        --seed 47297 --ncnn-yolox "$bundle/yolox-ncnn" --reference-source "$bundle/yolox-reference"
}

yolox_retry() {
    (cd "$bundle" && sha256sum -c yolox-reference.sha256 --quiet) || return
    as_operator mkdir -p "$out/yolox-four-retry" || return
    as_operator cp -R "$out/yolox-four/qualification" "$out/yolox-four-retry/" || return
    as_operator env FGCS_PI_TIMING_ATTEMPTS=2 "$python" -B -u "$here/../benchmarks/application_board.py" \
        pi3 "$bundle/applications" "$out/yolox-four-retry" \
        --seed 47297 --ncnn-yolox "$bundle/yolox-ncnn" --reference-source "$bundle/yolox-reference" \
        --resume-qualification
}

run_tvm() {
    as_operator "$python" -m pip install --disable-pip-version-check --only-binary=:all: --no-deps --no-cache-dir \
        --target "$out/tvm-overlay" 'apache-tvm==0.27.0.post1' 'apache-tvm-ffi==0.1.16' 'ml-dtypes==0.7.0' || return
    overlay="$out/tvm-overlay"
    as_operator "$python" -B -u "$here/../benchmarks/tvm_control.py" pi3 "$bundle/tvm-inputs" "$out/tvm" --seed 76259
}

torch_small() {
    lane torch-install install_torch
    if [ "$(cat "$out/torch-install.exit")" = 0 ]; then
        overlay="$out/torch-overlay"
        lane mobilenetv3-torch classifiers mobilenetv3-torch "$bundle/public-classification" mobilenet_v3_small \
            46771 53117 1800 pytorch executorch
        lane repvit-torch classifiers repvit-torch "$bundle/public-classification" repvit_m0_9 \
            17981 41011 1800 pytorch executorch
    fi
    overlay=
}

torch_convnext() {
    if [ "$(cat "$out/torch-install.exit")" = 0 ]; then
        overlay="$out/torch-overlay"
        lane convnext-torch classifiers convnext-torch "$bundle/public-classification" convnext_tiny \
            76001 30139 3600 pytorch executorch
    fi
}

seven_engines() (
    lane_name=$1
    model=$2
    kits="$out/legacy/kits"
    export FGCS_TENGINE_LIBRARY="$kits/tengine/build/source/libtengine-lite.so"
    export FGCS_PADDLE_LIBRARY="$kits/paddle-bridge.so"
    export LD_LIBRARY_PATH="$kits/paddle/cxx/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    test -s "$FGCS_TENGINE_LIBRARY" && test -s "$FGCS_PADDLE_LIBRARY" || exit 4
    paired="$bundle/seven"
    as_operator mkdir -p "$paired/converted" || exit
    as_operator ln -sfn "$assets/models" "$paired/models" || exit
    for engine in mnn ncnn; do
        as_operator ln -sfn "$assets/converted/$engine" "$paired/converted/$engine" || exit
    done
    for engine in paddle_lite tengine; do
        as_operator ln -sfn "$out/legacy-bundle/anchors/converted/$engine" "$paired/converted/$engine" || exit
    done
    classifiers "$lane_name" "$paired" "$model" "$3" "$4" 1800 \
        onnxruntime opencv openvino mnn ncnn paddle_lite tengine
)

if [ "$stage" = remaining ]; then
    for retry in squeezenet mobilenetv2 efficientnet; do
        if [ -s "$out/$retry.exit" ] && [ "$(cat "$out/$retry.exit")" != 0 ] &&
                [ -s "$out/$retry/qualification/complete.json" ]; then
            mv "$out/$retry.exit" "$out/$retry.initial-exit"
            mv "$out/$retry.log" "$out/$retry.initial-log"
        fi
    done
fi
if [ "$stage" = full ] || [ "$stage" = core ] || [ "$stage" = remaining ]; then
    lane squeezenet classifiers squeezenet "$assets" squeezenet1_1 56123 78401 1800 \
        onnxruntime opencv openvino mnn ncnn
    lane mobilenetv2 classifiers mobilenetv2 "$assets" mobilenet_v2 18461 69257 1800 \
        onnxruntime opencv openvino mnn ncnn
    lane efficientnet classifiers efficientnet "$assets" efficientnet_b0 35111 49757 1800 \
        onnxruntime opencv openvino mnn ncnn
fi
if [ "$stage" = full ] || [ "$stage" = remaining ]; then
    lane mobilenetv3 classifiers mobilenetv3 "$bundle/public-classification" mobilenet_v3_small 36131 96043 1800 \
        onnxruntime opencv openvino mnn ncnn litert
    lane repvit classifiers repvit "$bundle/public-classification" repvit_m0_9 65543 16361 1800 \
        onnxruntime opencv openvino mnn ncnn litert
    lane yunet as_operator "$python" -B -u "$here/../benchmarks/application_board.py" pi3 "$bundle/applications" "$out/yunet" \
        --seed 69463 --models yunet
    lane ort-optimization as_operator "$python" -B -u "$here/../benchmarks/optimization_control.py" pi3 "$assets" \
        "$out/ort-optimization" --seed 35671
    lane legacy as_operator sh "$here/run_legacy_cpu.sh" pi3 "$out/legacy-bundle" "$out/legacy" "$assets/inputs.npz"
    lane seven-shufflenet seven_engines seven-shufflenet shufflenet_v2_x1_0 27529 81071
    lane seven-resnet18 seven_engines seven-resnet18 resnet18 25847 13649
    torch_small
    lane tvm run_tvm
    overlay=
    lane resnet50 classifiers resnet50 "$assets" resnet50 82219 35933 3600 \
        onnxruntime opencv openvino mnn ncnn
    lane yolox-four yolox_ncnn
    lane yolox-cpu as_operator "$python" -B -u "$here/../benchmarks/application_board.py" pi3 "$bundle/applications" "$out/yolox-cpu" \
        --seed 68447 --models yolox --reference-source "$bundle/yolox-reference"
    lane convnext classifiers convnext "$bundle/public-classification" convnext_tiny 39367 62861 3600 \
        onnxruntime opencv openvino mnn ncnn litert
    torch_convnext
fi
if [ "$stage" = runtime-recovery ]; then
    detector_log="$out/yolox-four/qualification/yolox-640-ncnn-4t.log"
    if [ -s "$detector_log" ] && grep -Eq 'No module named.*(reviewer_detector_runtime|yolox_runtime)' "$detector_log"; then
        lane yolox-four-retry yolox_retry
    fi
    if [ "$(cat "$out/torch-install.exit")" != 0 ] && grep -q 'No space left on device' "$out/torch-install.log"; then
        mv "$out/torch-install.exit" "$out/torch-install.initial-exit"
        mv "$out/torch-install.log" "$out/torch-install.initial-log"
        if [ -d "$out/torch-overlay" ]; then
            mv "$out/torch-overlay" "$out/torch-overlay.partial"
        fi
        torch_small
        torch_convnext
    fi
fi
progress "$stage complete"
