#!/bin/sh
set -eu

board=$1
study=$2
out=$3
if [ "$board" = orin ] && [ "${FGCS_ORIN_RELEASED:-}" != yes ]; then
    printf 'Set FGCS_ORIN_RELEASED=yes after reserving the Orin for timing.\n' >&2
    exit 2
fi
mkdir -p "$out"
if ! python3 -c 'import tensorrt, numpy; print(tensorrt.__version__); print(numpy.__version__)' >"$out/runtime.txt"; then
    printf 'The installed JetPack Python has no TensorRT/NumPy runtime.\n' >"$out/unavailable.txt"
    exit 1
fi
if command -v nvpmodel >/dev/null; then
    nvpmodel -q >"$out/power-mode.txt" 2>&1 || true
fi
if command -v tegrastats >/dev/null; then
    tegrastats --interval 1000 >"$out/tegrastats.log" 2>&1 &
    stats_pid=$!
    trap 'kill "$stats_pid" 2>/dev/null || true' EXIT
fi
for model in mobilenet_v2 shufflenet_v2_x1_0 resnet18; do
    folder="$out/$model"
    mkdir -p "$folder"
    code=0
    python3 -B "$study/scripts/benchmarks/jetson_trt8.py" check "$study/assets/models/$model.onnx" "$study/assets/inputs.npz" \
        "$study/assets/native-reference/$model.npy" "$folder" >"$folder/check.log" 2>&1 || code=$?
    printf '%s\n' "$code" >"$folder/check.exit"
    if [ "$code" = 0 ]; then
        python3 -B "$study/scripts/benchmarks/jetson_trt8.py" time "$study/assets/models/$model.onnx" "$study/assets/inputs.npz" \
            "$study/assets/native-reference/$model.npy" "$folder" >"$folder/time.log" 2>&1 || code=$?
        printf '%s\n' "$code" >"$folder/time.exit"
    fi
done
