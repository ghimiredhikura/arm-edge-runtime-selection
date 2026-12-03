#!/bin/sh
set -eu
board=$1
study=$2
out=$3
case "$board" in
    pi4) guard=--guard-pi-timing; seed_a=14503; seed_b=71684; seed_app=66383 ;;
    nano) guard=--guard-nano-timing; seed_a=43716; seed_b=52837; seed_app=37960 ;;
    orin) guard=--guard-orin-timing; seed_a=58137; seed_b=66094; seed_app=30716 ;;
    *) exit 2 ;;
esac

mkdir -p "$out"
store() {
    name=$1
    shift
    printf '%s %s\n' "$(date -u '+%FT%TZ')" "$name" > "$out/progress.txt"
    code=0
    "$@" > "$out/$name.log" 2>&1 || code=$?
    printf '%s\n' "$code" > "$out/$name.exit"
}

public_env="$out/cpu-torch"
install_torch() {
    python -m pip install --no-cache-dir --disable-pip-version-check --only-binary=:all: \
        --target "$public_env" --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' || return
    python -m pip install --disable-pip-version-check --only-binary=:all: --no-deps --no-cache-dir \
        --target "$public_env" --index-url https://download.pytorch.org/whl/cpu 'executorch==1.6.0+cpu' || return
    PYTHONPATH="$public_env" python -c 'import torch; from executorch.runtime import Runtime; print(torch.__version__)' || return
    PYTHONPATH="$public_env" python -m pip freeze
}
store extended-runtime-install install_torch
store public-classification env PYTHONPATH="$public_env" sh "$study/scripts/launch/run_public_cpu.sh" \
    "$study/assets/public-classification" "$study/assets/inputs.npz" "$out/public-classification" "$guard" \
    "$board public FP32 CPU classifiers" "$seed_a" "$seed_b"
store detection python -u "$study/scripts/benchmarks/application_board.py" "$board" "$study/assets/applications" \
    "$out/detection" --seed "$seed_app"
if [ -f "$study/scripts/benchmarks/optimization_control.py" ]; then
    store optimization python -u "$study/scripts/benchmarks/optimization_control.py" "$board" "$study/assets" \
        "$out/optimization" --seed "$((seed_app + 9))"
fi
printf '%s complete\n' "$(date -u '+%FT%TZ')" > "$out/progress.txt"
