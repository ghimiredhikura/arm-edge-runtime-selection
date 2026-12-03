#!/bin/sh
set -eu
board=$1
study=$2
out=$3
case "$board" in
    pi4) seed=75293 ;;
    nano) seed=71984 ;;
    orin)
        test "${FGCS_ORIN_RELEASED:-}" = yes
        seed=41935
        ;;
    *) exit 2 ;;
esac
mkdir -p "$out"
c++ --version > "$out/compiler.txt"
python -m pip install --disable-pip-version-check --only-binary=:all: --no-deps --no-cache-dir \
    --target "$out/overlay" 'apache-tvm==0.27.0.post1' 'apache-tvm-ffi==0.1.16' 'ml-dtypes==0.7.0' \
    > "$out/install.log" 2>&1
export PYTHONPATH="$out/overlay"
python -c 'import tvm; print(tvm.__version__)' > "$out/version.txt"
python -u "$study/scripts/benchmarks/tvm_control.py" "$board" "$study/assets" "$out/control" --seed "$seed"
