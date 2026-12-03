#!/bin/sh
# Run the common CPU matrix in an activated device environment.
set -eu
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    printf 'Usage: sh scripts/launch/run_core.sh {pi4|nano|orin} [output]\n' >&2
    exit 2
fi
board=$1
case "$board" in
    pi4) guard=--guard-pi-timing; seed_a=61442; seed_b=75211 ;;
    nano) guard=--guard-nano-timing; seed_a=87513; seed_b=96164 ;;
    orin) guard=--guard-orin-timing; seed_a=14051; seed_b=67649 ;;
    *) printf 'Expected pi4, nano, or orin.\n' >&2; exit 2 ;;
esac
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH= cd -- "$here/../.." && pwd)
out="$root/runs/$board/core"
if [ "$#" -eq 2 ]; then
    out=$2
fi
if [ -e "$out" ]; then
    printf 'Use a fresh output directory: %s\n' "$out" >&2
    exit 2
fi
for phase in check run; do
    sh "$here/run_cpu.sh" "$phase" "$root/assets" "$out" "$guard" "$board FP32 CPU" \
        "$seed_a" "$seed_b" onnxruntime opencv openvino mnn ncnn
done
