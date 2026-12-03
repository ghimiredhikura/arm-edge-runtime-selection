#!/bin/sh
set -eu

operator=$1
root=$2
out=$3
phase=$4
limit=/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq
original=$(cat "$limit")
printf '%s\n' "$original" > "$out/pi3-$phase-original-max-khz.txt"
restore() {
    printf '%s\n' "$original" > "$limit"
    cat "$limit" > "$out/pi3-$phase-restored-max-khz.txt"
}
trap restore EXIT
trap 'exit 128' HUP INT TERM
printf '%s\n' 1000000 > "$limit"
test "$(cat "$limit")" = 1000000
cat "$limit" > "$out/pi3-$phase-test-max-khz.txt"
runuser -u "$operator" -- env PATH="$root/.venv-cpu/bin:$PATH" \
    sh "$root/scripts/launch/run_cpu.sh" "$phase" "$root/assets" "$out" --guard-pi-timing \
    'Raspberry Pi 3B+ FP32 CPU, temporary 1.0 GHz maximum' 55173 19486 \
    onnxruntime opencv openvino mnn ncnn
