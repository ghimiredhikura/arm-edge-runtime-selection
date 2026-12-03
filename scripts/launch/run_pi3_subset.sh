#!/bin/sh
set -eu

operator=$1
root=$2
out=$3
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
python="$root/.venv-cpu/bin/python"
assets="$root/assets"
limit=/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq
original=$(cat "$limit")
test "$original" = 1400000
printf '%s\n' "$original" > "$out/original-max-khz.txt"

restore() {
    printf '%s\n' "$original" > "$limit"
    cat "$limit" > "$out/restored-max-khz.txt"
    test "$(cat "$limit")" = "$original"
}
trap restore EXIT
trap 'exit 128' HUP INT TERM

printf '%s\n' 1000000 > "$limit"
test "$(cat "$limit")" = 1000000
cat "$limit" > "$out/test-max-khz.txt"

as_operator() { runuser -u "$operator" -- "$@"; }
progress() { printf '%s %s\n' "$(date -u '+%FT%TZ')" "$*" > "$out/progress.txt"; }
setup='Raspberry Pi 3B+ capped at 1.0 GHz, FP32 CPU'
set -- --models-to-test shufflenet_v2_x1_0 resnet18 \
    --engines onnxruntime opencv openvino mnn ncnn --setup "$setup"

progress power-preflight
as_operator "$python" -B -u - "$here/../benchmarks" > "$out/power-preflight.json" <<'PY'
import json
import sys

sys.path.insert(0, sys.argv[1])
from rpi_timing_health import settle

print(json.dumps(settle(start_seconds=15)))
PY

progress qualification
as_operator "$python" -B -u "$here/../benchmarks/benchmark.py" check "$assets/models" "$assets/inputs.npz" \
    "$out/qualification" "$@"
as_operator "$python" -B - "$out/qualification/qualification.json" <<'PY'
from collections import Counter
import json
from pathlib import Path
import sys

rows = json.loads(Path(sys.argv[1]).read_text())
admitted = Counter((row["model"], row["threads"]) for row in rows if row["passed"])
if set(admitted) != {(model, n) for model in ("shufflenet_v2_x1_0", "resnet18") for n in (1, 4)}:
    raise SystemExit("At least one model and thread count has no qualified paths")
if min(admitted.values()) < 3:
    raise SystemExit("A ranked two-runtime shortlist requires at least three qualified paths per setting")
print("Qualified path counts", dict(admitted), flush=True)
PY

progress session-A
as_operator "$python" -B -u "$here/../benchmarks/benchmark.py" run "$assets/models" "$assets/inputs.npz" \
    "$out/session-A" "$@" --preflight "$out/qualification" --session A --seed 48611 \
    --blocks 4 --warmup 6 --samples 12 --guard-pi-timing
as_operator "$python" -B -u "$here/../analysis/score_cpu.py" freeze "$out/session-A" "$out/locked-plan.json"

progress session-B
as_operator "$python" -B -u "$here/../benchmarks/benchmark.py" run "$assets/models" "$assets/inputs.npz" \
    "$out/session-B" "$@" --preflight "$out/qualification" --session B --seed 92627 \
    --blocks 4 --warmup 6 --samples 12 --guard-pi-timing
as_operator "$python" -B -u "$here/../analysis/score_cpu.py" score \
    "$out/locked-plan.json" "$out/session-B" "$out/scores.json"
progress complete
