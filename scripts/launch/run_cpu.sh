#!/bin/sh
set -eu

phase=$1
assets=$2
out=$3
guard=$4
board=$5
seed_a=$6
seed_b=$7
shift 7
test "$#" -gt 0
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$out"
progress() { printf '%s %s\n' "$(date -u '+%FT%TZ')" "$*" > "$out/progress.txt"; }

if [ "$phase" = check ]; then
    progress qualification
    python -u "$here/../benchmarks/benchmark.py" check "$assets/models" "$assets/inputs.npz" "$out/qualification" \
        --engines "$@" --setup "$board"
    progress qualified
elif [ "$phase" = run ]; then
    progress session-A
    python -u "$here/../benchmarks/benchmark.py" run "$assets/models" "$assets/inputs.npz" "$out/session-A" \
        --preflight "$out/qualification" --session A --seed "$seed_a" --blocks 4 --warmup 6 --samples 12 \
        --engines "$@" "$guard" --setup "$board"
    progress freeze-selection
    python -u "$here/../analysis/score_cpu.py" freeze "$out/session-A" "$out/locked-plan.json"
    progress session-B
    python -u "$here/../benchmarks/benchmark.py" run "$assets/models" "$assets/inputs.npz" "$out/session-B" \
        --preflight "$out/qualification" --session B --seed "$seed_b" --blocks 4 --warmup 6 --samples 12 \
        --engines "$@" "$guard" --setup "$board"
    progress scoring
    python -u "$here/../analysis/score_cpu.py" score "$out/locked-plan.json" "$out/session-B" "$out/scores.json"
    progress complete
else
    printf 'Unknown benchmark phase: %s\n' "$phase" >&2
    exit 2
fi
