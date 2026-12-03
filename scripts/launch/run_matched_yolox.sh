#!/bin/sh
set -eu

lane=$1
board=$2
assets=$3
out=$4
prior=$5
artifact=$6
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
python_cmd=${FGCS_BENCH_PYTHON:-python}
case "$board" in
    pi4) seed=36607 ;;
    nano) seed=45971 ;;
    orin) seed=58787 ;;
    *) exit 2 ;;
esac

reference=$("$python_cmd" - "$assets" "$prior" <<'PY'
import hashlib
import json
from pathlib import Path
import re
import sys

assets, prior = map(Path, sys.argv[1:])
meta = json.loads((prior / "qualification/yolox-640-onnxruntime-1t/complete.json").read_text())
for name, key in (("models/yolox.onnx", "graph_sha256"),
                  ("datasets/coco/manifest.json", "dataset_manifest_sha256")):
    if hashlib.sha256((assets / name).read_bytes()).hexdigest() != meta[key]:
        raise SystemExit("Detector inputs differ from the qualified reference")
if meta["count"] != 240 or meta["reference_max_difference"] != 0.0:
    raise SystemExit("Invalid detector reference run")
# Keep compatibility with qualification records that predate the cache-ID field.
cache_id = meta.get("reference_cache_id", "f36ae7381e43e29d7a266e54676567643bd680d9665864d8394422b6748cdd26")
if not isinstance(cache_id, str) or not re.fullmatch(r"[0-9a-f]{64}", cache_id):
    raise SystemExit("Invalid detector reference cache ID")
reference = prior / "reference-cache" / cache_id
if sorted(p.name for p in reference.glob("*.npz")) != ["{:04d}.npz".format(i) for i in range(240)]:
    raise SystemExit("The 240 qualified reference arrays are incomplete")
print(reference)
PY
)
mkdir -p "$out"
case "$lane" in
    cpu) set -- --ncnn-yolox "$artifact" ;;
    gpu)
        test "$board" != pi4
        nvpmodel -q > "$out/power-mode.txt" 2>&1 || true
        tegrastats --interval 1000 > "$out/tegrastats.log" 2>&1 &
        stats=$!
        trap 'kill "$stats" 2>/dev/null || true' EXIT
        set -- --tensorrt-yolox "$artifact"
        if [ -n "${FGCS_NATIVE_REFERENCE:-}" ]; then
            test -s "$FGCS_NATIVE_REFERENCE/complete.json"
            reference="$FGCS_NATIVE_REFERENCE/references"
            set -- "$@" --reference-inputs "$FGCS_NATIVE_REFERENCE/inputs.json"
        fi
        ;;
    *) exit 2 ;;
esac
"$python_cmd" -u "$here/../benchmarks/application_board.py" "$board" "$assets" "$out/measurements" \
    --seed "$seed" --reference-source "$reference" "$@"
