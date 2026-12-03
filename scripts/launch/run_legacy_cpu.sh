#!/bin/sh
set -eu

board=$1
study=$2
out=$3
inputs=$4
case "$board" in
    pi4) guard=--guard-pi-timing; a=25341; b=83991 ;;
    pi3) guard=--guard-pi-timing; a=37549; b=57073 ;;
    nano) guard=--guard-nano-timing; a=49459; b=48511 ;;
    orin) test "${FGCS_ORIN_RELEASED:-}" = yes; guard=--guard-orin-timing; a=89327; b=29611 ;;
    *) exit 2 ;;
esac
here=$(CDPATH= cd -- "$(dirname -- "$0")/../benchmarks" && pwd)
kits="$study/kits"
cache="$out/kits"
mkdir -p "$cache"

step() {
    name=$1
    shift
    code=0
    printf '%s %s\n' "$(date -u '+%FT%TZ')" "$name" > "$out/progress.txt"
    "$@" > "$out/$name.log" 2>&1 || code=$?
    printf '%s\n' "$code" > "$out/$name.exit"
}

build_tengine() {
    mkdir -p "$cache/tengine"
    tar -xzf "$kits/tengine-lite-v1.5.tar.gz" -C "$cache/tengine" --strip-components=1 || return
    if ! command -v cmake >/dev/null; then
        python -m pip install --disable-pip-version-check --only-binary=:all: --target "$cache/cmake" \
            'cmake==4.4.5' || return
        export PYTHONPATH="$cache/cmake${PYTHONPATH:+:$PYTHONPATH}"
        export PATH="$cache/cmake/bin:$PATH"
    fi
    cmake -S "$cache/tengine" -B "$cache/tengine/build" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DTENGINE_BUILD_EXAMPLES=OFF -DTENGINE_BUILD_BENCHMARK=OFF || return
    cmake --build "$cache/tengine/build" --parallel 2 || return
    FGCS_TENGINE_LIBRARY=$(find "$cache/tengine/build" -name 'libtengine-lite.so' -type f -print -quit)
    export FGCS_TENGINE_LIBRARY
    test -n "$FGCS_TENGINE_LIBRARY"
}

build_paddle() {
    mkdir -p "$cache/paddle"
    tar -xzf "$kits/inference_lite_lib.armlinux.armv8.gcc.with_extra.tar.gz" -C "$cache/paddle" --strip-components=1 || return
    sdk="$cache/paddle/cxx"
    export FGCS_PADDLE_LIBRARY="$cache/paddle-bridge.so"
    c++ -O2 -std=c++14 -shared -fPIC "$here/paddle_lite_bridge.cpp" -I"$sdk/include" \
        -L"$sdk/lib" -Wl,-rpath,"$sdk/lib" -lpaddle_light_api_shared -o "$FGCS_PADDLE_LIBRARY"
}

setup_armnn() {
    mkdir -p "$cache/armnn"
    tar -xzf "$kits/MULTI_ISA-GCC11-ArmNN+ACL-linux-armv8a.tar.gz" -C "$cache/armnn" || return
    export LD_LIBRARY_PATH="$cache/armnn:$cache/armnn/delegate${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export FGCS_ARMNN_DELEGATE="$cache/armnn/delegate/libarmnnDelegate.so"
    test -s "$FGCS_ARMNN_DELEGATE" && sha256sum "$cache/armnn/libarm_compute.so" "$FGCS_ARMNN_DELEGATE"
}

step tengine-build build_tengine
step paddle-build build_paddle
step armnn-setup setup_armnn

suite() {
    name=$1
    assets=$2
    model_list=$3
    shift 3
    evidence="$out/$name"
    mkdir -p "$evidence"
    python -u "$here/benchmark.py" check "$assets/models" "$inputs" "$evidence/qualification" \
        --setup "$board $name Float32 CPU" --models-to-test $model_list --engines "$@" || return
    if [ "$board" = pi3 ]; then
        python -B -u "$here/pi3_timing.py" "$evidence" "$assets/models" "$inputs" "$a" "$b" \
            --setup "$board $name Float32 CPU" --models-to-test $model_list --engines "$@"
        return
    fi
    for session in A B; do
        seed=$a
        if [ "$session" = B ]; then seed=$b; fi
        python -u "$here/benchmark.py" run "$assets/models" "$inputs" "$evidence/session-$session" \
            --setup "$board $name Float32 CPU" --models-to-test $model_list --engines "$@" \
            --session "$session" --seed "$seed" --preflight "$evidence/qualification" \
            --blocks 4 --warmup 6 --samples 12 "$guard" || return
    done
}

anchors="mobilenet_v2 shufflenet_v2_x1_0 resnet18"
if [ "$board" = pi3 ]; then
    anchors=mobilenet_v2
fi
step original-anchors suite original-anchors "$study/anchors" "$anchors" onnxruntime tengine paddle_lite
step armnn-classifier suite armnn-classifier "$study/armnn" mobilenet_v3_small onnxruntime litert armnn
printf '%s complete\n' "$(date -u '+%FT%TZ')" > "$out/progress.txt"
