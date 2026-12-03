#!/bin/sh
# Run the matched CPU or native-GPU vision service, with one device workload at a time.
set -eu

board=$1
lane=$2
session=$3
application=$4
refs=$5
artifact=$6
out=$7
python_cmd=$8
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
dataset="$application/datasets/coco"
graph="$application/models/yolox.onnx"
service="$here/../benchmarks/vision_service.py"
case "$board" in
    pi4) rate=.6; deadline=2000 ;;
    orin) rate=2.4; deadline=450 ;;
    *) exit 2 ;;
esac
case "$lane" in
    cpu)
        groups="ncnn:steady onnxruntime:burst openvino:steady opencv:burst ncnn:burst onnxruntime:steady openvino:burst opencv:steady"
        index=
        ;;
    gpu)
        test "$board" = orin
        groups="tensorrt:steady tensorrt:burst"
        index="${refs%/references}/inputs.json"
        ;;
    *) exit 2 ;;
esac
mkdir -p "$out/$session"
target="$out/$session"
if [ "$lane" = gpu ]; then
    nvpmodel -q > "$target/power-mode.txt"
    grep -q MAXN "$target/power-mode.txt"
fi
status() {
    printf '%s %s\n' "$(date -u '+%FT%TZ')" "$*" > "$target/progress.txt"
}
ready() {
    case "$board" in
        pi4) module=rpi_timing_health ;;
        orin) module=orin_timing_health ;;
    esac
    PYTHONPATH="$here/../benchmarks" "$python_cmd" -B -c "from $module import settle; settle()"
}
case "$session" in
    first) ;;
    repeat)
        reversed=
        for config in $groups; do reversed="$config $reversed"; done
        groups=$reversed
        ;;
    *) exit 2 ;;
esac

# Poll operating conditions throughout the service window. These logs preserve
# thermal and clock behavior without interrupting the request stream.
record_conditions() {
    while :; do
        date -u '+%FT%TZ'
        case "$board" in
            pi4)
                vcgencmd get_throttled || true
                vcgencmd measure_temp || true
                ;;
            orin)
                for path in /sys/class/thermal/thermal_zone*/temp; do cat "$path"; done
                ;;
        esac
        cat /sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq || true
        sleep 15
    done
}

run_configuration() {
    work="$target/$engine-$pattern"
    [ ! -s "$work/summary.json" ] || return 0
    ready || return
    record_conditions > "$work-conditions.txt" 2>&1 &
    monitor=$!
    gpu_monitor=
    if [ "$lane" = gpu ]; then
        tegrastats --interval 1000 > "$work-tegrastats.log" 2>&1 &
        gpu_monitor=$!
    fi
    end_monitoring() {
        kill "$monitor" 2>/dev/null || true
        if [ -n "$gpu_monitor" ]; then kill "$gpu_monitor" 2>/dev/null || true; fi
    }
    trap end_monitoring EXIT
    r=0
    "$python_cmd" -B -u "$service" local "$dataset" "$work" --engine "$engine" --graph "$graph" \
        --threads 4 --requests 600 --rate "$rate" --deadline "$deadline" --pattern "$pattern" \
        "$@" || r=$?
    end_monitoring
    wait "$monitor" 2>/dev/null || true
    trap - EXIT
    return "$r"
}

mkdir -p "$out/qualification"
for config in $groups; do
    engine=${config%:*}
    pattern=${config#*:}
    qa="$out/qualification/$engine"
    if [ ! -s "$qa/complete.json" ]; then
        status "$engine qualification"
        set -- --engine "$engine" --graph "$graph" --reference-source "$refs"
        if [ -n "$index" ]; then set -- "$@" --reference-index "$index"; fi
        case "$engine" in ncnn|tensorrt) set -- "$@" --artifact "$artifact";; esac
        "$python_cmd" -B -u "$service" qualify "$dataset" "$qa" "$@"
    fi
    set --
    case "$engine" in ncnn|tensorrt) set -- --artifact "$artifact";; esac
    status "$engine $pattern"
    run_configuration "$@"
done
status complete
