"""Guard Orin CPU timings for changes in operating limits and temperature."""

import json
from pathlib import Path
import time


THERMAL = Path("/sys/class/thermal")
CPU = Path("/sys/devices/system/cpu")
TIMEOUT = 360
START_MILLIC = 55000
LIMIT_MILLIC = 75000
baseline = None


def snapshot():
    zones = [p for p in THERMAL.glob("thermal_zone*") if "cpu" in (p / "type").read_text().lower()]
    cpus = sorted(CPU.glob("cpufreq/policy*"))
    if not zones or not cpus:
        raise RuntimeError("Orin CPU temperature or frequency limits are inaccessible")
    return {
        "temperature_millic": max(int((p / "temp").read_text()) for p in zones),
        "online": (CPU / "online").read_text().strip(),
        "limits_khz": {p.name: int((p / "scaling_max_freq").read_text()) for p in cpus},
        "governors": {p.name: (p / "scaling_governor").read_text().strip() for p in cpus},
    }


def envelope(state):
    return {key: state[key] for key in ("online", "limits_khz", "governors")}


def settle():
    global baseline
    start, healthy_since = time.monotonic(), None
    while time.monotonic() - start < TIMEOUT:
        state = snapshot()
        current = envelope(state)
        if state["temperature_millic"] > START_MILLIC:
            healthy_since = None
        elif healthy_since is None or current != baseline:
            baseline, healthy_since = current, time.monotonic()
        elif time.monotonic() - healthy_since >= 60:
            return
        time.sleep(5)
    raise RuntimeError("Orin did not reach the stable CPU test envelope")


def guarded_call(worker, job, cpus, log, identity):
    if baseline is None:
        raise RuntimeError("Establish the Orin test envelope before timing")
    for attempt in range(1, 4):
        record = dict(identity, attempt=attempt, accepted=False)
        try:
            start = time.monotonic()
            while time.monotonic() - start < TIMEOUT:
                before = snapshot()
                if envelope(before) == baseline and before["temperature_millic"] <= START_MILLIC:
                    break
                time.sleep(5)
            else:
                raise RuntimeError("Orin CPU envelope did not recover")
            record["before"] = before
            record["result"] = worker(job, cpus)
            after = snapshot()
            record["after"] = after
            if envelope(after) != baseline or after["temperature_millic"] >= LIMIT_MILLIC:
                raise RuntimeError("Orin CPU limits or temperature changed during the worker")
            record["accepted"] = True
        except (OSError, ValueError, RuntimeError) as error:
            record["rejection"] = str(error)
        log.write(json.dumps(record, allow_nan=False) + "\n")
        log.flush()
        if record["accepted"]:
            return record["result"], record
        print(f"Orin timing attempt {attempt} rejected: {record['rejection']}", flush=True)
        time.sleep(20)
    raise RuntimeError("Orin timing position did not complete under the declared test envelope")
