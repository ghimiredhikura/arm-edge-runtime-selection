"""Screen original Jetson Nano timing intervals for thermal and CPU-limit changes."""

import json
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


THERMAL = Path('/sys/class/thermal')
CPU = Path('/sys/devices/system/cpu')
CPU_MAX_KHZ = 1_479_000
MAX_START_MILLIC = 50_000
MAX_WINDOW_MILLIC = 70_000
COOLDOWN_SECONDS = 180
INTERVAL_SECONDS = 2
MAX_ATTEMPTS = 3
COOLING_TYPES = ('cpu-balanced', 'cpu-throttle-alert', 'emergency-balanced')


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return path.read_text().strip()


def thermal_paths():
    zones = {read(path / 'type'): path for path in THERMAL.glob('thermal_zone*')}
    cdev = {read(path / 'type'): path for path in THERMAL.glob('cooling_device*')}
    return zones['CPU-therm'] / 'temp', {kind: cdev[kind] / 'cur_state' for kind in COOLING_TYPES}


def snapshot(paths=None):
    temperature, cooling = paths or thermal_paths()
    temp = int(read(temperature))
    online = read(CPU / 'online')
    limits = [int(read(CPU / f'cpu{index}/cpufreq/scaling_max_freq')) for index in range(4)]
    states = {kind: int(read(path)) for kind, path in cooling.items()}
    flags = (
        (1 if online != '0-3' else 0)
        | (2 if any(limit != CPU_MAX_KHZ for limit in limits) else 0)
        | (4 if any(states.values()) else 0)
        | (8 if temp >= MAX_WINDOW_MILLIC else 0)
    )
    return dict(utc=utc(), flags=hex(flags), temperature_millic=temp, online=online,
                cpu_limits_khz=limits, cooling_states=states)


def fresh_flags(state):
    return int(state['flags'], 16)


def start_ok(state):
    return fresh_flags(state) == 0 and state['temperature_millic'] <= MAX_START_MILLIC


def settle(start_seconds=60):
    ready_since = None
    deadline = time.monotonic() + 2 * COOLDOWN_SECONDS
    paths = thermal_paths()
    while time.monotonic() < deadline:
        state = snapshot(paths)
        if start_ok(state):
            ready_since = ready_since or time.monotonic()
            if time.monotonic() - ready_since >= start_seconds:
                return state
        else:
            ready_since = None
        time.sleep(5)
    raise RuntimeError(f'Nano did not settle for {start_seconds} seconds: {state}')


def wait_ready(paths):
    deadline = time.monotonic() + COOLDOWN_SECONDS
    while True:
        state = snapshot(paths)
        if start_ok(state):
            return state
        if time.monotonic() >= deadline:
            raise RuntimeError(f'Nano did not reach the start envelope: {state}')
        time.sleep(5)


def collect_telemetry(paths, stop, samples, errors):
    while not stop.wait(INTERVAL_SECONDS):
        try:
            samples.append(snapshot(paths))
        except (OSError, ValueError) as error:
            errors.append(str(error))


def guarded_call(call, job, cpus, log, identity):
    paths = thermal_paths()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        record = dict(identity, attempt=attempt, accepted=False)
        try:
            record['before'] = wait_ready(paths)
            stop = threading.Event()
            samples, errors = [], []
            thread = threading.Thread(target=collect_telemetry, args=(paths, stop, samples, errors))
            thread.start()
            try:
                result = call(job, cpus)
            finally:
                stop.set()
                thread.join()
            after = snapshot(paths)
            samples.append(after)
            combined = 0
            for state in samples:
                combined |= fresh_flags(state)
            record['after'] = dict(after, flags=hex(combined), instantaneous_flags=after['flags'])
            record['telemetry'] = samples
            record['result'] = result
            if errors or combined:
                record['rejection'] = 'Nano telemetry showed a thermal, CPU-limit or sensor-read event'
                record['telemetry_errors'] = errors
            else:
                record['accepted'] = True
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            record['rejection'] = str(error)
        log.write(json.dumps(record, allow_nan=False) + '\n')
        log.flush()
        if record['accepted']:
            return result, record
        label = ' '.join(str(identity[key]) for key in ('model', 'engine', 'threads'))
        print(f'Invalid attempt {attempt}/{MAX_ATTEMPTS} for {label}: {record["rejection"]}', flush=True)
        if attempt < MAX_ATTEMPTS:
            time.sleep(20)
    raise RuntimeError(f'Could not collect a valid worker for {label}. The current block is incomplete.')
