"""Qualify timing intervals using Raspberry Pi firmware flags."""

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


MAX_START_MILLIC = 50_000
COOLDOWN_SECONDS = 180
POLL_SECONDS = 5
RETRY_DELAY_SECONDS = 20
MAX_ATTEMPTS = 3
FIRMWARE_MASK = 0xF
THERMAL = Path('/sys/class/thermal/thermal_zone0/temp')


class TimingRejected(RuntimeError):
    """The guard rejected all attempts for a scheduled worker."""

    def __init__(self, label, attempted):
        super().__init__(f'Could not collect a valid worker for {label}. The current block is incomplete.')
        self.attempted = attempted


def utc():
    return datetime.now(timezone.utc).isoformat()


def flags(mask):
    output = subprocess.check_output(['vcgencmd', 'get_throttled', hex(mask)],
                                     text=True, timeout=3).strip()
    prefix, _, bits = output.partition('=')
    if prefix != 'throttled':
        raise ValueError(f'Unexpected firmware response: {output!r}')
    return int(bits, 16)


def snapshot(mask):
    status = flags(mask)
    state = dict(utc=utc(), flags=hex(status), temperature_millic=int(THERMAL.read_text()))
    if os.environ.get('FGCS_PI_SWAP_GUARD') == '1':
        state['swap_pages'] = {name: int(value) for name, value in
                               (line.split() for line in Path('/proc/vmstat').read_text().splitlines())
                               if name in {'pswpin', 'pswpout'}}
        state['memory_available_kib'] = next(
            int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
            if line.startswith('MemAvailable:'))
    return state


def start_ok(state):
    return int(state['flags'], 16) & FIRMWARE_MASK == 0 and state['temperature_millic'] <= MAX_START_MILLIC


def wait_ready():
    """Wait for a cool board and reset the separate window of recent event flags."""
    deadline = time.monotonic() + COOLDOWN_SECONDS
    while True:
        state = snapshot(0x10)
        if start_ok(state):
            start = snapshot(FIRMWARE_MASK)
            if start_ok(start):
                return start
        if time.monotonic() >= deadline:
            raise RuntimeError(f'Board did not reach the start envelope: {state}')
        time.sleep(POLL_SECONDS)


def settle(start_seconds=60):
    steady_since = None
    deadline = time.monotonic() + 2 * COOLDOWN_SECONDS
    snapshot(FIRMWARE_MASK)
    while time.monotonic() < deadline:
        current = snapshot(FIRMWARE_MASK)
        if start_ok(current) and fresh_flags(current) == 0:
            steady_since = steady_since or time.monotonic()
            if time.monotonic() - steady_since >= start_seconds:
                return current
        else:
            steady_since = None
        time.sleep(POLL_SECONDS)
    raise RuntimeError(f'Board did not settle for {start_seconds} seconds: {current}')


def fresh_flags(state):
    return int(state['flags'], 16) & (FIRMWARE_MASK | FIRMWARE_MASK << 16)


def exhausted_worker(rows, position_keys):
    """Return the terminal failed attempts for one position, including legacy logs."""
    if not rows:
        return []
    limit = rows[-1].get('attempt_limit', MAX_ATTEMPTS)
    if limit not in (2, MAX_ATTEMPTS) or len(rows) < limit:
        return []
    last = rows[-limit:]
    position = tuple(last[0][key] for key in position_keys)
    if any(row['accepted'] or 'before' not in row or row['attempt'] != number or
           row.get('attempt_limit', MAX_ATTEMPTS) != limit or
           tuple(row[key] for key in position_keys) != position
           for number, row in enumerate(last, 1)):
        return []
    return last


def guarded_call(call, job, cpus, log, identity):
    """Retry a rejected position only for predeclared validity failures."""
    limit = int(os.environ.get('FGCS_PI_TIMING_ATTEMPTS', MAX_ATTEMPTS))
    if limit not in (2, MAX_ATTEMPTS):
        raise ValueError('Expected two or three attempts for a timing position')
    attempted = 0
    for attempt in range(1, limit + 1):
        record = dict(identity, attempt=attempt, attempt_limit=limit, accepted=False)
        try:
            record['before'] = wait_ready()
            attempted += 1
            result = call(job, cpus)
            record['result'] = result
            record['after'] = snapshot(FIRMWARE_MASK)
            if fresh_flags(record['after']):
                record['rejection'] = 'Firmware power or thermal event within the worker interval'
            elif record['before'].get('swap_pages') != record['after'].get('swap_pages'):
                record['rejection'] = 'Swap activity within the worker interval'
            else:
                record['accepted'] = True
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            record['rejection'] = str(error)
        log.write(json.dumps(record, allow_nan=False) + '\n')
        log.flush()
        if record['accepted']:
            return result, record
        label = ' '.join(str(identity[key]) for key in ('model', 'engine', 'threads'))
        print(f'Invalid attempt {attempt}/{limit} for {label}: {record["rejection"]}', flush=True)
        if attempt < limit:
            time.sleep(RETRY_DELAY_SECONDS)
    raise TimingRejected(label, attempted == limit)
