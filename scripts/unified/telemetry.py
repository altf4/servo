"""Run a foreground command with one-second cgroup v2 and GPU measurements.

Usage: python -Bu telemetry.py OUTPUT.csv -- python -Bu main.py train
CPU and memory refer to the entire service cgroup. GPU readings cover the
whole device. For multiple GPUs the same host counters repeat for each index.
Missing fields are empty. A final row records the child's subprocess status.
"""
import csv
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


QUERY = ('index', 'utilization.gpu', 'utilization.memory', 'memory.used',
         'memory.total', 'power.draw', 'temperature.gpu')
FIELDS = ('unix_s', 'elapsed_s', 'phase', 'child_status', 'cpu_usage_usec',
          'cpu_cores', 'memory_current_bytes', 'memory_anon_bytes', 'gpu_index',
          'gpu_util_pct', 'gpu_memory_util_pct', 'gpu_memory_used_mib',
          'gpu_memory_total_mib', 'gpu_power_w', 'gpu_temperature_c')


def cgroup():
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::/'):
            path = Path(line[3:])
            if '..' not in path.parts:
                return Path('/sys/fs/cgroup') / path.relative_to('/')
    return None


def counter(group, name, key=None):
    if group is None:
        return None
    try:
        raw = (group / name).read_text()
        if key is None:
            return int(raw)
        for line in raw.splitlines():
            if line.startswith(key + ' '):
                return int(line.split()[1])
    except (ValueError, OSError):
        pass
    return None


def monitor():
    executable = shutil.which('nvidia-smi') or '/usr/lib/wsl/lib/nvidia-smi'
    command = [executable, '--query-gpu=' + ','.join(QUERY),
               '--format=csv,noheader,nounits', '-l', '1']
    if shutil.which('stdbuf'):
        command = ['stdbuf', '-oL', *command]
    try:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                start_new_session=True)
    except OSError as error:
        print('GPU monitor unavailable', error, file=sys.stderr)
        return None
    os.set_blocking(proc.stdout.fileno(), False)
    return proc


def gpu_rows(proc):
    """Keep only fresh readings. WSL can report unsupported fields as [N/A]."""
    partial = b''
    while proc is not None:
        chunk = proc.stdout.read()
        if chunk == b'':
            print('GPU monitor ended before the child', file=sys.stderr)
            return
        lines = (partial + (chunk or b'')).split(b'\n')
        partial = lines.pop()
        devices = {}
        for raw in lines:
            fields = [v.strip() for v in raw.decode(errors='replace').split(',')]
            if len(fields) != len(QUERY) or not fields[0].isdigit():
                continue
            values = [int(fields[0])]
            for field in fields[1:]:
                try:
                    x = float(field)
                    values.append(x if math.isfinite(x) else None)
                except ValueError:
                    values.append(None)
            devices[values[0]] = values
        yield list(devices.values())


def stop(proc):
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if proc.stdout:
        proc.stdout.close()


def run(output, command):
    with output.open('x', newline='', buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        group = cgroup()
        print('Telemetry cgroup', group, file=sys.stderr)
        gpu = child = None
        pending = []
        def forward(signum, frame):
            if child is None:
                pending.append(signum)
            elif child.returncode is None:
                child.send_signal(signum)

        signals = {s: signal.signal(s, forward) for s in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)}
        try:
            gpu = monitor()
            rows = gpu_rows(gpu)
            start = time.monotonic()
            previous = None

            def sample(phase, status=None):
                nonlocal previous
                now, unix = time.monotonic(), time.time()
                cpu = counter(group, 'cpu.stat', 'usage_usec')
                current = counter(group, 'memory.current')
                anon = counter(group, 'memory.stat', 'anon')
                cores = None
                if cpu is not None:
                    if previous is not None and now > previous[0]:
                        cores = round((cpu - previous[1]) / ((now - previous[0]) * 1e6), 4)
                    previous = now, cpu
                host = [f'{unix:.6f}', f'{now-start:.6f}', phase, status, cpu, cores, current, anon]
                for device in next(rows, None) or [[None] * len(QUERY)]:
                    writer.writerow(host + device)

            sample('start')
            try:
                child = subprocess.Popen(command)
            except OSError as error:
                print('Cannot start command', error, file=sys.stderr)
                code = 127 if isinstance(error, FileNotFoundError) else 126
                sample('exit', code)
                return code
            for signum in pending:
                child.send_signal(signum)
            tick = start + 1
            while True:
                try:
                    code = child.wait(timeout=max(0, tick - time.monotonic()))
                except subprocess.TimeoutExpired:
                    sample('sample')
                    tick += 1
                    if tick <= time.monotonic():
                        tick = time.monotonic() + 1
                else:
                    sample('exit', code)
                    return code
        finally:
            stop(child)
            stop(gpu)
            for s, handler in signals.items():
                signal.signal(s, handler)


if __name__ == '__main__':
    if len(sys.argv) < 4 or sys.argv[2] != '--':
        raise SystemExit(__doc__)
    result = run(Path(sys.argv[1]), sys.argv[3:])
    if result < 0:
        sig = -result
        if sig not in (signal.SIGKILL, signal.SIGSTOP):
            signal.signal(sig, signal.SIG_DFL)
        os.kill(os.getpid(), sig)
    raise SystemExit(result)
