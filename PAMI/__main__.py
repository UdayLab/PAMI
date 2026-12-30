"""Run an existing PAMI miner CLI under process-level time and memory limits."""

import argparse
import os
import signal
import subprocess
import sys
import threading
from time import monotonic

from PAMI._miningTimeout import DEFAULT_TIMEOUT, _MEMORY_INTERVAL, _memory_limit, _seconds


def main():
    parser = argparse.ArgumentParser(prog="python -m PAMI", description=__doc__)
    parser.add_argument('--timeout', default=str(DEFAULT_TIMEOUT), metavar='SECONDS|none',
                        help=f'Maximum wall-clock time of the miner process in seconds, or none for no limit '
                             f'(default: {DEFAULT_TIMEOUT:g})')
    parser.add_argument('--memory-limit-mb', type=float, metavar='MiB',
                        help='Maximum resident memory of the miner process in MiB (default: no limit)')
    parser.add_argument('module', help='Fully qualified PAMI miner module')
    parser.add_argument('arguments', nargs=argparse.REMAINDER, help='Existing miner CLI arguments')
    args = parser.parse_args()
    try:
        seconds = None if args.timeout.lower() == 'none' else _seconds(float(args.timeout))
        memory = _memory_limit(args.memory_limit_mb)
    except ValueError as error:
        parser.error(str(error))
    if not args.module.startswith('PAMI.') or args.module == 'PAMI.__main__':
        parser.error('expected a PAMI miner module')

    if os.name == 'posix' and threading.current_thread() is threading.main_thread():
        # a terminated wrapper must not leave its miner running: SystemExit runs the finally block below
        signal.signal(signal.SIGTERM, lambda number, frame: sys.exit(128 + number))

    # The parent owns this deadline, including interpreter startup and native calls.
    process = subprocess.Popen(
        [sys.executable, '-m', args.module, *args.arguments],
        env=dict(os.environ, PAMI_MINING_TIMEOUT='none'),
        start_new_session=os.name == 'posix',
    )
    try:
        if memory is None:
            return process.wait(timeout=seconds)
        import psutil
        deadline = None if seconds is None else monotonic() + seconds
        try:
            child = psutil.Process(process.pid)
            while process.poll() is None:
                if child.memory_info().rss > memory * 1024**2:
                    print(f'{args.module} exceeded its {memory:g} MiB RSS limit', file=sys.stderr)
                    return 125
                interval = _MEMORY_INTERVAL
                if deadline is not None:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(process.args, seconds)
                    interval = min(interval, remaining)
                try:
                    return process.wait(timeout=interval)
                except subprocess.TimeoutExpired:
                    continue
        except psutil.NoSuchProcess:
            pass
        return process.wait()
    except subprocess.TimeoutExpired:
        print(f'{args.module} exceeded its {seconds:g}-second timeout', file=sys.stderr)
        return 124
    finally:
        if process.poll() is None:
            if os.name == 'posix':
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            process.wait()


if __name__ == '__main__':
    sys.exit(main())
