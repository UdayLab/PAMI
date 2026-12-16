"""Run an existing PAMI miner CLI under a process-level time limit."""

import argparse
import os
import signal
import subprocess
import sys

from PAMI._miningTimeout import DEFAULT_TIMEOUT, _seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeout', default=str(DEFAULT_TIMEOUT), metavar='SECONDS|none')
    parser.add_argument('module', help='Fully qualified PAMI miner module')
    parser.add_argument('arguments', nargs=argparse.REMAINDER, help='Existing miner CLI arguments')
    args = parser.parse_args()
    try:
        seconds = None if args.timeout.lower() == 'none' else _seconds(float(args.timeout))
    except ValueError as error:
        parser.error(str(error))
    if not args.module.startswith('PAMI.') or args.module == 'PAMI.__main__':
        parser.error('expected a PAMI miner module')

    # The parent owns this deadline, including interpreter startup and native calls.
    process = subprocess.Popen(
        [sys.executable, '-m', args.module, *args.arguments],
        env=dict(os.environ, PAMI_MINING_TIMEOUT='none'),
        start_new_session=os.name == 'posix',
    )
    try:
        return process.wait(timeout=seconds)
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
