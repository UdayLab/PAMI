"""Called when PAMI is imported, so that the algorithms need no code of their own to ask for feedback."""

import atexit
import os
import sys
import time


def _afterProgram(started):
    """After ``python -m PAMI.<family>...<Algorithm> inputFile outputFile ...``: only if the result was written."""
    try:
        if len(sys.argv) > 3 and os.path.getmtime(sys.argv[2]) >= started - 2:
            from PAMI import feedback

            feedback.afterRun(os.path.splitext(os.path.basename(sys.argv[0]))[0])
    except Exception:                                      # a question must never spoil a completed run
        pass


def watch():
    """Lets an algorithm that is run from a terminal ask at its end; does nothing anywhere else."""
    command = getattr(sys, "orig_argv", [])
    module = command[command.index("-m") + 1] if "-m" in command[:-1] else ""
    if module.startswith("PAMI.") and module.count(".") >= 3 and not module.startswith("PAMI.extras."):
        atexit.register(_afterProgram, time.time())
