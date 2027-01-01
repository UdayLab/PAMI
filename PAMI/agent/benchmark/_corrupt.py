"""A defect on purpose: every run of an algorithm returns changed patterns, as if the algorithm were wrong."""

import contextlib
import json

from PAMI.agent import _execute


@contextlib.contextmanager
def corrupted(change):
    """Within the block, ``change(records)`` replaces the patterns of every run; None changes nothing."""
    if change is None:
        yield
        return
    original = _execute.run

    def run(algorithm, database, parameters, output, *arguments, **keywords):
        result = original(algorithm, database, parameters, output, *arguments, **keywords)
        if result["status"] == "ok" and result["patterns"]:
            with open(output, encoding='utf-8-sig') as file:
                records = change([json.loads(line) for line in file])
            with open(output, "w", encoding='utf-8') as file:
                file.writelines(json.dumps(record) + "\n" for record in records)
            result["patterns"] = len(records)
        return result

    _execute.run = run
    try:
        yield
    finally:
        _execute.run = original
