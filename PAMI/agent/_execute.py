"""Execution: run one registered PAMI algorithm on a database, with limits, in a separate Python process.

Only algorithms of the registry can be run, and their arguments are matched against the constructor's parameters, so
that no code written by a language model is executed. The child process writes the patterns to an artifact file in a
normalised form, one JSON object per line ``{"items": [...], "values": [...]}``, with the items sorted, and prints a
summary. The parent samples the resident memory of the child every 50 ms and stops it when it exceeds the memory
limit, or when it runs longer than the time limit; the result then says why the run stopped.
"""

import json
import subprocess
import sys
import time

from PAMI import constraints
from PAMI.agent._registry import registry
from PAMI.assistant._environment import samePAMI


class ExecutionError(ValueError):
    """The run cannot start: the algorithm is unknown or unavailable, or its parameters do not match."""


_CHILD = r"""
import contextlib, importlib, io, json, re, sys, time, warnings
warnings.simplefilter("ignore")
spec = json.loads(sys.argv[1])
module, name = spec["algorithm"].rsplit(".", 1)
POINT = re.compile(r"Point\([^)]*\)")
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

def items(key):
    if isinstance(key, (tuple, list, frozenset, set)):
        out = []
        for x in key:
            out += POINT.findall(str(x)) or [str(x).strip()]
        return sorted(out)
    text = str(key)
    return sorted(POINT.findall(text) or [x for x in re.split(r"[\t ]+", text.strip()) if x])

def values(value):
    out = []
    for x in (value if isinstance(value, (list, tuple)) else [value]):
        if isinstance(x, bool):
            continue
        if isinstance(x, (int, float)):
            out.append(x)
        elif isinstance(x, str):
            out += [float(y) for y in NUMBER.findall(x)]
        elif hasattr(x, "__float__") and not isinstance(x, (set, frozenset, dict)):
            out.append(float(x))
    return out

summary = {}
try:
    cls = getattr(importlib.import_module(module), name)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        miner = cls(**spec["arguments"])
        started = time.perf_counter()
        miner.mine()
        seconds = time.perf_counter() - started
    patterns = miner.getPatterns()
    pairs = patterns.items() if isinstance(patterns, dict) else patterns
    count = 0
    with open(spec["output"], "w") as file:
        for key, value in pairs:
            file.write(json.dumps({"items": items(key), "values": values(value)}) + "\n")
            count += 1
    summary = {"status": "ok", "patterns": count, "seconds": round(seconds, 6)}
    for getter, key in (("getNumberOfCandidates", "candidates"), ("getMemoryRSS", "memoryRSS"),
                        ("getMemoryUSS", "memoryUSS"), ("getRuntime", "reportedRuntime")):
        if hasattr(miner, getter):
            try:
                summary[key] = getattr(miner, getter)()
            except Exception:
                pass
except BaseException as error:
    summary = {"status": "error", "error": type(error).__name__, "message": str(error)[:500]}
print("@@" + json.dumps(summary, default=str))
"""


def arguments(entry, database, parameters, sep="\t", timeout=None, memoryLimitMB=None):
    """The keyword arguments of the algorithm's constructor.

    Raises
    ------
    ExecutionError
        If a required parameter has no value, a parameter is not one of the algorithm's, or a value violates the
        algorithm's validity constraints (:func:`PAMI.constraints.check`).
    """
    names = {p["name"]: p for p in entry["parameters"]}
    given = dict(parameters)
    unknown = sorted(set(given) - set(names))
    if unknown:
        raise ExecutionError(f"{entry['name']} has no parameter(s) {unknown}; its parameters are {sorted(names)}")
    result = {}
    if "iFile" in names:
        result["iFile"] = str(database)
    if "sep" in names:
        result["sep"] = sep
    result.update(given)
    if timeout and "timeout" in names:
        result["timeout"] = int(timeout)
    if memoryLimitMB and "memoryLimitMB" in names:
        result["memoryLimitMB"] = int(memoryLimitMB)
    missing = [name for name, p in names.items() if p["required"] and name not in result]
    if missing:
        raise ExecutionError(f"{entry['name']} needs a value for {missing}")
    try:
        constraints.check(entry["id"], **result)
    except constraints.InvalidParameterError as error:
        raise ExecutionError(str(error)) from None
    return result


def run(algorithm, database, parameters, output, sep="\t", timeout=300, memoryLimitMB=4096, poll=0.05):
    """Run ``algorithm`` (a registry id) on ``database`` and write its patterns to ``output``.

    Returns
    -------
    dict
        ``status`` (ok, error, timeout or memory), the number of patterns, the runtime measured around ``mine()``,
        the peak resident memory of the process in MB, the wall time, and the miner's own statistics (candidates,
        memoryRSS, reportedRuntime) when it reports them; for an error, its type and message.

    Raises
    ------
    ExecutionError
        If the algorithm is not in the registry, cannot be imported here, or its parameters do not match.
    """
    import psutil

    entries = registry()
    if algorithm not in entries:
        raise ExecutionError(f"{algorithm!r} is not a registered PAMI algorithm")
    entry = entries[algorithm]
    if not entry["available"]:
        raise ExecutionError(f"{entry['name']} cannot run here: {entry['error']}")
    spec = {"algorithm": algorithm, "output": str(output),
            "arguments": arguments(entry, database, parameters, sep, timeout, memoryLimitMB)}
    started = time.time()
    process = subprocess.Popen([sys.executable, "-c", _CHILD, json.dumps(spec)], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, env=samePAMI())
    watched = psutil.Process(process.pid)
    peak, stopped = 0, None
    while process.poll() is None:
        try:
            rss = watched.memory_info().rss + sum(child.memory_info().rss for child in watched.children(True))
            peak = max(peak, rss)
        except psutil.Error:
            pass
        if memoryLimitMB and peak > memoryLimitMB * 2 ** 20:
            stopped = "memory"
        elif timeout and time.time() - started > timeout:
            stopped = "timeout"
        if stopped:
            for child in watched.children(True):
                child.kill()
            process.kill()
            break
        time.sleep(poll)
    stdout, stderr = process.communicate()
    wall = round(time.time() - started, 3)
    base = {"algorithm": algorithm, "database": str(database), "parameters": dict(parameters),
            "peakMemoryMB": round(peak / 2 ** 20, 1), "wallSeconds": wall, "output": str(output)}
    if stopped == "memory":
        return dict(base, status="memory", message=f"stopped: more than {memoryLimitMB} MB of memory")
    if stopped == "timeout":
        return dict(base, status="timeout", message=f"stopped: longer than {timeout} s")
    marked = [line for line in stdout.splitlines() if line.startswith("@@")]
    if not marked:
        lines = stderr.strip().splitlines()
        return dict(base, status="error", error="crash", message=lines[-1][:500] if lines else "no output")
    return dict(base, **json.loads(marked[-1][2:]))


def readPatterns(path):
    """{tuple(items): [values]} of a pattern artifact."""
    patterns = {}
    with open(path) as file:
        for line in file:
            record = json.loads(line)
            patterns[tuple(record["items"])] = record["values"]
    return patterns


def patternCount(path):
    with open(path) as file:
        return sum(1 for _ in file)


__all__ = ["ExecutionError", "arguments", "patternCount", "readPatterns", "run"]
