"""Execution: run one registered PAMI algorithm on a database, with limits, in a separate Python process.

Only algorithms of the registry can be run, and their arguments are matched against the constructor's parameters, so
that no code written by a language model is executed. The child process writes the patterns to an artifact file in a
normalised form, one JSON object per line ``{"items": [...], "values": [...]}``, with the items sorted, and prints a
summary. The elements of a sequential pattern are its itemsets in their order, each written as its sorted items joined
by a space; an association rule is written as the antecedent, ``=>`` and the consequent; and a pattern of a data
stream has the additional element ``window <start>-<end>``. The parent samples the resident memory of the child every
50 ms and stops it when it exceeds the memory limit, or when it runs longer than the time limit; the result then says
why the run stopped. The output of the child goes to temporary files in the folder of the artifact, so that a child
that prints much is never blocked by a full pipe.
"""

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PAMI import constraints
from PAMI._parameterNames import ALIASES, DATABASE_PARAMETERS
from PAMI._thresholds import _plain
from PAMI.agent._profile import detectSeparator
from PAMI.agent._registry import registry
from PAMI.assistant._environment import samePAMI


class ExecutionError(ValueError):
    """The run cannot start: the algorithm is unknown or unavailable, or its parameters do not match."""


# DATABASE_PARAMETERS: the names of the constructor parameter that takes the input database, the canonical iFile and
# its deprecated aliases (inputFile, iFile1, datapath, file_path, filePath), which a specification may not set either


_CHILD = r"""
import ast, contextlib, importlib, io, json, re, sys, time, warnings
warnings.simplefilter("ignore")
spec = json.loads(sys.argv[1])
module, name = spec["algorithm"].rsplit(".", 1)
# a point, with what is written directly before and after it: the region of a fuzzy item, Point(0 1).Low, or the time of
# an event, (3,Point(0 1).Low)
POINT = re.compile(r"(?:[^\s(),]|\((?:[^()]|\([^()]*\))*\))+")
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

def items(key):
    if spec["form"] == "sequence":
        return sequence(key)
    if spec["form"] == "rules":
        return [*map(str, key[0]), "=>", *map(str, key[1])]
    if isinstance(key, (tuple, list, frozenset, set)):
        out = []
        for x in key:
            out += points(str(x)) or [str(x).strip()]
        return sorted(out)
    text = str(key)
    return sorted(points(text) or [x for part in re.split(spec["split"], text) if part.strip()
                                          for x in words(part.strip())])

known = set()

def points(text):
    return POINT.findall(text) if "Point(" in text else []

def inDatabase(text):
    # an item, also as an event with its time, (3,whole milk.Low), or with the region that the miner has computed
    event = re.fullmatch(r"\([-+\d]+,(.*)\)", text)
    text = event.group(1) if event else text
    return text in known or re.sub(r"\.[LMH]$", "", text) in known

def words(part):
    # most miners join the items of a pattern by a tab and some by a space, which an item may contain as well: the
    # words are put together to the items that the database holds
    if " " not in part:
        return [part]
    if not known:
        with open(spec["database"], encoding="utf-8-sig", errors="replace") as file:
            for line in file:
                known.update(x.strip() for x in re.split(spec["split"] + "|:", line))
        known.update([re.sub(r"\([^()]*\)$", "", x) for x in known])                    # item(probability)
        known.add("")
    if inDatabase(part):
        return [part]
    left, out = part.split(), []
    while left:
        size = next((n for n in range(len(left), 0, -1) if inDatabase(" ".join(left[:n]))), 1)
        out.append(" ".join(left[:size]))
        left = left[size:]
    return out

def sequence(key):
    # a sequential pattern ends each of its itemsets with -1 or a colon
    if isinstance(key, str):
        key = ast.literal_eval(key) if key[:1] in ("(", "[") else \
            [x for part in re.split(spec["split"], key) if part.strip() for x in words(part.strip())]
    itemsets = [[]]
    for x in map(str, key):
        if x in ("-1", "-2", ":"):
            itemsets.append([])
        else:
            itemsets[-1].append(x)
    return [" ".join(sorted(itemset)) for itemset in itemsets if itemset]

def values(value):
    out = []
    for x in (sorted(value) if isinstance(value, (set, frozenset)) else value if isinstance(value, (list, tuple))
              else [value]):
        if isinstance(x, bool):
            continue
        if isinstance(x, (list, tuple, set, frozenset)):      # such as the time-intervals of a local periodic pattern
            if spec["nested"]:
                out += values(x)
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
        miner.mine(**spec.get("mine", {}))
        seconds = time.perf_counter() - started
    # every algorithm returns its patterns with getPatterns(); the subgraph miners (GSpan, TKG) key a subgraph by the
    # tuple of its "v" and "e" lines
    patterns = miner.getPatterns()
    pairs = patterns.items() if isinstance(patterns, dict) else patterns
    if spec["form"] == "windows":
        pairs = [((*items(pattern), "window %s-%s" % window), utility)
                 for window, found in patterns.items() for pattern, utility in found]
    count = 0
    with open(spec["output"], "w") as file:
        for key, value in pairs:
            record = {"items": items(key), "values": values(value)}
            if spec.get("keepKeys"):       # the pattern as the algorithm writes it: the order of a sequence matters
                record["key"] = [str(x) for x in key] if isinstance(key, (tuple, list)) else str(key)
            file.write(json.dumps(record) + "\n")
            count += 1
    summary = {"status": "ok", "patterns": count, "seconds": round(seconds, 6)}
    try:                                   # the names of the measures, from the data frame of a few patterns
        if isinstance(patterns, dict) and hasattr(miner, "_finalPatterns") and miner._finalPatterns is patterns:
            miner._finalPatterns = dict(list(patterns.items())[:2])
        elif count > 100000:
            raise ValueError("too many patterns for a data frame")
        with contextlib.redirect_stdout(io.StringIO()):
            summary["columns"] = [str(name) for name in miner.getPatternsAsDataFrame().columns]
    except Exception:
        pass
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


def form(entry):
    """How an algorithm writes a pattern: ``sequence``, ``rules``, ``windows`` (a data stream) or ``items``."""
    if entry["family"] in ("sequentialPattern", "multipleMinimumSupportBasedSequentialPattern",
                           "georeferencedFrequentSequencePattern", "sequentialSpatialPattern"):
        return "sequence"
    return {"AssociationRules": "rules", "highUtilityPatternsInStreams": "windows"}.get(entry["family"], "items")


def canonicalParameters(entry, parameters):
    """``parameters`` with every deprecated name that the algorithm accepts replaced by its canonical name.

    The names come from the registry's ``aliases`` of the constructor and of ``mine()``, so that, for example,
    ``period`` becomes ``maxPer`` for PPPGrowth and ``minsup`` becomes ``minSup`` for Muse, whereas ``k`` stays
    ``k`` for a top-k miner and becomes ``numRegions`` only for a fuzzy miner. A name of
    :data:`PAMI._parameterNames.ALIASES` whose canonical name is a parameter of the algorithm is replaced as well,
    so that ``period`` also becomes ``maxPer`` for PFPGrowth, which never had a parameter of that name. A name that
    is not an alias, and a deprecated name of the input database, which :func:`arguments` rejects, are kept.
    """
    aliases = dict(entry.get("aliases", {}).get("mine", {}))
    aliases.update(entry.get("aliases", {}).get("__init__", {}))
    known = {p["name"] for p in entry["parameters"] + entry.get("mineParameters", [])}
    aliases.update({old: new for old, new in ALIASES.items() if new in known and old not in known})
    return {(name if name in DATABASE_PARAMETERS or name in known else aliases.get(name, name)): value
            for name, value in parameters.items()}


def mineArguments(entry, parameters):
    """The arguments of ``mine()`` among ``parameters``: those named by the registry's ``mineParameters`` of the
    algorithm and not by its constructor, such as ``minSup`` of Muse. :func:`arguments` checks them together with the
    arguments of the constructor, and :func:`run` passes them to ``mine()``.
    """
    names = {p["name"] for p in entry["parameters"]}
    ofMine = {p["name"] for p in entry.get("mineParameters", [])} - names
    return {name: _plain(value) for name, value in parameters.items() if name in ofMine}


#: parameters that name another file, whose items the algorithm splits at the same ``sep`` as those of the database
SECOND_FILES = ("nFile", "wFile", "MIS")


def separatorOf(entry, parameters, sep):
    """The separator that the algorithm must be given, so that it also reads the second file, such as that of the neighbours.

    An algorithm has one ``sep`` for all of its files. In a sequence database the items are always separated by white
    space, and ``sep`` is only that of the neighbours. In another database both files must agree: with the wrong separator
    every line of the second file would be one item, and patterns would be missing without a warning.

    Raises
    ------
    ExecutionError
        If a second file is written with another separator than the database.
    """
    for name in SECOND_FILES:
        path = Path(str(parameters.get(name) or ""))
        if not path.is_file() or path.suffix.lower() not in ("", ".txt", ".csv", ".tsv"):
            continue
        with open(path, encoding="utf-8", errors="replace") as file:
            lines = [line for _, line in zip(range(1000), file) if line.strip()]
        found = detectSeparator(lines)
        divides = lambda mark: any(mark in line.strip() for line in lines)
        if found == sep or not divides(found) or (divides(sep) and sep != " "):
            continue
        if entry["database"] == "sequence" or form(entry) == "sequence":
            return found
        names = {"\t": "a tab", " ": "a space", ",": "a comma"}
        raise ExecutionError(f"the items of the database are separated by {names.get(sep, repr(sep))}, but those of {name} "
                             f"by {names[found]}; write both files with the same separator")
    return sep


def checkSequences(entry, database):
    """Refuse a file of sequences whose itemsets are separated by a colon, unless the algorithm reads this format.

    Every miner of sequences reads ``a b -1 c -2``. Files of earlier versions of PAMI hold ``a b:c`` instead, which only
    PrefixSpan reads; another miner would take ``b:c`` for one item, and return wrong patterns without a warning.

    Raises
    ------
    ExecutionError
        If the algorithm cannot read the file.
    """
    if form(entry) != "sequence" or entry["name"] == "PrefixSpan" or not Path(str(database)).is_file():
        return
    with open(database, encoding="utf-8", errors="replace") as file:
        lines = [line.split() for _, line in zip(range(1000), file) if line.strip()]
    if lines and not any("-1" in line for line in lines) and sum(":" in "".join(line) for line in lines) > len(lines) / 2:
        raise ExecutionError(f"{entry['name']} does not read sequences whose itemsets are separated by a colon, such as "
                             "a b:c; write them as a b -1 c -1 -2, or use PrefixSpan")


def arguments(entry, database, parameters, sep="\t", timeout=None, memoryLimitMB=None):
    """The keyword arguments of the algorithm's constructor.

    The database is given to the constructor parameter ``iFile``, which every algorithm that reads a database has,
    and the separator to ``sep``; neither may be set by ``parameters``, also not by a deprecated name of ``iFile``
    (:data:`DATABASE_PARAMETERS`), so that a specification cannot make the algorithm read another file than the
    profiled and validated database. A parameter given by a deprecated name that the algorithm still accepts (the
    registry's ``aliases``, such as ``period`` of PPPGrowth) is passed by its canonical name (``maxPer``). The
    parameters that are arguments of ``mine()`` (:func:`mineArguments`), such as the thresholds of Muse, are checked
    here as well but are not returned.

    Raises
    ------
    ExecutionError
        If ``parameters`` sets the database or the separator, a required parameter of the constructor or of
        ``mine()`` has no value, a parameter is not one of the algorithm's, or a value violates the algorithm's
        validity constraints (:func:`PAMI.constraints.check`).
    """
    names = {p["name"]: p for p in entry["parameters"]}
    parameters = canonicalParameters(entry, parameters)
    ofMine = mineArguments(entry, parameters)
    mineNames = {p["name"]: p for p in entry.get("mineParameters", []) if p["name"] not in names}
    # NumPy numbers as Python numbers, as the algorithms read them, so that the run can pass them as JSON
    given = {name: _plain(value) for name, value in parameters.items() if name not in ofMine}
    reserved = sorted(name for name in given if name in DATABASE_PARAMETERS or name == "sep")
    if reserved:
        raise ExecutionError(f"the parameters may not set {reserved}: the database and its separator are those of "
                             "the experiment")
    unknown = sorted(set(given) - set(names))
    if unknown:
        known = f" and the arguments of mine() {sorted(mineNames)}" if mineNames else ""
        raise ExecutionError(f"{entry['name']} has no parameter(s) {unknown}; its parameters are {sorted(names)}"
                             + known)
    checkSequences(entry, database)
    result = {}
    fileParameter = next((name for name in names if name in DATABASE_PARAMETERS), None)
    if fileParameter:
        result[fileParameter] = str(database)
    if "sep" in names:
        result["sep"] = separatorOf(entry, given, sep)
    result.update(given)
    # the limits are passed as floats: int() would turn a limit below 1 into 0, which the constructors reject
    if timeout is not None and "timeout" in names:
        result["timeout"] = float(timeout)
    if memoryLimitMB is not None and "memoryLimitMB" in names:
        result["memoryLimitMB"] = float(memoryLimitMB)
    missing = [name for name, p in names.items() if p["required"] and name not in result]
    missing += [name for name, p in mineNames.items() if p["required"] and name not in ofMine]
    if missing:
        raise ExecutionError(f"{entry['name']} needs a value for {missing}")
    try:
        constraints.check(entry["id"], mine=ofMine or None, **result)
    except constraints.InvalidParameterError as error:
        raise ExecutionError(str(error)) from None
    return result


def run(algorithm, database, parameters, output, sep="\t", timeout=300, memoryLimitMB=4096, poll=0.05,
        keepKeys=False, cancelled=None):
    """Run ``algorithm`` (a registry id) on ``database`` and write its patterns to ``output``.

    With ``keepKeys``, every record of ``output`` also holds ``key``, the pattern as the algorithm writes it. The result
    holds ``columns``, the names of the columns of the data frame of the algorithm. ``cancelled``, a function without arguments, is
    called at every poll; when it returns True the run is stopped with the status cancelled.

    Returns
    -------
    dict
        ``status`` (ok, error, timeout, memory or cancelled), the number of patterns, the runtime of ``mine()``, the
        peak resident memory of the process in MB, the wall time, and the miner's own statistics (candidates,
        memoryRSS, reportedRuntime) when it reports them; for an error, its type and message. A run is stopped by the
        time or memory limit either by the watchdog of this process or by the miner's own limit (a ``MemoryError`` or
        ``TimeoutError`` in the child), and both give the status timeout or memory.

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
            "arguments": arguments(entry, database, parameters, sep, timeout, memoryLimitMB),
            "mine": mineArguments(entry, parameters), "keepKeys": bool(keepKeys), "form": form(entry),
            # a comma within an item, such as (1,a), does not separate items
            "split": r"\t" if sep == "\t" else r"\t|" + re.escape(sep) + r"(?![^()]*\))", "database": str(database),
            "nested": entry["family"] in ("localPeriodicPattern", "recurringPattern")}
    started = time.time()
    folder = Path(output).resolve().parent
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile("w+", dir=folder, errors="replace") as out, \
            tempfile.TemporaryFile("w+", dir=folder, errors="replace") as err:
        process = subprocess.Popen([sys.executable, "-c", _CHILD, json.dumps(spec)], stdout=out, stderr=err,
                                   text=True, env=samePAMI())
        try:
            watched = psutil.Process(process.pid)
        except psutil.Error:
            watched = None
        peak, stopped = 0, None
        try:
            while process.poll() is None:
                try:
                    if watched is not None:
                        rss = watched.memory_info().rss + sum(child.memory_info().rss
                                                              for child in watched.children(True))
                        peak = max(peak, rss)
                except psutil.Error:
                    pass
                if memoryLimitMB is not None and peak > memoryLimitMB * 2 ** 20:
                    stopped = "memory"
                elif timeout is not None and time.time() - started > timeout:
                    stopped = "timeout"
                elif cancelled is not None and cancelled():
                    stopped = "cancelled"
                if stopped:
                    _kill(process, watched)
                    break
                time.sleep(poll)
            process.wait()
        except BaseException:
            # an interruption of this process (KeyboardInterrupt, SystemExit) must not leave the child running
            _kill(process, watched)
            process.wait()
            raise
        out.seek(0)
        err.seek(0)
        stdout, stderr = out.read(), err.read()
    wall = round(time.time() - started, 3)
    base = {"algorithm": algorithm, "database": str(database), "parameters": dict(parameters),
            "peakMemoryMB": round(peak / 2 ** 20, 1), "wallSeconds": wall, "output": str(output)}
    if stopped == "memory":
        return dict(base, status="memory", message=f"stopped: more than {memoryLimitMB} MB of memory")
    if stopped == "timeout":
        return dict(base, status="timeout", message=f"stopped: longer than {timeout} s")
    if stopped == "cancelled":
        return dict(base, status="cancelled", message="stopped by the user")
    marked = [line for line in stdout.splitlines() if line.startswith("@@")]
    if not marked:
        lines = stderr.strip().splitlines()
        return dict(base, status="error", error="crash", message=lines[-1][:500] if lines else "no output")
    summary = json.loads(marked[-1][2:])
    # the miner's own limit (the same as the watchdog's) may stop it first: a MemoryError or TimeoutError of the
    # child is then the limit of this run, not an error of the algorithm
    limited = _LIMIT_ERRORS.get(summary.get("error")) if summary.get("status") == "error" else None
    if limited:
        summary = dict(summary, status=limited, message=f"stopped by the miner's own limit: {summary.get('message')}")
    return dict(base, **summary)


# errors of the child that mean that a limit of the run was reached
_LIMIT_ERRORS = {"MemoryError": "memory", "TimeoutError": "timeout"}


def _kill(process, watched):
    """Stop the child and its own children; a process that has already ended is ignored."""
    import psutil

    try:
        children = watched.children(True) if watched is not None else []
    except psutil.Error:
        children = []
    for child in children:
        try:
            child.kill()
        except psutil.Error:
            pass
    try:
        process.kill()
    except OSError:
        pass


def readPatterns(path):
    """{tuple(items): [values]} of a pattern artifact."""
    patterns = {}
    with open(path, encoding='utf-8-sig') as file:
        for line in file:
            record = json.loads(line)
            patterns[tuple(record["items"])] = record["values"]
    return patterns


def patternCount(path):
    with open(path, encoding='utf-8-sig') as file:
        return sum(1 for _ in file)


__all__ = ["DATABASE_PARAMETERS", "ExecutionError", "arguments", "canonicalParameters", "patternCount", "readPatterns",
           "run"]
