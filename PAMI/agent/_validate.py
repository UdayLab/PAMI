"""Validation: check a mining result by a path independent of the algorithm that produced it.

A result is never accepted because a language model, or the algorithm itself, says it is correct. The checks are:

1. ``schema``: every pattern has at least one item and numeric values, and no pattern is reported twice;
2. ``measures``: the support (and, for periodic-frequent patterns, the periodicity) of every reported pattern, or of
   a random sample of at most ``maxChecked`` patterns, is recomputed from the database with tid-sets, and must equal
   the reported value and satisfy the thresholds;
3. ``closure``: every subset obtained by removing one item of a checked pattern is also reported, which holds for the
   complete set of frequent or periodic-frequent patterns since both measures are anti-monotone;
4. ``completeness``: on a sub-database, the algorithm must return exactly the patterns of the brute-force reference
   miner of the correctness benchmark (``PAMI/benchmark/reference.py``);
5. ``agreement``: a second, independent implementation must return the same patterns and values on the full
   database.

Checks 2 to 4 exist for the families with a reference definition (frequent and periodic-frequent patterns, all
patterns); for the other families the report says that the measures were not recomputed, and only checks 1 and 5 are
made.

The thresholds are read as PAMI reads them: an int is used as it is, whereas a float is a proportion of the number of
transactions for a count (minSup), and for a duration (maxPer) a proportion of the largest timestamp or of the number
of transactions, whichever the algorithm uses (:func:`PAMI.constraints.durationBase`), of the database or
sub-database being checked. The database and the sub-database of check 4 are read and written with the separator of
the database.
"""

import json
import random
import subprocess
import sys
from pathlib import Path

import PAMI
from PAMI.agent._execute import ExecutionError, readPatterns
from PAMI.assistant._environment import samePAMI

REFERENCE = Path(PAMI.__file__).resolve().parent / "benchmark"
TOLERANCE = 1e-6
DEFINED = {("frequentPattern", "all"): "frequent", ("periodicFrequentPattern", "all"): "periodicFrequent"}


def readDatabase(path, temporal, sep="\t"):
    """[(timestamp, set of items)] of a transactional (timestamp = line number) or temporal database.

    The transactions are those that PAMI's miners read: a blank line of a transactional database is an empty
    transaction, which counts in the number of transactions as it does for the transactional miners, whereas the
    temporal miners skip blank lines (:func:`PAMI.agent._profile.blankLinesAreTransactions`).
    """
    database = []
    with open(path, errors="replace") as file:
        number = 0
        for line in file:
            tokens = [token.strip() for token in line.rstrip("\n").split(sep) if token.strip()]
            if not tokens and temporal:
                continue
            number += 1
            database.append((int(tokens[0]), set(tokens[1:])) if temporal else (number, set(tokens)))
    return database


def threshold(value, size):
    """A PAMI threshold as an absolute value: an int is used as it is, a float (or a str with a decimal point or an
    exponent) is multiplied by ``size``, the number of transactions for a count and, for a duration, the size that
    :func:`durationSize` returns."""
    if isinstance(value, str):
        value = float(value) if any(c in value for c in ".eE") else int(value)
    return value * size if isinstance(value, float) else value


def durationSize(algorithm, name, database):
    """The size by which ``algorithm`` multiplies a float value of the duration ``name`` on ``database``, a list of
    (timestamp, items): the number of transactions if :func:`PAMI.constraints.durationBase` says so, and the
    largest timestamp otherwise, also when ``algorithm`` is None."""
    from PAMI import constraints

    # without an algorithm, the largest timestamp, as most periodic miners of PAMI read a float duration
    if algorithm is not None and constraints.durationBase(algorithm, name) == "transactions":
        return len(database)
    return max(ts for ts, _ in database)


def periodicity(timestamps, last):
    """max(ts_1 - 0, ts_2 - ts_1, ..., last - ts_n), the definition of PAMI and of the reference miner; ``timestamps``
    are those of the transactions containing the pattern, a repeated timestamp included."""
    if not timestamps:
        return last
    ordered = sorted(timestamps)
    gaps = [ordered[0]] + [b - a for a, b in zip(ordered, ordered[1:])] + [last - ordered[-1]]
    return max(gaps)


def _check(name, passed, details, **extra):
    return dict({"check": name, "passed": bool(passed), "details": details}, **extra)


def schema(patterns):
    bad = [items for items, values in patterns.items()
           if not items or not values or not all(isinstance(v, (int, float)) for v in values)]
    return _check("schema", not bad, f"{len(patterns)} patterns, {len(bad)} malformed",
                  examples=[list(items) for items in bad[:5]])


def measures(patterns, database, kind, parameters, maxChecked=5000, seed=7, algorithm=None):
    """Recompute support (and periodicity) of the patterns; returns the measures and closure checks.

    The tid-sets hold line indices, so that the support counts transactions (lines) as PAMI does, also when several
    lines of a temporal database have the same timestamp; the periodicity is computed from the timestamps of those
    lines, repetitions kept (a repeated timestamp gives a period of 0). ``algorithm``, a name or class path, decides
    whether a float maxPer is a proportion of the largest timestamp or of the number of transactions.
    """
    tids = {}
    for index, (_, items) in enumerate(database):
        for item in items:
            tids.setdefault(item, set()).add(index)
    last = max(ts for ts, _ in database)
    minSup = threshold(parameters["minSup"], len(database))
    maxPer = threshold(parameters["maxPer"], durationSize(algorithm, "maxPer", database)) \
        if kind == "periodicFrequent" else None
    keys = list(patterns)
    checked = keys if len(keys) <= maxChecked else random.Random(seed).sample(keys, maxChecked)
    wrong, violations = [], []
    for items in checked:
        covering = set.intersection(*(tids.get(item, set()) for item in items))
        support = len(covering)
        reported = patterns[items]
        if not reported or abs(reported[0] - support) > TOLERANCE * max(1, support):
            wrong.append({"pattern": list(items), "reported": reported, "support": support})
            continue
        if support < minSup - TOLERANCE:
            violations.append({"pattern": list(items), "support": support, "minSup": minSup})
        if kind == "periodicFrequent":
            period = periodicity([database[index][0] for index in covering], last)
            if len(reported) < 2 or abs(reported[1] - period) > TOLERANCE * max(1, period):
                wrong.append({"pattern": list(items), "reported": reported, "periodicity": period})
            elif period > maxPer + TOLERANCE:
                violations.append({"pattern": list(items), "periodicity": period, "maxPer": maxPer})
    reportedSet = set(keys)
    missingSubsets = []
    for items in checked:
        if len(items) > 1:
            for index in range(len(items)):
                subset = items[:index] + items[index + 1:]
                if subset not in reportedSet:
                    missingSubsets.append({"pattern": list(items), "missing": list(subset)})
                    break
    scope = "all" if len(checked) == len(keys) else f"a random sample of {len(checked)} of {len(keys)}"
    return [
        _check("measures", not wrong and not violations,
               f"recomputed from the database for {scope} patterns: {len(wrong)} wrong values, "
               f"{len(violations)} threshold violations", wrong=wrong[:5], violations=violations[:5],
               checked=len(checked)),
        _check("closure", not missingSubsets,
               f"{len(missingSubsets)} of {len(checked)} checked patterns lack a reported subset",
               examples=missingSubsets[:5]),
    ]


_REFERENCE_CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import reference
spec = json.loads(sys.argv[2])
database = [(ts, items) for ts, items in spec["database"]]
found = reference.mine(database, spec["minSup"], spec["maxPer"])
print(json.dumps([[sorted(p), [s] if per is None else [s, per]] for p, (s, per) in found.items()]))
"""


def completeness(algorithm, parameters, database, kind, folder, execute, sizes=(300, 100, 40), timeout=120, seed=7,
                 sep="\t"):
    """Compare the algorithm with the brute-force reference miner on a sub-database.

    The reference miner enumerates candidates level by level and can be slow on dense data, so the sub-database is
    shrunk (``sizes``, by default 300, then 100, then 40 transactions) until the reference finishes; ``timeout`` is
    shared among the attempts. The check is skipped, and the validation is then only partial, if none finishes. The
    sub-database is written with ``sep``, the separator with which ``execute`` makes the algorithm read it. Its minSup
    is :func:`subMinSup`. The check is skipped as well, with the reason, if ``execute`` raises
    :class:`PAMI.agent._execute.ExecutionError` on the sub-database, so that no error of this check escapes.
    """
    share = timeout / len(sizes)
    for size in sizes:
        check = _completeness(algorithm, parameters, database, kind, folder, execute, size, share, seed, sep)
        if not check.get("skipped") or check.get("rejected"):
            return check
    return _check("completeness", True, f"skipped: the reference miner did not finish on sub-databases of "
                  f"{', '.join(map(str, sizes))} transactions within {timeout} s in all", skipped=True)


def subMinSup(value, size, subSize):
    """The minSup of a sub-database of ``subSize`` of the ``size`` transactions, with the same meaning as ``value``
    on the database: the same proportion, at least one transaction, so that the result is neither empty nor
    exploding; a threshold above ``size``, with which no pattern is frequent, becomes the count ``subSize + 1``, with
    which no pattern is frequent either, since a proportion above 1 is not a valid minSup."""
    absolute = threshold(value, size)
    if absolute > size:
        return subSize + 1
    return max(absolute / size, 1 / subSize)


def _completeness(algorithm, parameters, database, kind, folder, execute, size, timeout, seed, sep="\t"):
    temporal = kind == "periodicFrequent"
    if len(database) <= size:
        chosen = database
    elif temporal:
        chosen = database[:size]                       # a prefix keeps the gaps between timestamps
    else:
        chosen = sorted(random.Random(seed).sample(database, size), key=lambda row: row[0])
    path = Path(folder) / f"validation-subdatabase-{len(chosen)}.txt"
    with open(path, "w") as file:
        for ts, items in chosen:
            file.write(sep.join(([str(ts)] if temporal else []) + sorted(items)) + "\n")
    rows = readDatabase(path, temporal, sep)
    subParameters = dict(parameters, minSup=subMinSup(parameters["minSup"], len(database), len(rows)))
    if temporal:
        subParameters["maxPer"] = parameters["maxPer"]
    minSup = threshold(subParameters["minSup"], len(rows))
    maxPer = threshold(subParameters["maxPer"], durationSize(algorithm, "maxPer", rows)) if temporal else None
    spec = {"database": [[ts, sorted(items)] for ts, items in rows], "minSup": minSup, "maxPer": maxPer}
    try:
        process = subprocess.run([sys.executable, "-c", _REFERENCE_CHILD, str(REFERENCE), json.dumps(spec)],
                                 capture_output=True, text=True, timeout=timeout, env=samePAMI())
        expected = {tuple(items): values for items, values in json.loads(process.stdout)}
    except (subprocess.TimeoutExpired, json.JSONDecodeError):
        return _check("completeness", True, f"skipped: the reference miner did not finish within {timeout} s",
                      skipped=True)
    try:
        result = execute(algorithm, path, subParameters, Path(folder) / "validation-subdatabase-patterns.jsonl")
    except ExecutionError as error:
        # the full run accepted the parameters: a rejection on the sub-database is a limit of this check, not a
        # fault of the result
        return _check("completeness", True, f"skipped: the algorithm could not be run on the sub-database: {error}",
                      skipped=True, rejected=True, parameters=subParameters)
    if result["status"] != "ok":
        return _check("completeness", False, f"the algorithm failed on the sub-database: {result.get('message')}")
    found = readPatterns(result["output"])
    missing = sorted(set(expected) - set(found))
    extra = sorted(set(found) - set(expected))
    different = [items for items in set(found) & set(expected)
                 if any(abs(a - b) > TOLERANCE * max(1, abs(b)) for a, b in zip(found[items], expected[items]))]
    return _check("completeness", not (missing or extra or different),
                  f"sub-database of {len(rows)} transactions: {len(expected)} reference patterns, {len(missing)} "
                  f"missing, {len(extra)} extra, {len(different)} with other values",
                  missing=[list(p) for p in missing[:5]], extra=[list(p) for p in extra[:5]],
                  parameters=subParameters)


def agreement(patterns, other, otherName):
    """Compare two results of the same task."""
    if other is None:
        return _check("agreement", True, "skipped: no second implementation was run", skipped=True)
    missing = set(patterns) ^ set(other)
    different = [items for items in set(patterns) & set(other)
                 if any(abs(a - b) > TOLERANCE * max(1, abs(b)) for a, b in zip(patterns[items], other[items]))]
    return _check("agreement", not missing and not different,
                  f"{otherName}: {len(missing)} patterns found by only one of the two, {len(different)} with other "
                  "values", only=[list(p) for p in sorted(missing)[:5]])


def validate(entry, result, database, parameters, folder, execute, other=None, otherName=None, maxChecked=5000,
             sep="\t", runsApproved=True):
    """Validate a result; returns {"status": validated | partial | failed, "checks": [...]}.

    ``entry`` is the registry entry of the algorithm, ``result`` its execution result, ``other`` the patterns of a
    second implementation (or None), ``execute`` the function that runs an algorithm (used on the sub-database), and
    ``sep`` the separator of ``database``, with which the sub-database is also written. ``runsApproved`` False (the
    user refused the validation runs in manual mode) skips the checks that run an algorithm, completeness and
    agreement; the status is then at most partial, with a note that says so.
    """
    patterns = readPatterns(result["output"])
    checks = [schema(patterns)]
    if result.get("patterns") is not None and result["patterns"] != len(patterns):
        checks.append(_check("count", False, f"the run reported {result['patterns']} patterns, the file has "
                                             f"{len(patterns)}"))
    kind = DEFINED.get((entry["family"], entry["output"]))
    refused = "skipped: the validation runs were not approved"
    if kind:
        rows = readDatabase(database, kind == "periodicFrequent", sep)
        checks += measures(patterns, rows, kind, parameters, maxChecked, algorithm=entry["id"])
        checks.append(completeness(entry["id"], parameters, rows, kind, folder, execute, sep=sep) if runsApproved
                      else _check("completeness", True, refused, skipped=True))
    checks.append(agreement(patterns, other, otherName) if runsApproved
                  else _check("agreement", True, refused, skipped=True))
    failed = [check for check in checks if not check["passed"]]
    independent = kind is not None
    skipped = any(check.get("skipped") for check in checks if check["check"] == "completeness")
    status = "failed" if failed else ("validated" if independent and not skipped else "partial")
    note = None
    if not independent:
        note = (f"no independent definition of {entry['family']} ({entry['output']}) is implemented yet: the "
                "measures were not recomputed")
    elif skipped and runsApproved:
        why = next(c["details"] for c in checks if c["check"] == "completeness")
        why = why[len("skipped: "):] if why.startswith("skipped: ") else why
        note = f"the measures of the reported patterns were recomputed, but completeness was not checked: {why}"
    if not runsApproved:
        reason = ("the validation runs (a second implementation on the full database and the reference miner on "
                  "sub-databases) were not approved: only the checks that run no algorithm were made")
        note = reason if note is None else f"{note}; {reason}"
    return {"status": status, "checks": checks, "note": note,
            "recomputed": next((c["checked"] for c in checks if c["check"] == "measures"), 0),
            "total": len(patterns)}
