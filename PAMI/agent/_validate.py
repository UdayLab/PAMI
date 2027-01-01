"""Validation: check a mining result by a path independent of the algorithm that produced it.

A result is never accepted because a language model, or the algorithm itself, says it is correct. The checks are:

1. ``schema``: every pattern has at least one item and numeric values, and no pattern is reported twice;
2. ``measures``: the measures of every reported pattern, or of a random sample of at most ``maxChecked`` patterns, are
   recomputed from the database with the independent definition of the family (:mod:`PAMI.agent._definitions`), and
   must equal the reported values and satisfy the conditions;
3. ``neighbours``: every pattern that differs from a checked pattern by one item, and satisfies the definition on the
   whole database, must be reported as well;
4. ``completeness``: on a sub-database, the algorithm must return exactly the patterns that plain enumeration finds with
   the definition. A small database is enumerated as a whole and compared with the result itself;
5. ``agreement``: a second implementation of the same definition must return the same patterns and values on the full
   database;
6. ``certificate``: the checker of :mod:`PAMI.agent._certify` decides on the full database whether the result is sound
   and complete, and names every pattern that is wrong or missing. It covers the families whose patterns are sets of items
   that hold in a transaction with all their items. When it finishes, checks 2 to 4 are not needed and are left out.

Every family of PAMI has a definition. Checks 2 to 4 are skipped for parameters that it does not cover, such as a gap
constraint of a sequential pattern, and the status is then ``partial``.
"""

import json
import random
import time
from pathlib import Path

from PAMI.agent import _certify, _definitions
from PAMI.agent._execute import ExecutionError, readPatterns

TOLERANCE = 1e-6
SIZES = (300, 100, 40)                             # transactions of the sub-databases, tried in this order
RAISED = (0.1, 0.3)                                # minimum supports for a sub-database that has too many patterns


def _check(name, passed, details, **extra):
    return dict({"check": name, "passed": bool(passed), "details": details}, **extra)


def _skipped(name, why, **extra):
    return _check(name, True, f"skipped: {why}", skipped=True, **extra)


def _differ(found, expected, tolerance=TOLERANCE):
    """Whether two lists of measures differ; a list with fewer measures is compared on those that it has."""
    return not found or any(not abs(a - b) <= tolerance * max(1, abs(b)) for a, b in zip(found, expected)) \
        or len(found) > len(expected)


def schema(path):
    """The patterns of a result file and the check that each is well formed and reported once."""
    patterns, bad, repeated = {}, [], []
    with open(path, encoding='utf-8-sig') as file:
        for line in file:
            record = json.loads(line)
            items, values = tuple(record["items"]), record["values"]
            if not items or not values or not all(isinstance(value, (int, float)) for value in values):
                bad.append(list(items))
            if items in patterns:
                repeated.append(list(items))
            patterns[items] = values
    return patterns, _check("schema", not bad and not repeated, f"{len(patterns)} patterns, {len(bad)} malformed, "
                            f"{len(repeated)} reported twice", examples=(bad + repeated)[:5], repeated=repeated)


def measures(patterns, model, maxChecked=5000, seed=7, seconds=60):
    """Recompute the measures of the patterns with ``model``; returns the check and the patterns checked.

    The patterns are checked in a random order, so that those checked within ``seconds`` are a random sample.
    """
    keys = random.Random(seed).sample(list(patterns), min(len(patterns), maxChecked))
    wrong, violations, checked, deadline = [], [], [], time.monotonic() + seconds
    for items in keys:
        if checked and time.monotonic() > deadline:
            break
        checked.append(items)
        verdict = model.evaluate(items)
        if verdict is None or _differ(patterns[items], verdict.values, model.tolerance):
            wrong.append({"pattern": list(items), "reported": patterns[items],
                          "recomputed": verdict and verdict.values})
        elif not verdict.ok:
            violations.append({"pattern": list(items), "measures": verdict.values})
    scope = "all" if len(checked) == len(patterns) else f"a random sample of {len(checked)} of {len(patterns)}"
    return _check("measures", not wrong and not violations,
                  f"recomputed from the database for {scope} patterns: {len(wrong)} wrong values, "
                  f"{len(violations)} patterns that do not satisfy the definition", wrong=wrong[:5],
                  violations=violations[:5], checked=len(checked)), checked


def neighbours(patterns, model, checked, limit=20000, seconds=20):
    """Every pattern one item away from a checked pattern that satisfies the definition must be reported."""
    reported, seen, missing = {model.canonical(items) for items in patterns}, set(), []
    deadline = time.monotonic() + seconds
    for items in checked:
        for other in model.related(items):
            if other in seen or model.canonical(other) in reported:
                continue
            if len(seen) >= limit or time.monotonic() > deadline:
                break
            seen.add(other)
            verdict = model.evaluate(other)
            if verdict is not None and verdict.ok and not verdict.border:
                missing.append({"pattern": list(other), "measures": verdict.values})
        else:
            continue
        break
    return _check("neighbours", not missing, f"{len(seen)} unreported patterns one item away from a checked pattern: "
                  f"{len(missing)} of them satisfy the definition", missing=missing[:5])


def _compare(patterns, model, limit, deadline):
    """The missing patterns, the patterns too many and those with other values, against the enumeration."""
    expected, border = model.enumerate(limit, deadline)
    found = {model.canonical(items): values for items, values in patterns.items()}
    names = {model.canonical(items): list(items) for items in patterns}
    missing = [key for key in expected if key not in found and key not in border]
    extra = []
    for key in found:
        if key not in expected:
            verdict = model.evaluate(tuple(names[key]))
            if verdict is None or not (verdict.ok and verdict.border):         # a border pattern may be reported
                extra.append(key)
    different = [key for key in found if key in expected and _differ(found[key], expected[key], model.tolerance)]
    return expected, missing, extra, different, names


def completeness(entry, patterns, header, records, parameters, sep, folder, execute, model, limit=60000, seconds=60,
                 seed=7, runsApproved=True):
    """Compare the algorithm with plain enumeration, on the database if it is small and otherwise on a sub-database.

    The sub-database is made smaller (``SIZES``), and then its minimum support larger (``RAISED``), until the
    enumeration tests at most ``limit`` patterns; ``seconds`` is shared among the attempts. The check is skipped, with
    the reason, if none of them succeeds or the algorithm rejects the parameters on the sub-database.
    """
    attempts = [(size, None) for size in SIZES] + [(SIZES[1], share) for share in RAISED]
    share, temporal = seconds / len(attempts), entry["database"] == "temporal" or "maxPer" in parameters
    done = set()
    for size, raised in attempts:
        whole = raised is None and (len(records) <= size or model.whole)
        size = min(size, len(records))
        if (size, raised) in done or raised and "minSup" not in model.t:
            continue
        done.add((size, raised))
        try:
            if whole:
                expected, missing, extra, different, names = _compare(patterns, model, limit, time.monotonic() + share)
                where, used = f"the whole database of {size} transactions", parameters
            else:
                if not runsApproved:
                    return _skipped("completeness", "the validation runs were not approved")
                # a prefix keeps the gaps between the timestamps
                chosen = records[:size] if temporal else \
                    [records[i] for i in sorted(random.Random(seed).sample(range(len(records)), size))]
                path = Path(folder) / f"validation-subdatabase-{size}.txt"
                _definitions.writeRecords(path, header, chosen)
                used = model.scaled(size, Path(folder))
                if raised:
                    used["minSup"] = max(used["minSup"], raised if isinstance(used["minSup"], float)
                                         else round(raised * size))
                # the enumeration comes first, since it is limited, except for top-k patterns, whose k-th value it needs
                if entry["output"] != "topk":
                    _definitions.model(entry, header, chosen, used, sep).enumerate(limit, time.monotonic() + share)
                result = execute(entry["id"], path, used, Path(folder) / "validation-subdatabase-patterns.jsonl")
                if result["status"] != "ok":
                    return _check("completeness", False,
                                  f"the algorithm failed on the sub-database: {result.get('message')}")
                found = readPatterns(result["output"])
                part = _definitions.model(entry, header, chosen, used, sep, found)
                expected, missing, extra, different, names = _compare(found, part, limit, time.monotonic() + share)
                where = f"a sub-database of {size} transactions"
        except _definitions.TooLarge:
            if model.whole:
                break
            continue
        except (ExecutionError, _definitions.Unsupported) as error:
            # the full run accepted the parameters: a rejection on the sub-database is a limit of this check, not a
            # fault of the result
            return _skipped("completeness", f"the algorithm could not be run on the sub-database: {error}")
        return _check("completeness", not (missing or extra or different),
                      f"{where}: {len(expected)} patterns by the definition, {len(missing)} missing, {len(extra)} "
                      f"extra, {len(different)} with other values",
                      missing=[names.get(key, key) for key in missing[:5]], extra=[names[key] for key in extra[:5]],
                      parameters=used)
    return _skipped("completeness", f"the enumeration did not finish within {limit} patterns and {seconds} s")


def certificate(patterns, model, seconds, folder=None):
    """The check of :func:`PAMI.agent._certify.certify`; its status is ``none`` if the checker does not cover the family.

    If the result is refuted, the answer that the checker has found is written to ``checker-answer.jsonl`` in ``folder``.
    """
    try:
        found = _certify.certify(patterns, model, seconds)
    except _definitions.Unsupported as error:
        return _skipped("certificate", str(error), status="none")
    status, scope = found["status"], f"{len(patterns)} patterns, {found['scans']} scans, {found['seconds']:.1f} s"
    if status == "certified":
        text = f"sound and complete on the full database ({scope})"
    elif status == "partial":
        text = (f"not finished within {seconds} s: proven for the patterns whose first item, in the order of "
                f"increasing support, is one of the first {len(found['finished'])} of {len(found['order'])} items ({scope})")
    else:
        text = (f"{len(found['missing'])} patterns are missing, {len(found['extra'])} do not satisfy the definition "
                f"and {len(found['different'])} have other values ({scope})")
    more = {}
    if status == "refuted" and folder is not None and found["answer"] is not None:
        more["answer"] = str(Path(folder) / "checker-answer.jsonl")
        with open(more["answer"], "w", encoding='utf-8') as file:
            file.writelines(json.dumps({"items": list(items), "values": values}) + "\n"
                            for items, values in sorted(found["answer"].items()))
    if found["undecided"]:
        text += f"; {found['undecided']} patterns lie at a threshold up to rounding, or tie with the last of the " \
                "top-k patterns"
    if found["omitted"]:
        text += f"; the result does not hold the last {found['omitted']} measures of the definition"
    return _check("certificate", status != "refuted", text, status=status, undecided=found["undecided"],
                  finished=len(found["finished"]), items=len(found["order"]), scans=found["scans"],
                  seconds=round(found["seconds"], 3),
                  **{fault: [list(items) for items in sorted(found[fault])[:5]]
                     for fault in ("missing", "extra", "different")},
                  faults={fault: len(found[fault]) for fault in ("missing", "extra", "different")}, **more)


def agreement(patterns, other, otherName):
    """Compare two results of the same task."""
    if other is None:
        return _skipped("agreement", "no second implementation was run")
    only = set(patterns) ^ set(other)
    different = [items for items in set(patterns) & set(other) if _differ(patterns[items], other[items])]
    return _check("agreement", not only and not different,
                  f"{otherName}: {len(only)} patterns found by only one of the two, {len(different)} with other "
                  "values", only=[list(p) for p in sorted(only)[:5]])


def validate(entry, result, database, parameters, folder, execute, other=None, otherName=None, maxChecked=5000,
             sep="\t", runsApproved=True, certifySeconds=60):
    """Validate a result; returns {"status": validated | partial | failed, "certificate": certified | partial | refuted
    | none, "checks": [...]}.

    ``entry`` is the registry entry of the algorithm, ``result`` its execution result, ``other`` the patterns of a
    second implementation, a function that returns these and its name if they are needed, or None, ``execute`` the
    function that runs an algorithm (used on the sub-database), and ``sep`` the separator of ``database``.
    ``runsApproved`` False (the user refused the validation runs in manual mode) skips the checks that run an algorithm,
    with a note that says so. ``certifySeconds`` limits the checker; 0 leaves the certificate out.
    """
    patterns, check = schema(result["output"])
    checks, note, proof = [check], None, None
    if result.get("patterns") is not None and result["patterns"] != len(patterns):
        checks.append(_check("count", False, f"the run reported {result['patterns']} patterns, the file has "
                                             f"{len(patterns)}"))
    try:
        header, records = _definitions.read(entry, database, sep)
        model = _definitions.model(entry, header, records, parameters, sep, patterns)
        # a top-k threshold comes from the reported patterns, so that the number of patterns is checked as well
        if entry["output"] == "topk" and len(patterns) > int(model.k):
            checks.append(_check("count", False, f"{len(patterns)} patterns were reported for k={model.k}"))
        if certifySeconds:
            proof = certificate(patterns, model, certifySeconds, folder)
            checks.append(proof)
        if proof is None or proof["status"] in ("none", "partial"):
            recomputed, checked = measures(patterns, model, maxChecked)
            checks += [recomputed, neighbours(patterns, model, checked)]
            checks.append(completeness(entry, patterns, header, records, parameters, sep, folder, execute, model,
                                       runsApproved=runsApproved))
    except _definitions.Unsupported as error:
        note = f"the measures were not recomputed: {error}"
    decided = proof is not None and proof["status"] in ("certified", "refuted")
    if decided:                                       # a second algorithm could only be wrong itself
        checks.append(_skipped("agreement", "the certificate has decided"))
    elif not runsApproved:
        checks.append(_skipped("agreement", "the validation runs were not approved"))
    else:
        if callable(other):
            other, otherName = other()
        checks.append(agreement(patterns, other, otherName))
    whole = next((check for check in checks if check["check"] == "completeness"), None)
    skipped = not decided and (whole is None or whole.get("skipped"))
    status = "failed" if not all(check["passed"] for check in checks) else "partial" if skipped else "validated"
    if whole is not None and skipped and runsApproved:
        note = ("the measures of the reported patterns were recomputed, but completeness was not checked: "
                + whole["details"].removeprefix("skipped: "))
    if not runsApproved and not decided:
        reason = ("the validation runs (a second implementation on the full database and the algorithm on "
                  "sub-databases) were not approved: only the checks that run no algorithm were made")
        note = reason if note is None else f"{note}; {reason}"
    return {"status": status, "certificate": proof["status"] if proof else "none", "checks": checks, "note": note,
            "recomputed": len(patterns) if decided else
            next((c["checked"] for c in checks if c["check"] == "measures"), 0),
            "total": len(patterns)}
