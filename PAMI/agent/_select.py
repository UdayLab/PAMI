"""Algorithm selection and threshold advice: deterministic, measured on samples of the user's database.

Selection (the Algorithm Discovery and Optimization agents):

1. the candidates are the available algorithms that return exactly the requested patterns (same family and output)
   on the allowed backends, from the registry; algorithms that the correctness benchmark lists as known failures are
   excluded;
2. every candidate runs on a small sample; when the candidates disagree, those whose patterns differ from the
   patterns of a strict majority are dropped, since a fast but wrong algorithm must never be chosen; without a strict
   majority (for example, one against one) no candidate is dropped, since the samples cannot tell which is right, and
   the disagreement is recorded so that the Validation agent decides;
3. successive halving: the faster half (by runtime, then memory) moves on to a sample twice as large, until one
   candidate is left or the largest sample is reached; the samples are smaller than the database, since the full run
   follows anyway, except for a database of at most 500 transactions, which is itself the only sample;
4. the result is the ranking at the last fidelity at which at least one candidate finished, and its Pareto front of
   runtime against peak memory, since the fastest algorithm is not always the one that fits in memory; a ranked
   candidate that failed on a larger sample is then listed in ``failedLater``, not in ``dropped``.

The ranking measured on a sample need not be the ranking on the whole database; the result therefore records every
measurement, and :func:`rankingConsistency` gives Kendall's tau between two fidelities so that this can be checked.

Threshold advice (the Parameter Advisor): the number of patterns does not increase when minSup increases, since
support is anti-monotone; :func:`adviseMinSup` therefore finds by bisection a minSup, as a proportion of the
transactions, whose number of patterns on a sample lies in a target range, in O(log(1 / resolution)) runs. A probe that
fails with an error stops the advice, since an error says nothing about the number of patterns.
"""

from pathlib import Path

from PAMI.agent._execute import readPatterns, run
from PAMI.agent._profile import sample
from PAMI.agent._registry import compatible


def _signature(path):
    """The patterns of a result, rounded so that implementations that differ in float formatting agree."""
    return frozenset((items, tuple(round(v, 6) for v in values)) for items, values in readPatterns(path).items())


def paretoFront(rows):
    """The rows not dominated in (runtime, peak memory): no other row is at least as good in both and better in one."""
    front = []
    for row in rows:
        dominated = any(other["seconds"] <= row["seconds"] and other["peakMemoryMB"] <= row["peakMemoryMB"]
                        and (other["seconds"] < row["seconds"] or other["peakMemoryMB"] < row["peakMemoryMB"])
                        for other in rows)
        if not dominated:
            front.append(row)
    return front


def rankingConsistency(first, second):
    """Kendall's tau between two rankings (lists of algorithm ids) on their common algorithms; None if fewer than 2."""
    common = [a for a in first if a in second]
    if len(common) < 2:
        return None
    position = {a: second.index(a) for a in common}
    concordant = discordant = 0
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            if position[common[i]] < position[common[j]]:
                concordant += 1
            else:
                discordant += 1
    return (concordant - discordant) / (concordant + discordant)


def _outcome(candidates, trials, dropped, rankings, results, fraction, disagreement, disagreements):
    """The result of :func:`select` for the ranking of one fidelity.

    When that fidelity is earlier than the last one tried, since no candidate finished on a larger sample, the
    ranked candidates are not dropped: their failures on the larger samples are in ``failedLater`` instead.
    """
    ranking = sorted(results, key=lambda a: (results[a]["seconds"], results[a]["peakMemoryMB"]))
    rows = [dict(results[a], algorithm=a) for a in ranking]
    previous = [r for f, r in rankings if f != fraction]
    failedLater = {a: why for a, why in dropped.items() if a in results}
    dropped = {a: why for a, why in dropped.items() if a not in results}
    return {"candidates": candidates, "trials": trials, "dropped": dropped, "failedLater": failedLater,
            "ranking": [{"algorithm": a, "seconds": results[a]["seconds"], "peakMemoryMB": results[a]["peakMemoryMB"],
                         "patterns": results[a]["patterns"], "fraction": fraction} for a in ranking],
            "front": [row["algorithm"] for row in paretoFront(rows)],
            "fidelities": [{"fraction": f, "ranking": r} for f, r in rankings],
            "consistency": rankingConsistency(previous[-1], ranking) if previous else None,
            "disagreement": disagreement, "disagreements": disagreements}


def select(database, profile, family, parameters, folder, output="all", backends=("cpu",), fractions=None,
           timeout=60, memoryLimitMB=4096, record=None, candidates=None):
    """Choose an algorithm for the task; returns the candidates, every trial, the ranking and its Pareto front.

    ``record(action, arguments, result)`` is called for every trial, to put it in the ledger. ``candidates`` (a list
    of registry ids) replaces the compatible algorithms of the registry, for example after the orchestrator has left
    out those whose parameters do not match.

    ``disagreement`` is None when the candidates of the returned ranking return the same patterns; otherwise it is
    the list of the groups of candidates (lists of ids) that agree with each other, the candidates of the ranking
    having no strict majority. ``disagreements`` lists every fidelity at which the candidates disagreed, and how it
    was resolved.
    """
    folder = Path(folder)
    if candidates is None:
        candidates = [entry["id"] for entry in compatible(family, output, backends)]
    candidates = list(candidates)
    if not candidates:
        return {"candidates": [], "trials": [], "ranking": [], "front": [], "dropped": {}, "failedLater": {},
                "disagreement": None, "disagreements": [],
                "message": f"no available algorithm returns {output} patterns of {family} on {', '.join(backends)}"}
    n = profile["transactions"]
    if fractions is None:                                  # samples of about 500, 1000, 2000, ... transactions
        fractions, size = [], 500
        while size < n and len(fractions) < 4:
            fractions.append(size / n)
            size *= 2
        fractions = fractions or [1.0]                     # a small database is its own (only) sample
    samples = sample(database, folder, [f for f in fractions if f < 1], profile) if any(f < 1 for f in fractions) \
        else {}
    samples[1.0] = str(database)
    trials, dropped, alive, rankings, disagreements = [], {}, list(candidates), [], []
    best = None                                            # the outcome of the last fidelity with a result
    for level, fraction in enumerate(fractions):
        results = {}
        for algorithm in alive:
            target = folder / f"trial-{level}-{algorithm.rsplit('.', 1)[-1]}.jsonl"
            result = run(algorithm, samples[fraction], parameters, target, profile["separator"], timeout,
                         memoryLimitMB)
            result["fraction"] = fraction
            trials.append(result)
            if record:
                record("trial", {"algorithm": algorithm, "fraction": fraction, "parameters": parameters},
                       {key: result.get(key) for key in ("status", "patterns", "seconds", "peakMemoryMB",
                                                          "candidates", "message")})
            if result["status"] == "ok":
                results[algorithm] = result
            else:
                dropped[algorithm] = f"{result['status']} on {fraction:.0%} of the database: {result.get('message')}"
        # agreement: drop the algorithms whose patterns differ from those of a strict majority
        groups = {}
        for algorithm, result in results.items():
            groups.setdefault(_signature(result["output"]), []).append(algorithm)
        disagreement = None
        if len(groups) > 1:
            members = sorted(groups.values(), key=len, reverse=True)
            if 2 * len(members[0]) > len(results):
                majority = members[0]
                for group in members[1:]:
                    for algorithm in group:
                        dropped[algorithm] = (f"its patterns on {fraction:.0%} of the database differ from those of "
                                              f"{', '.join(a.rsplit('.', 1)[-1] for a in majority)}")
                        results.pop(algorithm)
                disagreements.append({"fraction": fraction, "groups": members, "resolution": "majority kept"})
            else:
                disagreement = members
                disagreements.append({"fraction": fraction, "groups": members,
                                      "resolution": "no strict majority: none dropped, validation decides"})
                if record:
                    record("disagreement", {"fraction": fraction}, {"groups": members})
        ranking = sorted(results, key=lambda a: (results[a]["seconds"], results[a]["peakMemoryMB"]))
        if ranking:
            rankings.append((fraction, ranking))
            best = (results, fraction, disagreement)
        last = level == len(fractions) - 1
        if last or len(ranking) <= 1:
            break
        alive = ranking[:max(2, (len(ranking) + 1) // 2)] if len(ranking) > 2 else ranking
    if best is None:
        return _outcome(candidates, trials, dropped, rankings, {}, fractions[0], None, disagreements)
    return _outcome(candidates, trials, dropped, rankings, *best, disagreements)


def adviseMinSup(algorithm, database, profile, folder, target=(100, 10000), resolution=0.001, timeout=60,
                 memoryLimitMB=4096, extra=None, record=None, sampleSize=2000):
    """A proportional minSup whose number of patterns on a sample lies within ``target`` (low, high).

    Returns the proportion, the number of patterns at it, and every probe. Because the count does not increase with
    minSup, bisection on [resolution, 1] needs about log2(1 / resolution) runs; a probe that exceeds the time or
    memory limit counts as too many patterns. A probe that ends with an error stops the advice: the result then has
    ``minSup`` None and ``error``, the message of the failed probe.
    """
    folder = Path(folder)
    n = profile["transactions"]
    fraction = min(1.0, sampleSize / n)
    path = str(database) if fraction >= 1 else sample(database, folder, [fraction], profile)[fraction]
    low, high = resolution, 1.0
    probes = []

    class _ProbeError(Exception):
        pass

    def count(value):
        result = run(algorithm, path, dict(extra or {}, minSup=value), folder / "advice.jsonl",
                     profile["separator"], timeout, memoryLimitMB)
        found = result.get("patterns") if result["status"] == "ok" else None
        probes.append({"minSup": round(value, 6), "patterns": found, "status": result["status"]})
        if result["status"] == "error":
            probes[-1]["message"] = f"{result.get('error')}: {result.get('message')}"
        if record:
            record("thresholdProbe", {"algorithm": algorithm, "minSup": value, "sample": fraction}, probes[-1])
        if result["status"] == "error":
            raise _ProbeError(probes[-1]["message"])
        return found

    advice = {"probes": probes, "sampleFraction": round(fraction, 6), "target": list(target), "algorithm": algorithm}
    try:
        best = _bisect(count, low, high, resolution, target)
    except _ProbeError as error:
        return dict(advice, minSup=None, patterns=None,
                    error=f"a probe of {algorithm.rsplit('.', 1)[-1]} failed at minSup={probes[-1]['minSup']}: "
                          f"{error}")
    return dict(advice, minSup=round(best[0], 6), patterns=best[1])


def _bisect(count, low, high, resolution, target):
    """(minSup, number of patterns) found by bisection; ``count(minSup)`` is None for too many patterns."""
    best = None
    while high - low > resolution:
        middle = (low + high) / 2
        found = count(middle)
        if found is None or found > target[1]:
            low = middle                                   # too many patterns: raise minSup
        else:
            high = middle
            best = (middle, found)
            if found >= target[0]:
                break
    if best is None:
        best = (high, count(high))
    return best
