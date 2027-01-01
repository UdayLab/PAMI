"""Algorithm selection and threshold advice: deterministic, measured on samples of the user's database.

Selection (the Algorithm Discovery and Optimization agents):

1. the candidates are the available algorithms that return exactly the requested patterns (same family and output)
   on the allowed backends, from the registry; algorithms that the correctness benchmark lists as known failures are
   excluded;
2. every candidate runs on a small sample, with its thresholds adapted to the sample: a count, such as minSup=300 in
   100,000 transactions, becomes the same share of the sample, since it would otherwise leave no pattern to find
   (:func:`inSample`); when the candidates disagree, those whose patterns differ from the
   patterns of a strict majority are dropped, since a fast but wrong algorithm must never be chosen; without a strict
   majority (for example, one against one) no candidate is dropped, since the samples cannot tell which is right, and
   the disagreement is recorded so that the Validation agent decides;
3. successive halving: the faster half (by runtime, then memory) moves on to a sample four times as large, until one
   candidate is left or the largest sample is reached; the first sample holds at least a twentieth of the database and
   is so large that the smallest count is at least 10 in it; a trial is stopped after FIRST seconds, or after four
   times the runtime of the fastest candidate so far (at least 5 seconds); if no candidate finishes on the first
   sample, for example because its beginning is denser than the rest, the minimum thresholds of the trials are raised,
   in at most two steps, so that the candidates are compared on an easier task instead of not at all; the samples hold
   at most half the database, since the full run follows anyway;
   a database of at most WHOLE transactions, or 500 graphs, is itself the only sample: a part of it can be a harder
   task than the whole, for example because its first transactions resemble each other or because an absolute maxPer excludes less
   in it, and mining it completely is usually quick. There, the other candidates are stopped after twice the runtime
   of the fastest one so far (at least 3 seconds), since no larger sample can change the order. Those that were only
   slower are listed in ``slower`` and remain substitutes;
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

from PAMI import constraints
from PAMI.agent._execute import readPatterns, run
from PAMI.agent._profile import sample
from PAMI.agent._registry import compatible


def _signature(path):
    """The patterns of a result, rounded so that implementations that differ in float formatting agree."""
    return frozenset((items, tuple(round(v, 6) for v in values)) for items, values in readPatterns(path).items())


FIRST, EASIER = 10, 4                                  # seconds of a trial without a comparison; raised thresholds
WHOLE = 10000                                          # transactions; a smaller database is its own only sample


def _number(value):
    """An int or a float; a str is read as PAMI reads it, with a ``.`` as a proportion; None for anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        return value if not isinstance(value, str) else float(value) if "." in value else int(value)
    except ValueError:
        return None


def _kind(algorithm, name):
    try:
        return constraints.rule(algorithm, name).kind
    except Exception:                                      # an algorithm or a parameter without a catalogued rule
        return None


def inSample(algorithm, parameters, fraction, profile, easier=0):
    """The thresholds of a trial on a sample that holds ``fraction`` of the transactions of a database.

    A count of transactions (an int of kind ``countOrFraction``, such as minSup or minPS) and a total utility (minUtil,
    minWS) are multiplied by the fraction, and a count is at least 1. A duration given as a proportion, such as
    maxPer=0.05, refers to the largest timestamp of the database and is turned into the same duration for the sample,
    which is a prefix. Everything else, such as a proportional minSup, an absolute maxPer or k, keeps its value.

    With ``easier`` > 0, a minimum number of transactions moves that many times halfway towards all transactions, and a
    minimum utility is doubled that many times.
    """
    if fraction >= 1 and not easier:
        return dict(parameters)
    n = profile["transactions"]
    adapted = dict(parameters)
    for name, value in parameters.items():
        number, kind = _number(value), _kind(algorithm, name)
        if number is None:
            continue
        if kind == "countOrFraction" and easier:
            share = min(1.0, number / n if isinstance(number, int) else number)
            adapted[name] = max(1, round((1 - (1 - share) / 2 ** easier) * n * fraction))
        elif kind == "countOrFraction" and isinstance(number, int):
            adapted[name] = max(1, round(number * fraction))
        elif name in ("minUtil", "minWS") and kind == "positive":
            scaled = number * fraction * 2 ** easier
            adapted[name] = max(1, round(scaled)) if isinstance(number, int) else scaled
        elif kind == "duration" and isinstance(number, float) and (profile.get("temporal") or {}).get("last"):
            adapted[name] = max(1, round(number * profile["temporal"]["last"]))
    return adapted


def sampleSizes(candidates, parameters, n, first=500, least=10, levels=3, whole=None):
    """The sizes of the samples: the first is large enough for the smallest count to be at least ``least`` in it.

    There is none for a database of at most ``whole`` transactions (WHOLE by default), which is tried as it is.
    """
    first = max(first, n // 20)
    for name, value in parameters.items():
        number = _number(value)
        if number and any(_kind(a, name) == "countOrFraction" for a in candidates):
            share = number / n if isinstance(number, int) else number
            if 0 < share < 1:
                first = max(first, round(least / share))
    if n <= (WHOLE if whole is None else whole):
        return []
    sizes, size = [], min(first, max(n // 2, 1))
    while size <= n // 2 and len(sizes) < levels:
        sizes.append(size)
        size *= 4
    return sizes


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


def _outcome(candidates, trials, dropped, slower, rankings, results, fraction, disagreement, disagreements):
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
            "slower": [a for a in candidates if a in dropped and a in slower],
            "ranking": [{"algorithm": a, "seconds": results[a]["seconds"], "peakMemoryMB": results[a]["peakMemoryMB"],
                         "patterns": results[a]["patterns"], "fraction": fraction} for a in ranking],
            "front": [row["algorithm"] for row in paretoFront(rows)],
            "fidelities": [{"fraction": f, "ranking": r} for f, r in rankings],
            "consistency": rankingConsistency(previous[-1], ranking) if previous else None,
            "disagreement": disagreement, "disagreements": disagreements}


def select(database, profile, family, parameters, folder, output="all", backends=("cpu",), fractions=None,
           timeout=60, memoryLimitMB=4096, record=None, candidates=None, levels=3):
    """Choose an algorithm for the task; returns the candidates, every trial, the ranking and its Pareto front.

    ``record(action, arguments, result)`` is called for every trial, to put it in the ledger. ``candidates`` (a list
    of registry ids) replaces the compatible algorithms of the registry, for example after the orchestrator has left
    out those whose parameters do not match. ``levels`` is the largest number of samples.
    The candidates run in the given order, so it is best to begin with the one that is probably the fastest.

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
                "slower": [],
                "disagreement": None, "disagreements": [],
                "message": f"no available algorithm returns {output} patterns of {family} on {', '.join(backends)}"}
    n = profile["transactions"]
    if fractions is None:                                  # a small database is its own (only) sample
        whole = 500 if profile.get("kind") == "graph" else None     # a graph can be far larger than a transaction
        sizes = sampleSizes(candidates, parameters, n, levels=levels, whole=whole)
        fractions = [size / n for size in sizes] or [1.0]
    samples = sample(database, folder, [f for f in fractions if f < 1], profile) if any(f < 1 for f in fractions) \
        else {}
    samples[1.0] = str(database)
    trials, dropped, slower, alive, rankings, disagreements = [], {}, set(), list(candidates), [], []
    best = None                                            # the outcome of the last fidelity with a result
    easier = 0
    for level, fraction in enumerate(fractions):
        results = {}
        while True:
            failed = {}
            for algorithm in alive:
                target = folder / f"trial-{level}-{candidates.index(algorithm)}-{algorithm.rsplit('.', 1)[-1]}.jsonl"
                used = inSample(algorithm, parameters, fraction, profile, easier)
                least, factor = (3, 2) if fraction >= 1 else (5, 4)
                limit = max(least, factor * min(row["seconds"] for row in results.values())) if results else FIRST
                result = run(algorithm, samples[fraction], used, target, profile["separator"], min(timeout, limit),
                             memoryLimitMB)
                result["fraction"] = fraction
                trials.append(result)
                if record:
                    record("trial", {"algorithm": algorithm, "fraction": fraction, "parameters": used},
                           {key: result.get(key) for key in ("status", "patterns", "seconds", "peakMemoryMB",
                                                              "candidates", "message")})
                if result["status"] == "ok":
                    results[algorithm] = result
                else:
                    if result["status"] == "timeout" and results and fraction >= 1:
                        slower.add(algorithm)
                    failed[algorithm] = f"{result['status']} on {fraction:.0%} of the database: {result.get('message')}"
            slow = [a for a, r in zip(alive, trials[-len(alive):]) if r["status"] in ("timeout", "memory")]
            if results or best or not slow or easier == EASIER:
                break
            alive, easier = slow, easier + 2               # an error is not cured by an easier task
            dropped.update({a: why for a, why in failed.items() if a not in slow})
        dropped.update(failed)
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
        return _outcome(candidates, trials, dropped, slower, rankings, {}, fractions[0], None, disagreements)
    return _outcome(candidates, trials, dropped, slower, rankings, *best, disagreements)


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
        result = run(algorithm, path, dict(inSample(algorithm, extra or {}, fraction, profile), minSup=value), folder / "advice.jsonl",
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
