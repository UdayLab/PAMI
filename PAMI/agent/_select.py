"""Algorithm selection and threshold advice: deterministic, measured on samples of the user's database.

Selection (the Algorithm Discovery and Optimization agents):

1. the candidates are the available algorithms that return exactly the requested patterns (same family and output)
   on the allowed backends, from the registry; algorithms that the correctness benchmark lists as known failures are
   excluded;
2. every candidate runs on a small sample; a candidate whose patterns differ from those of the majority is dropped,
   since a fast but wrong algorithm must never be chosen;
3. successive halving: the faster half (by runtime, then memory) moves on to a sample twice as large, until one
   fidelity is left or the full database is reached;
4. the result is the ranking at the last fidelity and its Pareto front of runtime against peak memory, since the
   fastest algorithm is not always the one that fits in memory.

The ranking measured on a sample need not be the ranking on the whole database; the result therefore records every
measurement, and :func:`rankingConsistency` gives Kendall's tau between two fidelities so that this can be checked.

Threshold advice (the Parameter Advisor): the number of patterns does not increase when minSup increases, since
support is anti-monotone; :func:`adviseMinSup` therefore finds by bisection a minSup, as a proportion of the
transactions, whose number of patterns on a sample lies in a target range, in O(log(1 / resolution)) runs.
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


def select(database, profile, family, parameters, folder, output="all", backends=("cpu",), fractions=None,
           timeout=60, memoryLimitMB=4096, record=None):
    """Choose an algorithm for the task; returns the candidates, every trial, the ranking and its Pareto front.

    ``record(action, arguments, result)`` is called for every trial, to put it in the ledger.
    """
    folder = Path(folder)
    candidates = [entry["id"] for entry in compatible(family, output, backends)]
    if not candidates:
        return {"candidates": [], "trials": [], "ranking": [], "front": [], "dropped": {},
                "message": f"no available algorithm returns {output} patterns of {family} on {', '.join(backends)}"}
    n = profile["transactions"]
    if fractions is None:                                  # samples of about 500, 1000, 2000, ... transactions
        fractions, size = [], 500
        while size < n and len(fractions) < 4:
            fractions.append(size / n)
            size *= 2
        fractions.append(1.0)
    samples = sample(database, folder, [f for f in fractions if f < 1], profile)
    samples[1.0] = str(database)
    trials, dropped, alive, rankings = [], {}, list(candidates), []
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
        # agreement: keep the algorithms whose patterns equal those of the largest group
        groups = {}
        for algorithm, result in results.items():
            groups.setdefault(_signature(result["output"]), []).append(algorithm)
        if groups:
            majority = max(groups.values(), key=len)
            for signature, members in groups.items():
                if members is not majority:
                    for algorithm in members:
                        dropped[algorithm] = (f"its patterns on {fraction:.0%} of the database differ from those of "
                                              f"{', '.join(a.rsplit('.', 1)[-1] for a in majority)}")
                        results.pop(algorithm)
        ranking = sorted(results, key=lambda a: (results[a]["seconds"], results[a]["peakMemoryMB"]))
        rankings.append((fraction, ranking))
        last = level == len(fractions) - 1
        if last or len(ranking) <= 1:
            rows = [dict(results[a], algorithm=a) for a in ranking]
            return {"candidates": candidates, "trials": trials, "dropped": dropped,
                    "ranking": [{"algorithm": a, "seconds": results[a]["seconds"],
                                 "peakMemoryMB": results[a]["peakMemoryMB"], "patterns": results[a]["patterns"],
                                 "fraction": fraction} for a in ranking],
                    "front": [row["algorithm"] for row in paretoFront(rows)],
                    "fidelities": [{"fraction": f, "ranking": r} for f, r in rankings],
                    "consistency": rankingConsistency(rankings[-2][1], ranking) if len(rankings) > 1 else None}
        alive = ranking[:max(2, (len(ranking) + 1) // 2)] if len(ranking) > 2 else ranking


def adviseMinSup(algorithm, database, profile, folder, target=(100, 10000), resolution=0.001, timeout=60,
                 memoryLimitMB=4096, extra=None, record=None, sampleSize=2000):
    """A proportional minSup whose number of patterns on a sample lies within ``target`` (low, high).

    Returns the proportion, the number of patterns at it, and every probe. Because the count does not increase with
    minSup, bisection on [resolution, 1] needs about log2(1 / resolution) runs; a probe that exceeds the time or
    memory limit counts as too many patterns.
    """
    folder = Path(folder)
    n = profile["transactions"]
    fraction = min(1.0, sampleSize / n)
    path = str(database) if fraction >= 1 else sample(database, folder, [fraction], profile)[fraction]
    low, high = resolution, 1.0
    probes, best = [], None

    def count(value):
        result = run(algorithm, path, dict(extra or {}, minSup=value), folder / "advice.jsonl",
                     profile["separator"], timeout, memoryLimitMB)
        found = result.get("patterns") if result["status"] == "ok" else None
        probes.append({"minSup": round(value, 6), "patterns": found, "status": result["status"]})
        if record:
            record("thresholdProbe", {"algorithm": algorithm, "minSup": value, "sample": fraction}, probes[-1])
        return found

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
        found = count(high)
        best = (high, found)
    return {"minSup": round(best[0], 6), "patterns": best[1], "probes": probes, "sampleFraction": round(fraction, 6),
            "target": list(target)}
