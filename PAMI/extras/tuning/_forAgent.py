"""The connection of the tuner to PAMI.agent: which algorithms are worth a trial, and what a full run teaches.

What a run teaches is the file ``tuner.json`` in the folder of its experiment. It holds the features of the task and the
runtime, but no transaction and no name of an item. Whoever deletes the experiment deletes it, too.
"""

import json
from functools import lru_cache
from pathlib import Path

from PAMI.extras.tuning.experiments import OPTIONS
from PAMI.extras.tuning.tuner import Tuner

FILE, KEEP, FACTOR = "tuner.json", 3, 3.0                  # a trial for KEEP algorithms, at most FACTOR times the fastest
KNOWN = {"minSup", "minPS", "minUtil", "maxPer", "minAllConf", *OPTIONS}


@lru_cache(maxsize=1)
def _delivered():
    return Tuner()


def _tuner(folder):
    """The delivered tuner together with the runs of the user that the folder of the experiments holds."""
    tuner, own = _delivered(), []
    for path in sorted(Path(folder).glob(f"*/{FILE}"))[-500:] if folder else []:
        try:
            own.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    tuner.ownRecords = own
    return tuner


def advise(database, family, output, parameters, sep, folder, memoryLimitMB=None):
    """The ids of the algorithms to ``keep`` for the trials, those that are ``known``, and the reason.

    ``seconds`` is the predicted runtime of the fastest one.
    """
    if other := sorted(set(parameters) - KNOWN):
        return {"reliable": False, "keep": [], "known": [], "reason": f"the tuner does not know {', '.join(other)}"}
    found = _tuner(folder).recommend(database, family, parameters, output, sep, memoryLimitMB)
    best = {}
    for row in found["ranking"]:
        best.setdefault(row["algorithm"], row)
    rows = list(best.values())
    # a reliable prediction rules out the slow ones; for a task unlike the known ones the trials decide between KEEP
    near = [r for r in rows if not found["reliable"] or r["seconds"] <= FACTOR * rows[0]["seconds"]][:KEEP]
    keep = [r["algorithm"] for r in (near if len(near) > 1 else rows[:2])]
    return {"reliable": found["reliable"], "seconds": rows[0]["seconds"] if rows else None,
            "reason": found["reason"], "keep": keep, "known": list(best),
            "features": found["features"], "family": family, "output": output}


def remember(experiment, algorithm, parameters, result, limit):
    """Write ``tuner.json`` of an experiment whose plan the tuner has seen."""
    try:
        entries = [json.loads(line) for line in experiment.path("ledger.jsonl").read_text(encoding="utf-8").splitlines()]
        advice = next(e["result"] for e in reversed(entries) if e.get("action") == "tuner")
    except (OSError, ValueError, StopIteration):
        return
    if not advice.get("features") or limit is None and result["status"] != "ok":
        return
    options = {row: values[0] for row, values in OPTIONS.items()
               if any(r["algorithm"] == algorithm and row in r["options"] for rs in
                      _delivered().groups.get((advice["family"], advice["output"]), {}).values() for r in rs)}
    options.update({name: value for name, value in parameters.items() if name in options})
    record = {"family": advice["family"], "output": advice["output"], "features": advice["features"],
              "algorithm": algorithm, "options": options, "limit": limit or 0, "status": result["status"],
              "seconds": result.get("seconds"), "peakMemoryMB": result.get("peakMemoryMB"),
              "patterns": result.get("patterns")}
    experiment.path(FILE).write_text(json.dumps(record), encoding="utf-8")
