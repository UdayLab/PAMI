"""Parameter advice: a value for every required threshold that the user has not given, and the reason for it.

A value comes from one of three sources, and the advice names which:

- ``trial runs``: the number of patterns does not increase with minSup, minPS and minUtil. The advice therefore searches the
  largest value that gives a readable number of patterns, by runs on a sample (:func:`PAMI.agent._goal.search`), and scales
  it to the database;
- ``data``: maxPer is read from the times at which the items occur. If a pattern must be regular all the time, it is the
  largest period of the item in the middle of the frequent items; if it may pause, it is the time within which three of
  four occurrences of an item are followed by the next one. If this leaves too few patterns at every support, it is doubled;
- ``convention``: for a proportion such as minAllConf, one half. It is a place to begin and says nothing about the data.

A threshold without such a source is listed in ``open``: the user has to give it. No value comes from a language model.
"""

import time
from pathlib import Path

from PAMI import constraints
from PAMI.agent import _goal
from PAMI.agent._execute import run
from PAMI.agent._profile import sample
from PAMI.agent._select import inSample

CONTROLS = ("minSup", "minPS", "minUtil")
HALF = ("minAllConf", "minConf", "minPR")
#: families in which a pattern may pause: maxPer limits a single gap, and not the largest one
PAUSING = ("partialPeriodic", "recurring", "localPeriodic", "PartialPeriodic")
SAMPLE = 2000


def _quantile(values, share):
    values = sorted(values)
    return values[min(len(values) - 1, int(share * len(values)))]


def periods(path, sep="\t", plain=False):
    """``(support, largest period, gaps)`` of every item of a temporal database.

    The periods include the time before the first and after the last occurrence, as in the definition of periodicity. In a ``plain``
    database, without values, a colon is a part of the name of an item."""
    times, last = {}, 0
    with open(path, encoding="utf-8-sig", errors="replace") as file:
        for line in file:
            fields = [field.strip() for field in (line if plain else line.split(":")[0]).strip().split(sep)]
            if len(fields) < 2 or not fields[0].lstrip("-").isdigit():
                continue
            moment = int(fields[0])
            last = max(last, moment)
            for item in {field for field in fields[1:] if field}:
                times.setdefault(item, []).append(moment)
    found = []
    for moments in times.values():
        moments = sorted(set(moments))
        gaps = [after - before for before, after in zip(moments, moments[1:])]
        found.append((len(moments), max([moments[0], *gaps, last - moments[-1]]), gaps))
    return found


def maxPeriod(path, family, sep="\t", plain=False):
    """``(value, reason)`` for maxPer, or None if no item occurs twice."""
    found = [item for item in periods(path, sep, plain) if item[0] > 1]
    if not found:
        return None
    middle = _quantile([support for support, _, _ in found], 0.5)
    frequent = [item for item in found if item[0] >= middle]
    if any(word in family for word in PAUSING):
        value = max(1, _quantile([gap for _, _, gaps in frequent for gap in gaps], 0.75))
        return value, f"three of four occurrences of the more frequent items are followed by the next one within {value} time units"
    value = max(1, _quantile([largest for _, largest, _ in frequent], 0.5))
    return value, f"half of the more frequent items never pause longer than {value} time units"


def advise(entry, database, profile, given, folder, target=(20, 1000), trialSeconds=8, seconds=60, memoryLimitMB=4096,
           minLength=1):
    """Values for the required parameters of an algorithm that ``given`` does not hold. Only patterns with at least ``minLength``
    items count as found.

    Returns
    -------
    dict
        ``parameters`` (all of them, the given ones unchanged), ``advice`` (for every new one its ``value``, ``source`` and
        ``reason``), ``open`` (the names without a value), ``patterns`` (their number on the sample, if it was measured) and
        ``sampleFraction``.
    """
    folder, sep = Path(folder), profile["separator"]
    required = [item["name"] for item in entry["parameters"] + entry.get("mineParameters", []) if item["required"]
                and item["name"] not in ("iFile", "sep")]
    parameters, advice, open_ = dict(given), {}, []
    missing = [name for name in required if name not in parameters]

    def put(name, value, source, reason):
        parameters[name], advice[name] = value, {"value": value, "source": source, "reason": reason}

    for name in missing:
        if name == "maxPer" and "temporal" in str(profile.get("kind")).lower():
            found = maxPeriod(database, entry["family"], sep, profile["kind"] == "temporal")
            if found:
                put(name, found[0], "data", found[1])
                continue
        if name in HALF:
            put(name, 0.5, "convention", "one half is the usual value to begin with; it is not derived from your data")
        elif name == "k" or name == "minSup" and constraints.rule(entry["name"], name).kind == "positiveInt":
            put(name, 20, "convention", "20 patterns can be read; it is not derived from your data")
        elif name not in CONTROLS:
            open_.append(name)
    controls = [name for name in CONTROLS if name in missing and name not in parameters]
    outcome = {"parameters": parameters, "advice": advice, "open": open_ + (controls if open_ else []), "patterns": None,
               "sampleFraction": None}
    if open_ or not controls and "maxPer" not in advice:
        return outcome
    n = profile["transactions"]
    fraction = min(1.0, SAMPLE / n)
    path = str(database) if fraction >= 1 else sample(database, folder, [fraction], profile)[fraction]
    end, failure = time.monotonic() + seconds, []
    least = f"of {minLength} or more items " if minLength > 1 else ""

    def trial(values, searching=()):
        """The number of patterns with these values, or None if a limit was exceeded."""
        if time.monotonic() > end:
            raise StopIteration("the time for the advice is over")
        # the given counts are those of the whole database; the searched ones and the 1 of a control are those of the sample
        result = run(entry["id"], path, {**inSample(entry["id"], {name: value for name, value in values.items() if name not in searching},
                                                    fraction, profile), **{name: values[name] for name in searching if name in values}}, folder / "advice.jsonl", sep, trialSeconds, memoryLimitMB)
        if result["status"] == "error":
            failure.append(f"{result.get('error')}: {result.get('message')}")
            raise StopIteration
        return _goal.count(result["output"], minLength) if result["status"] == "ok" else None

    def searched():
        """Set every control, one after another; returns the number of patterns, or None if no trial run ended."""
        found = None
        if not controls:
            try:
                return trial(parameters)
            except StopIteration:
                return None
        for name in controls:
            parameters.pop(name, None)
        for position, control in enumerate(controls):
            others = {name: 1 for name in controls[position + 1:]}     # not limiting yet
            goal = _goal.normalize({"minPatterns": target[0], "maxPatterns": max(target[0], target[1] // 2 ** position), "minLength": minLength})

            def measure(value, control=control, others=others):
                return trial({**parameters, **others, control: value}, (control, *others))

            high = _goal.upperBound(control, path, max(1, round(n * fraction)), sep)
            _, trail, _ = _goal.search(measure, goal, max(1, high // 2), high, 30)
            trail = [step for step in trail if step[1] is not None]
            if failure or not trail:
                return None
            value, found = min(trail, key=lambda step: (_goal.distance(goal, step[1]), -step[0]))
            put(control, max(1, round(value / fraction)), "trial runs", f"it gives {found} patterns {least}on " + (
                "your database" if fraction >= 1 else f"a sample of {fraction:.1%} of your database"))
        return found

    patterns, first = searched(), parameters.get("maxPer")
    best = (patterns, dict(parameters), dict(advice))
    while patterns is not None and patterns < target[0] and "maxPer" in advice and time.monotonic() < end \
            and parameters["maxPer"] < 64 * first:                     # no support is low enough: the period is too strict
        put("maxPer", 2 * parameters["maxPer"], "data and trial runs", f"a maxPer of {first}, read from the items, left only "
            f"{best[0] if best[1]['maxPer'] == first else 'a few'} patterns {least}in the trial run; this is the smallest of the doubled "
            "values that gave the most")
        patterns = searched()
        if patterns is not None and patterns > best[0]:                # a longer period that adds nothing says less
            best = (patterns, dict(parameters), dict(advice))
    if best[0] is not None:
        patterns = best[0]
        parameters.update(best[1])
        advice.clear()
        advice.update(best[2])
    if not controls and not failure:                                   # the value from the data stands without a trial run, too
        return dict(outcome, patterns=patterns, sampleFraction=round(fraction, 6))
    if patterns is None or any(name not in parameters for name in controls):
        return dict(outcome, open=[name for name in controls if name not in parameters] or controls,
                    error=failure[0] if failure else "no trial run ended in time")
    return dict(outcome, patterns=patterns, sampleFraction=round(fraction, 6))
