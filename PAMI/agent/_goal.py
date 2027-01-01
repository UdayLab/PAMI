"""Goals on the result: the agent adjusts a threshold, or the algorithm, until a run satisfies them.

A user often knows how many patterns are useful but not which threshold gives them. A *goal* states the least and the
largest number of patterns, counting only patterns with at least ``minLength`` items. The loop is

1. run the algorithm, 2. *judge* the result by counting its patterns, 3. stop if the goal is met, and otherwise
4. adjust the *control*, the one threshold that the user has not given, and repeat within the budget.

The judgement is a count and never the opinion of a language model. The number of patterns does not increase with a
control such as minSup (the maximal patterns excepted, for which the search is a heuristic). The search therefore
keeps the largest value with too many patterns and the smallest value with too few, and halves the interval between
them; the values are integers, so that it ends. It approaches from the strict side, since a threshold that is too low
can produce more patterns than memory can hold, and a run that exceeds a limit counts as one with too many patterns.
A threshold that the user has given is never changed.
"""

import json

# the thresholds that can be adjusted, in the order in which a missing one is chosen; k is the number of patterns
CONTROLS = ("minSup", "minPS", "minUtil", "k")

SCHEMA = {
    "type": "object",
    "properties": {"minPatterns": {"type": "integer"}, "maxPatterns": {"type": "integer"},
                   "minLength": {"type": "integer"}},
    "required": [],
    "additionalProperties": False,
}


def normalize(goal):
    """The goal with every bound: ``minPatterns`` (default 1), ``maxPatterns`` (None: no bound) and ``minLength``.

    Raises
    ------
    ValueError
        If a bound is not an int of at least 1, no number of patterns is given, or the bounds contradict each other.
    """
    goal = {name: value for name, value in goal.items() if value is not None}
    unknown = sorted(set(goal) - set(SCHEMA["properties"]))
    if unknown:
        raise ValueError(f"a goal has no {', '.join(unknown)}; it has {', '.join(SCHEMA['properties'])}")
    for name, value in goal.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name}={value!r} of the goal is invalid: it must be an int of at least 1")
    if "minPatterns" not in goal and "maxPatterns" not in goal:
        raise ValueError("a goal needs minPatterns or maxPatterns")
    goal = {"minPatterns": goal.get("minPatterns", 1), "maxPatterns": goal.get("maxPatterns"),
            "minLength": goal.get("minLength", 1)}
    if goal["maxPatterns"] is not None and goal["minPatterns"] > goal["maxPatterns"]:
        raise ValueError("minPatterns of the goal is larger than maxPatterns")
    return goal


def describe(goal):
    """The goal in words."""
    low, high = goal["minPatterns"], goal["maxPatterns"]
    number = f"at least {low}" if high is None else f"exactly {low}" if low == high else f"{low} to {high}"
    return f"{number} patterns" + (f" of {goal['minLength']} or more items" if goal["minLength"] > 1 else "")


def count(path, minLength=1):
    """The number of patterns with at least ``minLength`` items in a file of patterns."""
    with open(path, encoding='utf-8-sig') as file:
        return sum(len(json.loads(line)["items"]) >= minLength for line in file)


def judge(goal, number):
    """``'met'``, ``'few'`` or ``'many'``; ``number`` None stands for a run that exceeded a limit."""
    if number is None or goal["maxPatterns"] is not None and number > goal["maxPatterns"]:
        return "many"
    return "few" if number < goal["minPatterns"] else "met"


def distance(goal, number):
    """How far a number of patterns is from the goal; 0 if it is met."""
    if number is None:
        return float("inf")
    if number < goal["minPatterns"]:
        return goal["minPatterns"] - number
    return max(0, number - goal["maxPatterns"]) if goal["maxPatterns"] is not None else 0


def search(measure, goal, start, high, rounds):
    """Adjust an integer control in [1, ``high``], from ``start``, until the goal is met.

    ``measure(value)`` runs the algorithm and returns the number of patterns, or None if a limit was exceeded; it may
    raise ``StopIteration`` when the budget is spent. Returns ``(met, trail, why)``: whether the goal is met, the list
    of ``(value, number)`` tried, and why the search ended.
    """
    tooLow, tooHigh, value, trail = 0, high + 1, max(1, min(start, high)), []
    while len(trail) < rounds:
        try:
            number = measure(value)
        except StopIteration as stopped:
            return False, trail, str(stopped) or "the time budget is spent"
        trail.append((value, number))
        verdict = judge(goal, number)
        if verdict == "met":
            return True, trail, "the goal is met"
        if verdict == "many":
            tooLow = value
            value = (value + tooHigh) // 2 if tooHigh <= high else min(high, 2 * value)
        else:
            tooHigh = value
            value = (tooLow + value) // 2 if tooLow else value // 2
        if value <= tooLow or value >= tooHigh or value < 1:
            if tooHigh == 1:
                return False, trail, "even the lowest threshold gives fewer patterns"
            if tooLow == high:
                return False, trail, "even the highest threshold gives more patterns"
            return False, trail, f"no value between {tooLow} and {tooHigh} is left"
    return False, trail, f"the {rounds} rounds are used up"


def searchTopK(measure, goal, start, rounds, exhausted):
    """Adjust the number k of a top-k miner, from ``start``, until enough patterns are as long as the goal asks; the
    number of patterns increases with k, whereas it decreases with the thresholds of :func:`search`. ``exhausted()``
    says whether the last run returned fewer than k patterns, so that a larger k returns no more."""
    low, high, value, trail = 0, None, max(1, start), []
    while len(trail) < rounds:
        try:
            number = measure(value)
        except StopIteration as stopped:
            return False, trail, str(stopped) or "the time budget is spent"
        trail.append((value, number))
        verdict = judge(goal, number)
        if verdict == "met":
            return True, trail, "the goal is met"
        if verdict == "few":
            if exhausted():
                return False, trail, "the database has no more such patterns"
            low = value
        else:
            high = value
        value = 2 * value if high is None else (low + high) // 2
        if value <= low:
            return False, trail, f"no value between {low} and {high} is left"
    return False, trail, f"the {rounds} rounds are used up"


def upperBound(control, database, transactions, separator="\t"):
    """The largest useful value of a control: the number of transactions, or the total utility for minUtil."""
    if control != "minUtil":
        return max(1, transactions)
    total = 0.0
    with open(database, encoding="utf-8-sig", errors="replace") as file:
        for line in file:
            fields = line.split(":")
            if len(fields) >= 3:
                total += float(fields[-2])
    return max(1, int(total))
