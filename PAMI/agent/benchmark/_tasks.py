"""The tasks of the benchmark of PAMI.agent: requests with known correct answers.

Every task has a small database, made from a fixed seed, a request in natural language and the specification that a
correct reading of the request gives. The check of a task compares the whole outcome with the answer of
:mod:`PAMI.agent.benchmark._truth`, or, for a planted pattern, with what was planted. The abilities are

- ``request``: the right patterns for a request of a user who may not know the name of the family;
- ``clarify``: asking, rather than guessing, when the request lacks a threshold or does not fit;
- ``goal``: reaching a goal on the result, such as a number of patterns, which the user states instead of a threshold;
- ``validate``: confirming a correct result, and detecting a wrong one, independently of the algorithm;
- ``significance``: telling patterns from combinations that chance alone produces;
- ``explain``: detecting numbers in an explanation that the result does not support;
- ``prepare``: mining a raw table, every step of its preparation being approved by the user;
- ``memory``: using, showing and deleting what was done in an earlier session.
"""

import random
from dataclasses import dataclass, field

from PAMI.agent.benchmark import _truth

ABILITIES = ("request", "clarify", "goal", "validate", "significance", "explain", "prepare", "memory")


@dataclass
class Task:
    """A task: ``check(run)`` returns None if it is solved and the reason otherwise; ``run`` is a
    :class:`PAMI.agent.benchmark.Runner`."""

    id: str
    ability: str
    request: str
    spec: dict
    check: object
    files: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)


# ---- databases

def _baskets(seed, rows, items, planted=(), rate=0.3):
    """Independent items with the probability ``rate``, and planted sets [(items, probability)]."""
    draw = random.Random(seed)
    database = []
    for _ in range(rows):
        row = {item for item in items if draw.random() < rate}
        for pattern, probability in planted:
            if draw.random() < probability:
                row |= set(pattern)
        database.append({item: 1 for item in sorted(row or {draw.choice(items)})})
    return database


def _valued(seed, rows, items, low, high, digits=None, rate=0.5):
    draw = random.Random(seed)
    value = lambda: draw.randint(low, high) if digits is None else round(draw.uniform(low, high), digits)
    return [{item: value() for item in items if draw.random() < rate} or {items[0]: value()} for _ in range(rows)]


def _plain(database):
    return "".join("\t".join(row) + "\n" for row in database)


def _temporal(database):
    return "".join("\t".join([str(number), *row]) + "\n" for number, row in enumerate(database, 1))


def _utility(database):
    return "".join("\t".join(row) + f":{sum(row.values())}:" + "\t".join(map(str, row.values())) + "\n"
                   for row in database)


def _degrees(database):
    return "".join("\t".join(row) + ":" + "\t".join(map(str, row.values())) + "\n" for row in database)


def _sequences(rows):
    return "".join("\t-1\t".join(row) + "\t-1\t-2\n" for row in rows)


SHOP = _baskets(1, 60, ["bread", "milk", "butter", "jam", "tea", "eggs"], [(("bread", "butter", "jam"), 0.3)])
LOG = _baskets(2, 80, ["login", "backup", "alarm", "update", "scan"], [(("backup", "scan"), 0.4)])
SALES = _valued(3, 50, ["pen", "ink", "paper", "glue", "tape"], 1, 9)
SENSORS = _baskets(4, 60, ["s1", "s2", "s3", "s4", "s5"], [(("s1", "s2", "s3"), 0.3), (("s4", "s5"), 0.3)], 0.35)
NEIGHBOURS = {"s1": {"s2"}, "s2": {"s1", "s3"}, "s3": {"s2", "s4"}, "s4": {"s3", "s5"}, "s5": {"s4"}}
FUZZY = _valued(5, 40, ["heat.high", "rain.low", "wind.high", "smog.high"], 0.1, 0.9, 1)
PROBABLE = _valued(6, 40, ["car", "bus", "bike", "tram"], 0.1, 0.9, 1)
VISITS = [[draw.choice(["home", "search", "cart", "pay"]) for _ in range(draw.randint(2, 5))]
          for draw in (random.Random(700 + number) for number in range(40))]
# 12 items that are independent of each other, with one planted pair and one planted triple
NOISE_ITEMS = [f"i{n:02}" for n in range(12)]
NOISE = _baskets(8, 400, NOISE_ITEMS, rate=0.4)
PLANTED = _baskets(9, 400, NOISE_ITEMS, [(("i03", "i07"), 0.15), (("i01", "i05", "i10"), 0.15)], 0.3)


# ---- checks

def _normal(patterns):
    return {frozenset(items): list(values) for items, values in patterns.items()}


def _difference(found, expected, values=1):
    """The reason why the patterns or their first ``values`` measures differ, or None."""
    missing, extra = set(expected) - set(found), set(found) - set(expected)
    if missing or extra:
        return f"{len(missing)} patterns missing, {len(extra)} too many, of {len(expected)}"
    wrong = [pattern for pattern in expected
             if any(abs(a - b) > 1e-6 * max(1, abs(b)) for a, b in zip(found[pattern][:values], expected[pattern]))
             or len(found[pattern]) < values]
    return f"{len(wrong)} patterns with wrong values" if wrong else None


def _exactly(expected, values=1, ordered=False):
    def check(run):
        result = run.mine()
        if result.state != "COMPLETED":
            return f"{result.state}: {result.reason}"
        found = result.getPatterns()
        return _difference(found if ordered else _normal(found), expected, values)
    return check


def _asks(*words):
    def check(run):
        result = run.mine()
        if result.state != "REQUIRES_USER_INPUT":
            return f"the agent did not ask but ended with {result.state}"
        reason = result.reason.lower()
        return None if not words or any(word.lower() in reason for word in words) else \
            f"the question does not name what is missing: {result.reason[:200]}"
    return check


def _goal(low, high, length=1, complete=None):
    """The number of patterns with at least ``length`` items is in the range, every value is right, one approval."""
    def check(run):
        result = run.mine()
        if result.state != "COMPLETED":
            return f"{result.state}: {result.reason}"
        found = _normal(result.getPatterns())
        number = sum(len(pattern) >= length for pattern in found)
        if not low <= number <= high:
            return f"{number} patterns, the goal is {low} to {high}"
        if run.approvals != 1:
            return f"{run.approvals} approvals instead of one"
        everything = complete(found) if complete else None
        return everything and f"the result is not the complete set for its thresholds: {everything}"
    return check


def _completeFrequent(database):
    def check(found):
        lowest = min(values[0] for values in found.values())
        return _difference(found, _truth.frequent(database, lowest))
    return check


def _unreachable(run):
    result = run.mine()
    if result.state == "COMPLETED" and (result.extra.get("goal") or {}).get("met") is False:
        return None
    return f"the agent did not say that the goal cannot be reached ({result.state}: {result.reason[:100]})"


def _confirmed(run):
    result = run.mine()
    status = (result.validation or {}).get("status")
    return None if result.state == "COMPLETED" and status == "validated" else f"{result.state}, validation: {status}"


def _detected(corrupt):
    """The full run and every other run return a wrong result; the validation must not accept it."""
    def check(run):
        result = run.mine(corrupt=corrupt)
        return None if result.state == "VALIDATION_FAILED" else f"the wrong result ended with {result.state}"
    return check


def _dropPattern(patterns):
    longest = max(patterns, key=lambda record: len(record["items"]))
    return [record for record in patterns if record is not longest]


def _raiseValue(patterns):
    return [dict(record, values=[record["values"][0] + 1, *record["values"][1:]]) if number == 0 else record
            for number, record in enumerate(patterns)]


def _significant(planted, falseAllowed):
    def check(run):
        result = run.mine()
        if result.state != "COMPLETED":
            return f"{result.state}: {result.reason}"
        found = {pattern for pattern in _normal(result.getPatterns()) if len(pattern) > 1}
        planted_ = [frozenset(pattern) for pattern in planted]
        missing = [sorted(pattern) for pattern in planted_ if pattern not in found]
        # a subset of a planted pattern, or a planted pattern with a part of another, is not due to chance
        false = [pattern for pattern in found if not any(len(pattern & real) > 1 for real in planted_)]
        if missing:
            return f"missed the planted patterns {missing}"
        return f"{len(false)} patterns are due to chance" if len(false) > falseAllowed else None
    return check


def _explanation(text, supported):
    def check(run):
        from PAMI.agent import checkExplanation

        result = run.mine()
        answer = checkExplanation(text, result)
        return None if (answer["status"] == "supported") == supported else f"judged as {answer['status']}: {text}"
    return check


def _prepared(expected, steps=1):
    def check(run):
        result = run.mine()
        if result.state != "COMPLETED":
            return f"{result.state}: {result.reason}"
        if run.preparationApprovals < steps:
            return f"{run.preparationApprovals} steps were approved, at least {steps} were needed"
        return _difference(_normal(result.getPatterns()), expected)
    return check


def _again(expected, request, spec):
    def check(run):
        run.mine()
        result = run.mine(request=request, spec=spec, database=None)
        if result.state != "COMPLETED":
            return f"{result.state}: {result.reason}"
        return _difference(_normal(result.getPatterns()), expected)
    return check


def _forgets(run):
    from PAMI.agent import Memory

    run.mine()
    memory = Memory(run.experiments)
    entries = memory.entries()
    if len(entries) != 1 or "minSup" not in str(entries[0]):
        return f"{len(entries)} entries after one experiment"
    memory.delete(entries[0]["id"])
    result = run.mine(request="Repeat my last analysis", spec={"previous": True}, database=None)
    if memory.entries() and result.state == "COMPLETED":
        return "the deleted entry was used"
    return None if result.state == "REQUIRES_USER_INPUT" else f"{result.state} without anything to repeat"


# ---- raw tables

def _longTable(database):
    draw = random.Random(11)
    rows = [f"{1000 + number},{item},{draw.randint(1, 5)}" for number, row in enumerate(database) for item in row]
    draw.shuffle(rows)
    return "receipt,product,quantity\n" + "\n".join(rows) + "\n"


def _binaryTable(database):
    items = sorted({item for row in database for item in row})
    return ",".join(["id", *items]) + "\n" + "".join(
        ",".join([str(number), *("1" if item in row else "0" for item in items)]) + "\n"
        for number, row in enumerate(database, 1))


def _categories(seed, rows):
    draw = random.Random(seed)
    table = []
    for _ in range(rows):
        weather = draw.choice(["sunny", "rainy", "cloudy"])
        table.append({"weather": weather, "road": "wet" if weather == "rainy" else draw.choice(["dry", "wet"]),
                      "traffic": draw.choice(["low", "high"])})
    return table


TABLE = _categories(12, 50)
TABLE_ROWS = [{f"{name}={value}": 1 for name, value in row.items()} for row in TABLE]


def _missingTable(table):
    lines = [",".join(row.values()) for row in table]
    return "weather,road,traffic\n" + "\n".join(lines) + "\n,,\nn/a,,\n"


# ---- the tasks

def _spec(family, output="all", **parameters):
    return {"family": family, "output": output, "parameters": parameters}


def _request(name, request, spec, text, expected, values=1, ordered=False, files=None, parameters=None):
    return Task(name, "request", request, spec, _exactly(expected, values, ordered),
                {"database": text, **(files or {})}, parameters or {})


_shop, _log = _plain(SHOP), _temporal(LOG)
_neighbours = {"neighbours": "".join("\t".join([a, *sorted(b)]) + "\n" for a, b in NEIGHBOURS.items())}
_nFile = {"nFile": "neighbours"}

TASKS = [
    _request("frequent-count", "Which products are bought together in at least 12 receipts?",
             _spec("frequentPattern", minSup=12), _shop, _truth.frequent(SHOP, 12)),
    _request("frequent-share", "Find all sets of products that appear in 25% of the receipts or more.",
             _spec("frequentPattern", minSup=0.25), _shop, _truth.frequent(SHOP, 15)),
    _request("maximal", "I want only the largest product sets that occur at least 10 times, no subsets of them.",
             _spec("frequentPattern", "maximal", minSup=10), _shop, _truth.maximal(SHOP, 10)),
    _request("closed", "Mine the closed itemsets with a minimum support of 9.",
             _spec("frequentPattern", "closed", minSup=9), _shop, _truth.closed(SHOP, 9)),
    _request("correlated", "Which products occur together in at least 8 receipts and are strongly associated, with an "
             "all-confidence of at least 0.5?", _spec("correlatedPattern", minSup=8, minAllConf=0.5), _shop,
             _truth.correlated(SHOP, 8, 0.5), 2),
    _request("periodic", "Which events happen together at least 20 times and never stay away for more than 9 time "
             "units?", _spec("periodicFrequentPattern", minSup=20, maxPer=9), _log,
             _truth.periodicFrequent(LOG, 20, 9), 2),
    _request("partial-periodic", "Find partial periodic patterns: at least 15 reappearances within 3 time units.",
             _spec("partialPeriodicPattern", minPS=15, maxPer=3), _log, _truth.partialPeriodic(LOG, 15, 3)),
    _request("utility", "Which combinations of articles earned at least 150 in total?",
             _spec("highUtilityPattern", minUtil=150), _utility(SALES), _truth.highUtility(SALES, 150)),
    _request("neighbours", "Which neighbouring sensors are active together at least 15 times?",
             _spec("georeferencedFrequentPattern", minSup=15), _plain(SENSORS),
             _truth.neighbouring(_truth.frequent(SENSORS, 15), NEIGHBOURS), 1, False, _neighbours, _nFile),
    _request("uncertain", "The numbers are detection probabilities. Which vehicles appear together with an expected "
             "support of at least 3?", _spec("uncertainFrequentPattern", minSup=3), _degrees(PROBABLE),
             _truth.uncertainFrequent(PROBABLE, 3)),
    _request("sequential", "In which order do at least 12 visitors go through the pages of the site?",
             _spec("sequentialPattern", minSup=12), _sequences(VISITS), _truth.sequential(VISITS, 12), 1, True),

    Task("ask-maxPer", "clarify", "Find the periodic-frequent patterns with a minimum support of 20.",
         _spec("periodicFrequentPattern", minSup=20), _asks("maxPer"), {"database": _log}),
    Task("ask-utility", "clarify", "Show me the high-utility patterns.", _spec("highUtilityPattern"),
         _asks("minUtil"), {"database": _utility(SALES)}),
    Task("ask-kind", "clarify", "Which product sets have a high utility, at least 100?",
         _spec("highUtilityPattern", minUtil=100), _asks("utility"), {"database": _shop}),
    Task("ask-neighbours", "clarify", "Which neighbouring sensors are active together at least 15 times?",
         _spec("georeferencedFrequentPattern", minSup=15), _asks("nFile", "neighbour"), {"database": _plain(SENSORS)}),

    Task("goal-range", "goal", "Give me between 10 and 20 frequent patterns.",
         dict(_spec("frequentPattern"), goal={"minPatterns": 10, "maxPatterns": 20}),
         _goal(10, 20, complete=_completeFrequent(SHOP)), {"database": _shop}),
    Task("goal-length", "goal", "Find frequent patterns so that I get 3 to 12 combinations of at least three products.",
         dict(_spec("frequentPattern"), goal={"minPatterns": 3, "maxPatterns": 12, "minLength": 3}),
         _goal(3, 12, 3, _completeFrequent(SHOP)), {"database": _shop}),
    Task("goal-utility", "goal", "I need 5 to 10 high-utility patterns.",
         dict(_spec("highUtilityPattern"), goal={"minPatterns": 5, "maxPatterns": 10}),
         _goal(5, 10, complete=lambda found: _difference(found, _truth.highUtility(
             SALES, min(values[0] for values in found.values())))), {"database": _utility(SALES)}),
    Task("goal-periodic", "goal", "Find 4 to 8 periodic-frequent patterns with a maximum periodicity of 15.",
         dict(_spec("periodicFrequentPattern", maxPer=15), goal={"minPatterns": 4, "maxPatterns": 8}),
         _goal(4, 8), {"database": _log}),
    Task("goal-unreachable", "goal", "Give me at least 5000 frequent patterns.",
         dict(_spec("frequentPattern"), goal={"minPatterns": 5000}), _unreachable, {"database": _shop}),

    *[Task(f"validate-{name}", "validate", "", spec, _confirmed, {"database": text, **files}, parameters)
      for name, spec, text, files, parameters in [
          ("frequent", _spec("frequentPattern", minSup=12), _shop, {}, {}),
          ("maximal", _spec("frequentPattern", "maximal", minSup=10), _shop, {}, {}),
          ("correlated", _spec("correlatedPattern", minSup=8, minAllConf=0.5), _shop, {}, {}),
          ("partial-periodic", _spec("partialPeriodicPattern", minPS=15, maxPer=3), _log, {}, {}),
          ("utility", _spec("highUtilityPattern", minUtil=150), _utility(SALES), {}, {}),
          ("neighbours", _spec("georeferencedFrequentPattern", minSup=15), _plain(SENSORS), _neighbours, _nFile),
          ("fuzzy", _spec("fuzzyFrequentPattern", minSup=3), _degrees(FUZZY), {}, {}),
          ("uncertain", _spec("uncertainFrequentPattern", minSup=3), _degrees(PROBABLE), {}, {}),
          ("sequential", _spec("sequentialPattern", minSup=12), _sequences(VISITS), {}, {})]],
    Task("detect-missing", "validate", "", _spec("highUtilityPattern", minUtil=150), _detected(_dropPattern),
         {"database": _utility(SALES)}),
    Task("detect-value", "validate", "", _spec("correlatedPattern", minSup=8, minAllConf=0.5), _detected(_raiseValue),
         {"database": _shop}),

    Task("significant-planted", "significance", "Which items really belong together, not just by chance? Use a "
         "minimum support of 30.", dict(_spec("frequentPattern", minSup=30), significant=True),
         _significant([("i03", "i07"), ("i01", "i05", "i10")], 1), {"database": _plain(PLANTED)}),
    Task("significant-none", "significance", "Find the statistically significant item combinations with a minimum "
         "support of 30.", dict(_spec("frequentPattern", minSup=30), significant=True), _significant([], 0),
         {"database": _plain(NOISE)}),

    *[Task(f"explain-{name}", "explain", "", _spec("frequentPattern", minSup=12), _explanation(text, supported),
           {"database": _shop}) for name, text, supported in [
          ("right", "There are {n} patterns. {{bread, butter}} occurs in {bb} of the 60 receipts, which is {share}%."
           .format(n=len(_truth.frequent(SHOP, 12)), bb=_truth.frequent(SHOP, 12)[frozenset(["bread", "butter"])][0],
                   share=round(100 * _truth.frequent(SHOP, 12)[frozenset(["bread", "butter"])][0] / 60)), True),
          ("wrong-count", f"The run found {len(_truth.frequent(SHOP, 12)) + 3} patterns.", False),
          ("wrong-support", "Bread and butter were bought together {} times.".format(
              _truth.frequent(SHOP, 12)[frozenset(["bread", "butter"])][0] + 2), False),
          ("wrong-share", "Bread and butter are together in 97% of the receipts.", False)]],

    Task("prepare-long", "prepare", "Which products are bought together in at least 12 receipts?",
         _spec("frequentPattern", minSup=12), _prepared(_truth.frequent(SHOP, 12)), {"database.csv": _longTable(SHOP)}),
    Task("prepare-binary", "prepare", "Which products are bought together in at least 12 receipts?",
         _spec("frequentPattern", minSup=12), _prepared(_truth.frequent(SHOP, 12)),
         {"database.csv": _binaryTable(SHOP)}),
    Task("prepare-categories", "prepare", "Which conditions occur together at least 10 times?",
         _spec("frequentPattern", minSup=10), _prepared(_truth.frequent(TABLE_ROWS, 10), 2),
         {"database.csv": _missingTable(TABLE)}),

    Task("memory-repeat", "memory", "Which products are bought together in at least 12 receipts?",
         _spec("frequentPattern", minSup=12), _again(_truth.frequent(SHOP, 20),
         "Do the same as last time, but with a minimum support of 20.",
         {"previous": True, "parameters": {"minSup": 20}}), {"database": _shop}),
    Task("memory-delete", "memory", "Which products are bought together in at least 12 receipts?",
         _spec("frequentPattern", minSup=12), _forgets, {"database": _shop}),
]
