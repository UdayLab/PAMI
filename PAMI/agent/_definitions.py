"""Independent definitions of the patterns of every family, against which PAMI.agent validates a result.

Each definition states, in as few lines as possible, the measures of a pattern and the conditions that it must
satisfy, as written in the documentation of the family. It uses no code of the mining algorithms, and it favours
simplicity over speed: a measure is computed from the transactions that contain the pattern, and the complete set of
patterns of a small database is found by depth-first enumeration.

:func:`model` binds the definition of a registry entry to a database and its parameters. A :class:`Model` offers

- ``evaluate(pattern)``: the measures of one pattern and whether it satisfies the conditions, on a database of any size;
- ``enumerate(limit, deadline)``: the complete set of patterns, for a small database;
- ``related(pattern)``: patterns that differ from a pattern by one item, whose presence in a result can be checked.

A condition whose measure equals its threshold up to rounding errors marks the pattern as a *border* pattern, whose
presence in the result is not judged, since an algorithm that sums the same numbers in another order may decide it
differently. :class:`Unsupported` is raised for parameters that a definition does not cover.
"""

import itertools
import math
import time
from fractions import Fraction

from PAMI import constraints
from PAMI._thresholds import commonUnit, proportion
from PAMI.agent._execute import canonicalParameters, separatorOf

EPSILON = 1e-9
WHOLE = 2 ** 53                                    # sums of whole numbers below it are exact in floating point
WINDOW = "window "                                 # the last element of a pattern of a data stream names its window


class Unsupported(ValueError):
    """The definition does not cover the parameters or the format of the database; the message says why."""


class TooLarge(RuntimeError):
    """The enumeration exceeds its limit of patterns or time."""


class Verdict:
    """The measures of a pattern, whether it satisfies the conditions (``ok``), whether a larger pattern may satisfy
    them (``grow``), and whether that it satisfies them depends on rounding errors or on a tie (``border``). A pattern
    that clearly violates one condition is not a border case, whatever the other conditions say.

    ``follow`` is the weaker form of ``grow`` for conditions that are only *conditionally* anti-monotone: whether a
    pattern may satisfy them that is larger by items which follow in the order of :func:`PAMI.agent._certify.ordered`.
    """

    __slots__ = ("values", "ok", "grow", "follow", "_border")

    def __init__(self):
        self.values, self.ok, self.grow, self.follow, self._border = [], True, True, True, False

    @property
    def border(self):
        return self._border and self.ok

    @border.setter
    def border(self, border):
        self._border = border

    def atLeast(self, value, bound, prune=True, tie=False, ordered=False):
        """Require ``value >= bound``; with ``prune``, no larger pattern can satisfy it if this one does not. A
        ``tie`` (the last value of a top-k result) makes equality a border case. With ``ordered``, the condition is
        conditionally anti-monotone: no pattern larger by items that follow in the order of the family satisfies it."""
        ratio = isinstance(value, Fraction)              # of two counts: exact, against the decimal number of the user
        if ratio and not isinstance(bound, Fraction) and float(value) == bound:
            bound = value                                # a threshold computed as 2 / 3 stands for this ratio
        if ratio and not isinstance(bound, Fraction):
            bound = Fraction(repr(float(bound))) if math.isfinite(bound) else math.copysign(10 ** 9, bound)
        margin = value - bound
        if ratio or isinstance(value, int) and float(bound).is_integer():                 # exact
            self._border = self._border or tie and not margin
            if margin < 0:
                self.reject(prune, ordered)
        elif abs(margin) <= EPSILON * (abs(bound) or 1e-3):                     # a leverage of 0 is computed as -1e-17
            self._border = True
        elif margin < 0:
            self.reject(prune, ordered)

    def atMost(self, value, bound, prune=True, tie=False):
        """Require ``value <= bound``; see :meth:`atLeast`."""
        self.atLeast(-value, -bound, prune, tie)

    def reject(self, prune=True, ordered=False):
        self.ok = False
        self.grow = self.grow and not prune
        self.follow = self.follow and not (prune or ordered)


# ---- reading a database

def readRecords(path, kind):
    """``(header, records)``: the transactions of a file as lines, or as blocks of lines for graphs. A blank line is no
    record; the header is the first line of a binary matrix or a table of strings."""
    with open(path, encoding="utf-8-sig", errors="replace") as file:
        lines = [line.rstrip("\n") for line in file]            # splitlines() would also split at U+0085 or U+2028
    header = []
    lines = [line for line in lines if line.strip()]
    if kind in ("binary", "strings"):
        header, lines = lines[:1], lines[1:]
    if kind == "graph":
        blocks = []
        for line in lines:
            if line.startswith("t"):
                blocks.append([line])
            elif line.strip() and blocks:
                blocks[-1].append(line)
        return header, ["\n".join(block) for block in blocks]
    return header, lines


def writeRecords(path, header, records):
    with open(path, "w", encoding="utf-8") as file:
        file.writelines(record + "\n" for record in [*header, *records])


def _split(text, sep):
    return [token.strip() for token in text.split(sep) if token.strip()]


def _once(items):
    if len(set(items)) < len(items):
        raise Unsupported("an item occurs twice in a transaction")
    return items


def _crisp(line, sep):
    return dict.fromkeys(_once(_split(line, sep)), 1)


def _valued(line, sep):
    """``items:values``, ``items:total:values`` (utilities, with an optional section of bounds) or ``item(value)``."""
    parts = line.split(":")
    if len(parts) == 1:
        pairs = [token.rstrip(")").rsplit("(", 1) for token in _split(line, sep)]
        _once([item for item, *_ in pairs])
        return {item: float(value) for item, value in pairs}
    items, numbers = _split(parts[0], sep), _split(parts[2 if len(parts) > 2 else 1], sep)
    _once(items)
    if len(items) != len(numbers):
        raise Unsupported("a line has not one value per item")
    return {item: float(value) for item, value in zip(items, numbers)}


def _timed(line, sep):
    """``times:items:values``; the item of a time section is ``(time,item)``. A single time holds for the whole line."""
    times, items, numbers = (_split(part, sep) for part in line.split(":")[:3])
    if len(times) == 1:
        times = times * len(items)
    if not len(times) == len(items) == len(numbers):
        raise Unsupported("a line has not one time and one value per item")
    events = _once([f"({t},{item})" for t, item in zip(times, items)])
    return {event: float(value) for event, value in zip(events, numbers)}


def _pairsOfFile(path, sep):
    """{item: number} of a file of weights or minimum item supports; a number without a decimal point is an int."""
    pairs = {}
    with open(path, encoding="utf-8-sig", errors="replace") as file:
        for line in file:
            tokens = _split(line, sep)
            if len(tokens) >= 2:
                pairs[tokens[0]] = float(tokens[1]) if "." in tokens[1] else int(tokens[1])
    return pairs


def _neighboursOfFile(path, sep):
    neighbours = {}
    with open(path, encoding="utf-8-sig", errors="replace") as file:
        for line in file:
            tokens = _split(line, sep)
            if tokens:
                if tokens[0] in neighbours:
                    raise Unsupported(f"the neighbourhood file has two lines for {tokens[0]!r}, and the algorithms "
                                      "differ in how they read such a file")
                neighbours[tokens[0]] = set(tokens[1:])
    mutual = {item: {other for other in others if item in neighbours.get(other, ())}
              for item, others in neighbours.items()}
    return mutual, mutual == neighbours


def base(label):
    """The item of a fuzzy item ``item.region``."""
    return label.rsplit(".", 1)[0] if "." in label else label


# ---- measures of the timestamps of a pattern

def gaps(stamps):
    return [b - a for a, b in zip(stamps, stamps[1:])]


def periods(stamps, last):
    """The periods of a pattern, from the start (0) to the end (the largest timestamp) of the database."""
    return gaps([0, *stamps, last])


def periodicSupport(stamps, maxPer):
    return sum(gap <= maxPer for gap in gaps(stamps))


def largestLability(stamps, last, maxPer):
    largest = lability = 0
    unit, limit = commonUnit(maxPer)                            # in ints, so that no rounding error adds up
    for period in periods(stamps, last):
        lability = max(0, lability + period * unit - limit)
        largest = max(largest, lability)
    return largest if unit == 1 else largest / unit


def periodicIntervals(stamps, maxPer):
    """[(start, end, number of occurrences)] of the maximal runs whose gaps are at most ``maxPer``."""
    runs = [[stamps[0]]]
    for before, after in zip(stamps, stamps[1:]):
        if after - before <= maxPer:
            runs[-1].append(after)
        else:
            runs.append([after])
    return [(run[0], run[-1], len(run)) for run in runs]


def localIntervals(stamps, last, maxPer, maxSoPer, minDur):
    """[(start, end)] of the periodic time-intervals of a local periodic pattern."""
    unit, perLimit, spillLimit = commonUnit(maxPer, maxSoPer)            # in ints, so that no rounding error adds up
    found, start, spill = [], None, spillLimit
    for index, after in enumerate([*stamps[1:], last]):
        before = stamps[index]
        if start is None:
            # the last occurrence cannot open an interval, since no further one follows it
            if after - before <= maxPer and index < len(stamps) - 1:
                start, spill = before, spillLimit
            else:
                continue
        spill = max(0, spill + (after - before) * unit - perLimit)
        if spill > spillLimit:
            if before - start >= minDur:
                found.append((start, before))
            start = None
    if start is not None and last - start >= minDur:
        found.append((start, last))
    return found


def total(values):
    """The sum of values; an int, and then exact, if all of them are whole numbers."""
    values = list(values)
    found = math.fsum(values)
    return int(found) if abs(found) < WHOLE and all(float(value).is_integer() for value in values) else found


# ---- the conditions of the families of itemsets: function(model, items, rows, verdict)

def _frequent(m, items, rows, v):
    v.values.append(len(rows))
    v.atLeast(len(rows), m.t["minSup"], tie=m.top)


def _correlated(m, items, rows, v):
    _frequent(m, items, rows, v)
    ratio = Fraction(len(rows), max(m.support(item) for item in items))
    v.values.append(float(ratio))
    v.atLeast(ratio, m.t["minAllConf"])


def _relative(m, items, rows, v):
    _frequent(m, items, rows, v)
    ratio = Fraction(len(rows), min(m.support(item) for item in items))
    v.values.append(float(ratio))
    v.atLeast(ratio, m.t["minRS"], prune=False, ordered=True)


def _multipleSupports(m, items, rows, v):
    v.values.append(len(rows))
    v.atLeast(len(rows), min(m.MIS.values()))
    v.atLeast(len(rows), min(m.MIS[item] for item in items), prune=False, ordered=True)


def _tolerant(m, items, rows, v):
    tolerance, size = m.t["faultTolerance"], len(items)
    covering = [row for row in range(m.size)
                if sum(row in m.columns[item] for item in items) >= size - tolerance]
    v.values.append(len(covering))
    v.atLeast(len(covering), m.t["minSup"])
    for item in items:
        v.atLeast(sum(row in m.columns[item] for row in covering), m.t["itemSup"])
    v.atLeast(size, m.t["minLength"], prune=False)


def _coverage(m, items, rows, v):
    """Every prefix of the pattern, its items sorted by descending frequency, must keep the overlap ratio."""
    fuzzy = m.t["fuzzy"]
    items = sorted(items, key=m.rank.__getitem__)
    covered = {}
    for position, item in enumerate(items):
        column = m.columns[item]
        total = sum(column.values())
        v.atLeast(total, m.t["minRF"])
        if position:
            overlap = sum(min(covered.get(row, 0), value) for row, value in column.items())
            if fuzzy:
                v.atMost(overlap, m.t["maxOR"] * total)
            else:
                v.atMost(Fraction(int(overlap), int(total)), m.t["maxOR"])
        for row, value in column.items():
            covered[row] = max(covered.get(row, 0), value)
    coverage = sum(covered.values())
    v.values.append(coverage if fuzzy else len(covered))
    v.atLeast(coverage, m.t["minCS"], prune=False)


def _weighted(m, items, rows, v):
    weight = sum(m.weights.get(item, 0) for item in items) / len(items)
    v.values.append(len(rows))
    v.atLeast(len(rows) * max(m.weights.get(item, 0) for item in m.items), m.t["minSup"])
    v.atLeast(len(rows) * weight, m.t["minSup"], prune=False)
    if len(rows) < m.t["minSup"] and weight < m.t["minWeight"]:
        v.reject(prune=False)


def _periodicity(m, rows, v, tie=False):
    per = max(periods(m.stampsOf(rows), m.last))
    v.values.append(per)
    v.atMost(per, m.t["maxPer"], tie=tie)
    return per


def _periodicFrequent(m, items, rows, v):
    _frequent(m, items, rows, v)
    _periodicity(m, rows, v)


def _mostPeriodic(m, items, rows, v):
    _periodicity(m, rows, v, tie=m.top)


def _partialPeriodic(m, items, rows, v):
    support = periodicSupport(m.stampsOf(rows), m.t["maxPer"])
    v.values.append(support)
    v.atLeast(support, m.t["minPS"], tie=m.top)


def _relativePeriodic(m, items, rows, v):
    _partialPeriodic(m, items, rows, v)
    least = min(m.support(item) for item in items) - 1
    ratio = Fraction(1) if len(items) == 1 else Fraction(v.values[0], least) if least else Fraction(0)
    v.values += [1, len(rows)] if len(items) == 1 else [float(ratio)]
    v.atLeast(ratio, m.t["relativePS"], prune=False, ordered=True)


def _partialPeriodicFrequent(m, items, rows, v):
    _frequent(m, items, rows, v)
    found = periods(m.stampsOf(rows), m.last)
    ratio = Fraction(sum(period <= m.t["maxPer"] for period in found), len(found))
    v.values.append(float(ratio))
    v.atLeast(ratio, m.t["minPR"], prune=False)


def _local(m, items, rows, v):
    found = localIntervals(m.stampsOf(rows), m.last, m.t["maxPer"], m.t["maxSoPer"], m.t["minDur"])
    v.values += [bound for interval in found for bound in interval]
    if not found:
        v.reject()


def _recurring(m, items, rows, v):
    found = periodicIntervals(m.stampsOf(rows), m.t["maxPer"])
    interesting = [run for run in found if run[2] >= m.t["minPS"]]
    v.values += [number for run in interesting for number in run] + [len(rows)]
    v.atLeast(len(rows), m.t["minPS"] * m.t["minRec"])
    v.atLeast(len(interesting), m.t["minRec"], prune=False)


def _stable(m, items, rows, v):
    _frequent(m, items, rows, v)
    lability = largestLability(m.stampsOf(rows), m.last, m.t["maxPer"])
    v.values.append(lability)
    v.atMost(lability, m.t["maxLa"])


def _periodicCorrelated(m, items, rows, v):
    _frequent(m, items, rows, v)
    per = _periodicity(m, rows, v)
    least = min(max(periods(m.stampsOf(m.columns[item]), m.last)) for item in items)
    confidence = Fraction(len(rows), max(m.support(item) for item in items))
    ratio = Fraction(per, least) if least else Fraction(1)
    v.values += [float(confidence), float(ratio)]
    v.atLeast(confidence, m.t["minAllConf"])
    v.atMost(ratio, m.t["maxPerAllConf"])


def _weightedRegular(m, items, rows, v):
    v.values.append(len(rows))
    _periodicity(m, rows, v)
    weight = sum(m.weights.get(item, 0) for item in items) / len(items) * len(rows)
    v.values.append(weight)
    v.atLeast(len(rows) * max(m.weights.get(item, 0) for item in m.items), m.t["minWS"])
    v.atLeast(weight, m.t["minWS"], prune=False)


def _sum(m, items, rows):
    """The values (utilities or weights) of the items, summed over the transactions that contain all of them."""
    if getattr(rows, "aggregate", None) is not None:                 # computed by the scan of PAMI.agent._certify
        return rows.aggregate
    return total(m.columns[item][row] for item in items for row in rows)


def _weightOf(m, rows):
    """The sum of the totals of the transactions, which no pattern in all of them can exceed."""
    weight = getattr(rows, "weight", None)
    return total(m.totals[row] for row in rows) if weight is None else weight


def _weightedSum(m, items, rows, v):
    v.values.append(_sum(m, items, rows))
    v.atLeast(_weightOf(m, rows), m.t["minWS"])
    v.atLeast(v.values[0], m.t["minWS"], prune=False)


def _utility(m, items, rows, v):
    v.values.append(_sum(m, items, rows))
    v.atLeast(_weightOf(m, rows), m.t["minUtil"])                            # the transaction-weighted utility
    v.atLeast(v.values[0], m.t["minUtil"], prune=False, tie=m.top)


def _utilityFrequent(m, items, rows, v):
    _utility(m, items, rows, v)
    _frequent(m, items, rows, v)


def _relativeUtility(m, items, rows, v):
    _utility(m, items, rows, v)
    alone = math.fsum(sum(m.columns[item].values()) for item in items)
    if len(items) < 2 or not alone:
        ratio = Fraction(1)
    elif isinstance(v.values[0], int) and alone.is_integer():
        ratio = Fraction(v.values[0], int(alone))
    else:
        ratio = v.values[0] / alone
    v.values.append(float(ratio))
    v.atLeast(ratio, m.t["ratio"] if "ratio" in m.t else Fraction(repr(float(m.t["minUR"]))) / 100, prune=False)


def _fuzzy(m, items, rows, v):
    aggregate = getattr(rows, "aggregate", None)
    v.values.append(total(min(m.columns[item][row] for item in items) for row in rows) if aggregate is None
                    else aggregate)
    v.atLeast(v.values[0], m.t["minSup"])
    if len({base(item) for item in items}) < len(items):
        v.reject()


def _fuzzyCorrelated(m, items, rows, v):
    _fuzzy(m, items, rows, v)
    ratio = v.values[0] / max(1, max(m.support(item) for item in items))
    v.values.append(ratio)
    v.atLeast(ratio, m.t["minAllConf"], prune=False)


def _fuzzyPeriodic(m, items, rows, v):
    _fuzzy(m, items, rows, v)
    _periodicity(m, rows, v)


def _fuzzyPartial(m, items, rows, v):
    _fuzzy(m, items, rows, v)
    support = periodicSupport(m.stampsOf(rows), m.t["maxPer"])
    v.values.append(support)
    v.atLeast(support, m.t["minPS"])


def _expected(m, items, rows):
    if getattr(rows, "aggregate", None) is not None:
        return rows.aggregate
    return total(math.prod(m.columns[item][row] for item in items) for row in rows)


def _uncertain(m, items, rows, v):
    v.values.append(_expected(m, items, rows))
    v.atLeast(v.values[0], m.t["minSup"], tie=m.top)


def _uncertainPeriodic(m, items, rows, v):
    _uncertain(m, items, rows, v)
    _periodicity(m, rows, v)


def _weightedUncertain(m, items, rows, v):
    expected = _expected(m, items, rows)
    v.values.append(expected)
    v.atLeast(expected, m.t["expSup"])
    weight = sum(m.weights.get(item, 0) for item in items) / len(items)
    v.atLeast(expected * weight, m.t["expWSup"], prune=False)


# ---- models

class Model:
    """A definition bound to the records of a database and to parameters.

    Parameters
    ----------
    entry : dict
        The registry entry of the algorithm.
    header, records : list of str
        The database, as :func:`readRecords` returns it.
    parameters : dict
        The parameters of the run.
    sep : str
        The separator of the database.
    reported : dict or None
        The patterns of a top-k run; the k-th value takes the place of the threshold.
    """

    kind = "crisp"
    whole = False                    # True: a part of the database would have another meaning, so it is never sampled
    tolerance = 1e-6                 # relative difference of a measure that is accepted

    def __init__(self, entry, header, records, parameters, sep="\t", reported=None):
        self.entry, self.header, self.records, self.sep = entry, header, records, sep
        self.parameters, self.size = canonicalParameters(entry, parameters), len(records)
        self.top = entry["output"] == "topk"
        self.reported = reported
        self.k = self.parameters.pop("k", None)
        if self.top and self.k is None:
            self.k = self.parameters.pop("minSup")                                   # TUFP names k minSup
        for name in ("maxLength", "maxGap", "maxNumberOfEdges", "termOrder"):
            if self.parameters.get(name) not in (None, math.inf) and not self.accepts(name):
                raise Unsupported(f"the definition does not cover {name}")
        self.t = {}
        self.read()
        for name, value in self.parameters.items():
            self.t[name] = self.absolute(name, value)

    def accepts(self, name):
        return False

    def read(self):
        raise NotImplementedError

    def absolute(self, name, value):
        """A threshold as the algorithm uses it: a float is a proportion where the rule of the parameter says so."""
        if name in ("nFile", "wFile", "MIS", "outFile", "dbFile"):
            return value
        if isinstance(value, str):
            try:
                value = float(value) if "." in value else int(value)
            except ValueError:
                return value
        if isinstance(value, float) and name != "relativePS":
            kind = constraints.rule(self.entry["id"], name).kind
            if kind == "countOrFraction":
                return proportion(value, self.size)
            if kind == "duration":
                return proportion(value, self.last)
        return value

    def canonical(self, pattern):
        """The form in which two results are compared."""
        return pattern

    def evaluate(self, pattern):
        """The :class:`Verdict` of a pattern, or None if it does not occur."""
        raise NotImplementedError

    def enumerate(self, limit, deadline):
        """``({pattern: values}, border patterns)`` of the complete set."""
        raise NotImplementedError

    def related(self, pattern):
        """Patterns with one item fewer or more."""
        return ()

    def scaled(self, size, folder):
        """The parameters for a sub-database of ``size`` records, with the same meaning as on the database: counts
        and sums shrink in proportion, whereas ratios and durations stay."""
        share, scaled = size / max(1, self.size), dict(self.parameters)
        for name, value in self.parameters.items():
            if name == "MIS":
                scaled[name] = str(folder / f"validation-MIS-{size}.txt")
                with open(scaled[name], "w", encoding='utf-8') as file:
                    file.writelines(f"{item}{self.sep}{max(1, math.ceil(least * share))}\n"
                                    for item, least in self.MIS.items())
                continue
            if isinstance(value, (bool, str)) and name not in self.t:
                continue
            kind = constraints.rule(self.entry["id"], name).kind
            absolute = self.t.get(name)
            if kind == "countOrFraction":
                scaled[name] = size + 1 if absolute > self.size else max(1, math.ceil(absolute * share - EPSILON))
            elif name in ("minUtil", "minWS") or kind == "positiveInt" and name == "minSup":
                scaled[name] = max(1, math.ceil(absolute * share))
        if self.k is not None:
            scaled["k" if "k" in {p["name"] for p in self.entry["parameters"]} else "minSup"] = self.k
        return scaled


class ItemModel(Model):
    """Patterns that are sets of items: measures of the transactions that contain them."""

    def __init__(self, entry, *arguments, **keywords):
        self.kind, self.condition, options = ITEMSETS[_key(entry)]
        self.options = set(options)
        if entry["output"] == "binary":                          # a 0/1 matrix whose first line names the items
            self.kind = "binary"
        super().__init__(entry, *arguments, **keywords)
        if self.top:
            self._topThreshold()

    def _topThreshold(self):
        """The k-th value of the reported patterns, as the threshold that the top-k algorithm has found. The values
        are computed again, since the algorithm may have rounded them; a wrong value is found by the comparison."""
        largest = self.condition is _mostPeriodic                                       # small periodicities are best
        name = "maxPer" if largest else {_partialPeriodic: "minPS", _utility: "minUtil"}.get(self.condition, "minSup")
        self.t[name], values = self.last if largest else 0, []
        for pattern, found in (self.reported or {}).items():
            verdict = self.evaluate(pattern) if len(set(pattern)) == len(pattern) else None
            values.append(verdict.values[0] if verdict else found[0])
        values.sort(reverse=not largest)
        complete = len(values) >= int(self.k)
        if complete:
            self.t[name] = values[int(self.k) - 1]
        elif not largest:
            self.t[name] = EPSILON if self.condition in (_utility, _uncertain) else 1
        self.top = complete

    def read(self):
        temporal = "temporal" in self.options
        parse = {"crisp": _crisp, "valued": _valued, "timed": _timed}.get(self.kind)
        names = _split(self.header[0], self.sep) if self.kind == "binary" else None
        self.columns, self.stamps = {}, []
        for row, line in enumerate(self.records):
            if temporal:
                stamp, _, line = line.strip().partition(self.sep)
                self.stamps.append(int(stamp))
            if names:
                values = {name: 1 for name, token in zip(names, _split(line, self.sep)) if float(token)}
            else:
                values = parse(line, self.sep) if line.strip() else {}
            for item, value in values.items():
                if value > 0 or "totals" in self.options:                  # an item of utility 0 still occurs
                    self.columns.setdefault(item, {})[row] = value
        self.last = max(self.stamps, default=0)
        files = self.parameters
        self.weights = _pairsOfFile(files["wFile"], self.sep) if "wFile" in files else {}
        if "MIS" in files:
            self.MIS = {item: proportion(value, self.size) if isinstance(value, float) else value
                        for item, value in _pairsOfFile(files["MIS"], self.sep).items()}
            self.columns = {item: column for item, column in self.columns.items() if item in self.MIS}
        self.neighbours = None
        if "nFile" in files:
            self.neighbours, symmetric = _neighboursOfFile(files["nFile"], self.sep)
            if not symmetric and "mutual" not in self.options:
                raise Unsupported("the neighbourhood file is not symmetric, and the algorithms of this family differ "
                                  "in how they read such a file")
        if "quantities" in self.options:
            self._fuzzify()
        if "region" in self.options:
            self._strongestRegions()
        self.items = sorted(self.columns)
        if "totals" in self.options:
            self.totals = [0.0] * self.size
            for column in self.columns.values():
                for row, value in column.items():
                    self.totals[row] += value

    def _fuzzify(self):
        """The degrees low, middle and high of a quantity, by the membership functions of FCPGrowth."""
        fuzzy = {}
        for item, column in self.columns.items():
            for row, q in column.items():
                degrees = {"L": 1 if q <= 1 else (6 - q) / 5 if q < 6 else 0,
                           "M": (q - 1) / 5 if 1 < q < 6 else (11 - q) / 5 if 6 <= q <= 11 else 0,
                           "H": 0 if q < 6 else (q - 6) / 5 if q <= 11 else 1}
                for region, degree in degrees.items():
                    if degree > 0:
                        fuzzy.setdefault(f"{item}.{region}", {})[row] = degree
        self.columns = fuzzy

    def _strongestRegions(self):
        """Keep, for every item, the region with the largest total membership."""
        if int(self.parameters.get("numRegions") or 1) != 1 or self.entry["backend"] == "cuda" and \
                "numRegions" not in self.parameters:
            raise Unsupported("the definition covers numRegions=1 only")
        best = {}
        for label, column in self.columns.items():
            total = math.fsum(column.values())
            periodic = periodicSupport(self.stampsOf(column), self.absolute("maxPer", self.parameters["maxPer"])) \
                if self.condition is _fuzzyPartial else 0
            best.setdefault(base(label), []).append((total, periodic, label))
        kept = set()
        for regions in best.values():
            # equal totals keep the order of their first occurrence, as documented, or the order low, middle, high if
            # the miner computes the regions itself; FPPFPMiner then compares the names
            ranked = "LMH" if "quantities" in self.options else ""
            regions.sort(key=lambda region: (-round(region[0], 9), -region[1], ranked.find(region[2][-1])))
            if self.condition is _fuzzyPartial and len(regions) > 1 and \
                    round(regions[0][0] - regions[1][0], 9) == 0 and regions[0][1] == regions[1][1]:
                raise Unsupported("two regions of an item have the same total membership")
            kept.add(regions[0][2])
        self.columns = {label: column for label, column in self.columns.items() if label in kept}

    def absolute(self, name, value):
        if self.condition is _coverage and self.entry["name"] == "FuzzyCMine" and name in ("minRF", "minCS"):
            return float(value) * self.size
        if self.condition is _fuzzyPartial and name == "minPS" and \
                (isinstance(value, float) or isinstance(value, str) and "." in value):
            return float(value) * (self.size - 1)                          # a proportion of the number of periods
        if self.entry["family"] == "weightedFrequentNeighbourhoodPattern" and name == "minWS" and \
                (isinstance(value, float) or isinstance(value, str) and "." in value):
            return proportion(float(value), self.size)                     # documented: times the number of transactions
        return super().absolute(name, value)

    def support(self, item):
        return len(self.columns[item])

    def stampsOf(self, rows):
        return sorted(self.stamps[row] for row in rows)

    def cover(self, items):
        columns = sorted((self.columns[item] for item in items), key=len)
        return [row for row in columns[0] if all(row in column for column in columns[1:])]

    def _near(self, item, others):
        # only a fuzzy item has a region; another item, such as Point(139.7 35.6), may hold a full stop
        named = base if "region" in self.options else str
        return self.neighbours is None or all(named(other) in self.neighbours.get(named(item), ()) for other in others)

    def _verdict(self, items, rows):
        verdict = Verdict()
        self.condition(self, items, rows, verdict)
        return verdict

    def _prepare(self):
        """Constants of a condition that need the thresholds."""
        if self.condition is _coverage:
            self.t.setdefault("fuzzy", self.entry["name"] == "FuzzyCMine")
            if not hasattr(self, "rank"):
                # stable: ties, up to rounding errors, by their first transaction
                order = sorted(self.columns, key=lambda item: -round(math.fsum(self.columns[item].values()), 9))
                self.rank = {item: position for position, item in enumerate(order)}

    def evaluate(self, pattern):
        self._prepare()
        if not pattern or any(item not in self.columns for item in pattern) or len(set(pattern)) < len(pattern):
            return None
        rows = self.cover(pattern)
        if not rows and "union" not in self.options:
            return None
        verdict = self._verdict(pattern, rows)
        if not all(self._near(item, pattern[:index]) for index, item in enumerate(pattern)):
            verdict.reject()
        if verdict.ok and self.entry["output"] in ("closed", "maximal"):
            verdict.ok = not self._absorbed(pattern, rows, verdict.values[0])
        return verdict

    def _absorbed(self, pattern, rows, first):
        """Whether a pattern with one more item satisfies the conditions and, for closed patterns, has the same first
        measure. One more item suffices, since the conditions of these families are anti-monotone."""
        for item in self.items:
            if item not in pattern:
                column = self.columns[item]
                larger = [row for row in rows if row in column]
                if larger:
                    verdict = self._verdict((*pattern, item), larger)
                    if verdict.ok and (self.entry["output"] == "maximal" or verdict.values[0] == first):
                        return True
        return False

    def enumerate(self, limit, deadline):
        self._prepare()
        union, output = "union" in self.options, self.entry["output"]
        order = sorted(self.items, key=self.rank.__getitem__) if self.condition is _coverage else self.items
        found, border, tested = {}, set(), 0
        stack = [((), None, order)]
        while stack:
            prefix, rows, candidates = stack.pop()
            grown = []
            for index, item in enumerate(candidates):
                if not self._near(item, prefix):
                    continue
                column = self.columns[item]
                larger = [row for row in (column if rows is None else rows) if row in column]
                if not larger and not union:
                    continue
                tested += 1
                if tested > limit or tested % 64 == 0 and time.monotonic() > deadline:
                    raise TooLarge
                pattern = (*prefix, item)
                verdict = self._verdict(pattern, larger)
                if verdict.ok:
                    found[tuple(sorted(pattern))] = verdict.values
                    if verdict.border:
                        border.add(tuple(sorted(pattern)))
                if verdict.grow:
                    grown.append((pattern, larger, index + 1))
            stack += [(pattern, larger, candidates[start:]) for pattern, larger, start in grown]
        if output in ("closed", "maximal"):
            absorbed = set()
            for pattern, values in found.items():
                for index in range(len(pattern)):
                    smaller = pattern[:index] + pattern[index + 1:]
                    if smaller in found and (output == "maximal" or found[smaller][0] == values[0]):
                        absorbed.add(smaller)
            found = {pattern: values for pattern, values in found.items() if pattern not in absorbed}
        return found, border

    def related(self, pattern):
        if self.entry["output"] in ("closed", "maximal"):
            return
        for index in range(len(pattern)):
            if len(pattern) > 1:
                yield pattern[:index] + pattern[index + 1:]
        for item in self.items:
            if item not in pattern and self._near(item, pattern):
                yield tuple(sorted((*pattern, item)))


class StreamModel(ItemModel):
    """High-utility patterns of every sliding window; the last element of a pattern is ``window start-end``."""

    whole = True

    def _windows(self):
        width, pane = self.t["windowSize"] * self.t["paneSize"], self.t["paneSize"]
        return [(start, start + width) for start in range(0, self.size - width + 1, pane)]

    def evaluate(self, pattern):
        window = next((item for item in pattern if item.startswith(WINDOW)), "")
        start, _, end = window[len(WINDOW):].partition("-")
        items = tuple(item for item in pattern if item != window)
        if not end or (int(start), int(end)) not in self._windows() or not items \
                or any(item not in self.columns for item in items):
            return None
        rows = [row for row in self.cover(items) if int(start) <= row < int(end)]
        return self._verdict(items, rows) if rows else None

    def enumerate(self, limit, deadline):
        found, border = {}, set()
        for start, end in self._windows():
            part = ItemModel(dict(self.entry, family="highUtilityPattern"), [], self.records[start:end],
                             {"minUtil": self.t["minUtil"]}, self.sep)
            patterns, close = part.enumerate(limit, deadline)
            name = f"{WINDOW}{start}-{end}"
            found.update({tuple(sorted((*pattern, name))): values for pattern, values in patterns.items()})
            border |= {tuple(sorted((*pattern, name))) for pattern in close}
        return found, border

    def related(self, pattern):
        return ()


class SequenceModel(Model):
    """Sequential patterns: ordered lists of itemsets, each written as its sorted items joined by a space."""

    def read(self):
        self.rows, self.last = [], 0
        for line in self.records:
            if ":" in line:
                itemsets = [part.replace(self.sep, " ").split() for part in line.split(":")]
            else:
                itemsets = [[]]
                for token in line.replace(self.sep, " ").split():
                    if token in ("-1", "-2"):
                        itemsets.append([])
                    else:
                        itemsets[-1].append(token)
            self.rows.append([frozenset(itemset) for itemset in itemsets if itemset])
        self.counts = {}
        for row in self.rows:
            for item in frozenset().union(*row):
                self.counts[item] = self.counts.get(item, 0) + 1
        self.items = sorted(self.counts)
        self.neighbours = None
        if "nFile" in self.parameters:
            self.neighbours, _ = _neighboursOfFile(self.parameters["nFile"],
                                                   separatorOf(self.entry, self.parameters, self.sep))

    @staticmethod
    def _contains(row, pattern):
        position = 0
        for itemset in row:
            if position < len(pattern) and pattern[position] <= itemset:
                position += 1
        return position == len(pattern)

    def _least(self, items):
        """The minimum support of a pattern; with X, the smallest minimum item support of its items."""
        least = self.t["minSup"]
        if "X" not in self.t:
            return least
        X = self.t["X"]
        return min(max(least, self.counts[item] * X if isinstance(X, float) else self.counts[item] - X)
                   for item in items)

    def _near(self, items):
        return self.neighbours is None or all(b in self.neighbours.get(a, ())
                                              for a, b in itertools.combinations(sorted(items), 2))

    def _verdict(self, pattern, rows):
        verdict, items = Verdict(), frozenset().union(*pattern)
        verdict.values.append(len(rows))
        verdict.atLeast(len(rows), self.t["minSup"])
        verdict.atLeast(len(rows), self._least(items), prune=False)
        if not self._near(items):
            verdict.reject()
        return verdict

    @staticmethod
    def _text(pattern):
        return tuple(" ".join(sorted(itemset)) for itemset in pattern)

    def evaluate(self, pattern):
        sets = [frozenset(itemset.split()) for itemset in pattern]
        if not sets or any(item not in self.counts for itemset in sets for item in itemset):
            return None
        rows = [row for row in self.rows if self._contains(row, sets)]
        return self._verdict(sets, rows) if rows else None

    def enumerate(self, limit, deadline):
        found, border, tested, stack = {}, set(), 0, [((), self.rows)]
        while stack:
            prefix, rows = stack.pop()
            larger = [(*prefix, frozenset([item])) for item in self.items]
            if prefix:
                larger += [(*prefix[:-1], prefix[-1] | {item}) for item in self.items if item > max(prefix[-1])]
            for pattern in larger:
                tested += 1
                if tested > limit or tested % 16 == 0 and time.monotonic() > deadline:
                    raise TooLarge
                covering = [row for row in rows if self._contains(row, pattern)]
                if not covering:
                    continue
                verdict = self._verdict(pattern, covering)
                if verdict.ok:
                    found[self._text(pattern)] = verdict.values
                    if verdict.border:
                        border.add(self._text(pattern))
                if verdict.grow:
                    stack.append((pattern, covering))
        return found, border

    def related(self, pattern):
        sets = [itemset.split() for itemset in pattern]
        for position, itemset in enumerate(sets):
            for item in itemset:
                rest = [other for other in itemset if other != item]
                smaller = sets[:position] + ([rest] if rest else []) + sets[position + 1:]
                if smaller:
                    yield self._text(smaller)
        for item in self.items:
            yield (*pattern, item)


class StringModel(Model):
    """Contiguous patterns: the substrings of the strings of a table, counted at every start position."""

    kind = "strings"

    def accepts(self, name):
        return name == "maxLength"

    def read(self):
        names = [name.strip() for name in self.header[0].split(",")] if self.header else []
        if "Sequence" not in names:
            raise Unsupported("the table has no column Sequence")
        self.strings = [line.split(",")[names.index("Sequence")].strip() for line in self.records]
        self.last = 0

    def evaluate(self, pattern):
        text = pattern[0]
        verdict = Verdict()
        verdict.values.append(sum(string.startswith(text, start) for string in self.strings
                                  for start in range(len(string))))
        verdict.atLeast(verdict.values[0], self.t["minSup"])
        verdict.atMost(len(text), self.t.get("maxLength", 20))
        return verdict if verdict.values[0] else None

    def enumerate(self, limit, deadline):
        found = {}
        for length in range(1, self.t.get("maxLength", 20) + 1):
            counts = {}
            for string in self.strings:
                for start in range(len(string) - length + 1):
                    text = string[start:start + length]
                    counts[text] = counts.get(text, 0) + 1
            if len(found) + len(counts) > limit or time.monotonic() > deadline:
                raise TooLarge
            level = {(text,): [count] for text, count in counts.items() if count >= self.t["minSup"]}
            if not level:
                break
            found.update(level)
        return found, set()

    def related(self, pattern):
        if len(pattern[0]) > 1:
            yield (pattern[0][1:],)
            yield (pattern[0][:-1],)


class RuleModel(Model):
    """Association rules of a file of frequent patterns; a rule is written (antecedent items, ``=>``, consequent)."""

    whole = True

    def read(self):
        self.last, self.supports = 0, {}
        for line in self.records:
            items, _, support = line.strip().partition(":")
            self.supports[frozenset(_split(items, self.sep))] = float(support)
        if self.entry["name"] != "confidence" and max(self.supports.values(), default=0) > 1:
            size = self.parameters.get("dbLen")
            if not size:
                raise Unsupported("the supports are counts, and dbLen is not given")
            self.supports = {items: support / size for items, support in self.supports.items()}

    def _measure(self, antecedent, consequent):
        together, first, second = (self.supports.get(items) for items in
                                   (antecedent | consequent, antecedent, consequent))
        if None in (together, first, second):
            return None
        return {"confidence": together / first, "lift": together / (first * second),
                "leverage": together - first * second}[self.entry["name"]]

    def _rule(self, antecedent, consequent):
        value = self._measure(antecedent, consequent)
        if value is None:
            return None
        verdict = Verdict()
        verdict.values += [self.supports[antecedent | consequent], value]
        verdict.atLeast(value, self.t[{"confidence": "minConf", "lift": "minLift", "leverage": "minLev"}[
            self.entry["name"]]])
        return verdict

    def evaluate(self, pattern):
        if "=>" not in pattern:
            return None
        arrow = pattern.index("=>")
        return self._rule(frozenset(pattern[:arrow]), frozenset(pattern[arrow + 1:]))

    def enumerate(self, limit, deadline):
        found, border, tested = {}, set(), 0
        for items in self.supports:
            for size in range(1, len(items)):
                for antecedent in itertools.combinations(sorted(items), size):
                    tested += 1
                    if tested > limit or time.monotonic() > deadline:
                        raise TooLarge
                    consequent = items - set(antecedent)
                    verdict = self._rule(frozenset(antecedent), consequent)
                    if verdict and verdict.ok:
                        rule = (*antecedent, "=>", *sorted(consequent))
                        found[rule] = verdict.values
                        if verdict.border:
                            border.add(rule)
        return found, border


class GraphModel(Model):
    """Frequent subgraphs: connected labelled graphs, compared up to isomorphism."""

    kind = "graph"

    def __init__(self, *arguments, **keywords):
        self.classes = {}
        super().__init__(*arguments, **keywords)
        self.single = self.parameters.get("outputSingleVertices", True)
        if self.top:
            supports = [values[0] for values in (self.reported or {}).values()]
            self.top = len(supports) >= int(self.k)
            self.t["minSup"] = min(supports) if self.top else 1

    def read(self):
        self.last = 0
        self.graphs = [self._graph(record.splitlines()) for record in self.records]

    @staticmethod
    def _graph(lines):
        """``(labels, edges)``: {vertex: label} and {(u, v): (label, probability)} with u < v."""
        labels, edges = {}, {}
        for line in lines:
            tokens = line.split()
            if tokens[0] == "v":
                labels[tokens[1]] = tokens[2]
            elif tokens[0] == "e":
                edges[tuple(sorted(tokens[1:3]))] = (tokens[3], Fraction(tokens[4]) if len(tokens) > 4 else Fraction(1))
        return labels, {edge: value for edge, value in edges.items() if value[1] > 0}

    def _pattern(self, pattern):
        labels, edges = self._graph(pattern)
        return labels, {edge: label for edge, (label, _) in edges.items()}

    @staticmethod
    def _invariant(labels, edges):
        """Equal for isomorphic graphs: the labels refined three times by those of the neighbours."""
        colours = dict(labels)
        for _ in range(3):
            around = {vertex: [] for vertex in labels}
            for (u, v), label in edges.items():
                around[u].append((label, colours[v]))
                around[v].append((label, colours[u]))
            colours = {vertex: str(hash((colours[vertex], *sorted(around[vertex])))) for vertex in labels}
        return tuple(sorted(colours.values()))

    def _classOf(self, labels, edges):
        """The number of the isomorphism class of a graph."""
        known = self.classes.setdefault((len(edges), self._invariant(labels, edges)), [])
        target = (labels, {edge: (label, 1) for edge, label in edges.items()})
        for number, other in known:
            if next(self._embeddings(other, target), None) is not None:
                return number
        number = sum(map(len, self.classes.values()))
        known.append((number, (labels, edges)))
        return number

    def canonical(self, pattern):
        try:
            return self._classOf(*self._pattern(pattern))
        except (IndexError, KeyError, ValueError):                                       # not the text of a graph
            return pattern

    @staticmethod
    def _embeddings(pattern, graph):
        """Every mapping of the vertices of ``pattern`` to those of ``graph`` that keeps the labels and the edges."""
        labels, edges = pattern
        graphLabels, graphEdges = graph
        around = {vertex: [] for vertex in labels}
        for (u, v), label in edges.items():
            around[u].append((v, label))
            around[v].append((u, label))
        order, seen = [], set()
        for start in sorted(labels):                                       # neighbours follow one another
            queue = [start]
            while queue:
                vertex = queue.pop(0)
                if vertex not in seen:
                    seen.add(vertex)
                    order.append(vertex)
                    queue += [other for other, _ in around[vertex]]

        def extend(mapping):
            if len(mapping) == len(order):
                yield dict(mapping)
                return
            vertex = order[len(mapping)]
            for target, label in graphLabels.items():
                if label == labels[vertex] and target not in mapping.values() and all(
                        graphEdges.get(tuple(sorted((target, mapping[other]))), (None,))[0] == edgeLabel
                        for other, edgeLabel in around[vertex] if other in mapping):
                    mapping[vertex] = target
                    yield from extend(mapping)
                    del mapping[vertex]

        return extend({})

    def _measure(self, pattern):
        labels, edges = pattern
        if not edges:                                  # the miners count a vertex only if it has an edge, as documented
            return sum(any(graph[0][vertex] in labels.values() for edge in graph[1] for vertex in edge)
                       for graph in self.graphs)
        return sum(next(self._embeddings(pattern, graph), None) is not None for graph in self.graphs)

    def _verdict(self, value):
        verdict = Verdict()
        verdict.values.append(value)
        verdict.atLeast(value, self.t["minSup"], tie=self.top)
        return verdict

    def evaluate(self, pattern):
        try:
            graph = self._pattern(pattern)
        except (IndexError, ValueError):                                                 # not the text of a graph
            return None
        value = self._measure(graph)
        return self._verdict(value) if value else None

    def enumerate(self, limit, deadline):
        """Grow, in every graph, the connected sets of edges by one edge; only sets of a frequent class are grown."""
        found, border, tested = {}, set(), 0

        def keep(members):
            kept = set()
            for number, (pattern, _) in members.items():
                verdict = self._verdict(self._measure(pattern))
                if verdict.ok:
                    kept.add(number)
                    found[number] = verdict.values
                    if verdict.border:
                        border.add(number)
            return kept

        if self.single:
            vertices = {}
            for labels, _ in self.graphs:
                for label in labels.values():
                    vertices.setdefault(self._classOf({"0": label}, {}), (({"0": label}, {}), None))
            keep(vertices)
        level = {(index, frozenset([edge])) for index, (_, edges) in enumerate(self.graphs) for edge in edges}
        while level:
            members, classOf = {}, {}
            for index, chosen in level:
                tested += 1
                if tested > limit or time.monotonic() > deadline:
                    raise TooLarge
                labels, edges = self.graphs[index]
                part = ({vertex: labels[vertex] for edge in chosen for vertex in edge},
                        {edge: edges[edge][0] for edge in chosen})
                classOf[index, chosen] = number = self._classOf(*part)
                members.setdefault(number, (part, None))
            kept, following = keep(members), set()
            for (index, chosen), number in classOf.items():
                if number in kept:
                    vertices = {vertex for edge in chosen for vertex in edge}
                    following |= {(index, chosen | {edge}) for edge in self.graphs[index][1]
                                  if edge not in chosen and (edge[0] in vertices or edge[1] in vertices)}
                    if len(following) > limit:
                        raise TooLarge
            level = following
        return found, border


class UncertainGraphModel(GraphModel):
    """Subgraphs of uncertain graphs: the expected support, averaged over the graphs, by possible worlds."""

    def __init__(self, entry, header, records, parameters, sep="\t", reported=None):
        defaults = {p["name"]: p["default"] for p in entry.get("mineParameters", [])}
        super().__init__(entry, header, records, parameters, sep, reported)
        self.single = False
        epsilon = 0 if parameters.get("mode") == "exact" else \
            float(parameters.get("epsilon", defaults.get("epsilon")) or 0)
        # within epsilon * minSup, the algorithm may estimate a value and decide either way
        self.slack = epsilon * float(self.t["minSup"])
        self.tolerance = max(self.tolerance, epsilon)

    def absolute(self, name, value):
        return float(value) if name == "minSup" else value               # the expected support is itself a proportion

    def scaled(self, size, folder):
        return dict(self.parameters)

    def _pattern(self, pattern):
        labels, edges = {}, {}
        for text in pattern:
            u, v, first, second, label = (token.strip(" '\"") for token in text.strip("()").split(","))
            labels[u], labels[v] = first, second
            edges[tuple(sorted((u, v)))] = label
        return labels, edges

    def _measure(self, pattern):
        total = Fraction(0)
        for graph in self.graphs:
            terms = {frozenset(tuple(sorted((mapping[u], mapping[v]))) for u, v in pattern[1])
                     for mapping in self._embeddings(pattern, graph)}
            total += self._any(terms, graph[1])
        return float(total / max(1, self.size))

    def _any(self, terms, edges):
        """The probability that all edges of at least one of the terms exist, by conditioning on one edge."""
        if not terms:
            return Fraction(0)
        if frozenset() in terms:
            return Fraction(1)
        edge = min(min(terms, key=len))
        probability = edges[edge][1]
        exists = self._any({term - {edge} for term in terms}, edges)
        missing = self._any({term for term in terms if edge not in term}, edges) if probability < 1 else 0
        return probability * exists + (1 - probability) * missing

    def _verdict(self, value):
        verdict = Verdict()
        verdict.values.append(value)
        verdict.atLeast(value, self.t["minSup"] - self.slack)
        verdict.border = verdict.border or value < self.t["minSup"] + EPSILON
        return verdict


class GraphCoverageModel(Model):
    """Coverage patterns of graphs: the search of the algorithm's documentation over the frequent subgraphs, since
    not every set that satisfies the conditions is a pattern (a pattern that covers enough is not extended)."""

    kind = "graph"

    def read(self):
        self.last, self.found = 0, None

    def _all(self, limit, deadline):
        graphs = GraphModel(dict(self.entry, output="all"), [], self.records,
                            {"minSup": math.ceil(self.t["minSup"] - EPSILON)}, self.sep)
        graphs.single = False                                             # the algorithm leaves out single vertices
        subgraphs, _ = graphs.enumerate(limit, deadline)
        patterns = {number: pattern for known in graphs.classes.values() for number, pattern in known}
        contains = [{number for number in subgraphs
                     if next(graphs._embeddings(patterns[number], graph), None) is not None}
                    for graph in graphs.graphs]
        total = len(subgraphs)
        order = sorted((g for g in range(self.size) if total and len(contains[g]) / total >= self.t["minGTC"]),
                       key=lambda g: -len(contains[g]))
        found, level = {}, []

        def test(pattern):
            before = set().union(*(contains[g] for g in pattern[:-1]))
            last = contains[pattern[-1]]
            if len(pattern) > 1 and len(before & last) / len(last) > self.t.get("maxOR", 0.2):
                return
            covered = len(before | last) / total
            if covered >= self.t["minGTPC"]:
                found[tuple(sorted(map(str, pattern)))] = [covered]
            else:
                level.append(pattern)

        for g in order:
            test((g,))
        while level:
            current, tested = list(level), 0
            level.clear()
            for a, b in itertools.combinations(current, 2):
                tested += 1
                if tested > limit or time.monotonic() > deadline:
                    raise TooLarge
                if a[:-1] == b[:-1]:
                    test((*a, b[-1]))
        return found

    def evaluate(self, pattern):
        if self.found is None:
            self.found = self._all(20000, time.monotonic() + 20)
        if pattern not in self.found:
            return None
        verdict = Verdict()
        verdict.values += self.found[pattern]
        return verdict

    def enumerate(self, limit, deadline):
        return self._all(limit, deadline), set()


# ---- the definition of every family

# family, or (family, algorithm) where an algorithm differs from its family: (format, condition, options). The options
# are temporal (a line starts with a timestamp), region (only the strongest region of a fuzzy item is kept), quantities
# (the values are quantities to fuzzify), totals (the condition uses the sum of a transaction), union (a pattern may
# hold in transactions that do not contain all its items) and mutual (two items are neighbours if each lists the other)
ITEMSETS = {
    "frequentPattern": ("crisp", _frequent, ()),
    "correlatedPattern": ("crisp", _correlated, ()),
    "relativeFrequentPattern": ("crisp", _relative, ()),
    "multipleMinimumSupportBasedFrequentPattern": ("crisp", _multipleSupports, ()),
    "faultTolerantFrequentPattern": ("crisp", _tolerant, ("union",)),
    "uncertainFaultTolerantFrequentPattern": ("crisp", _tolerant, ("union",)),
    "coveragePattern": ("crisp", _coverage, ("union",)),
    ("coveragePattern", "FuzzyCMine"): ("valued", _coverage, ("union",)),
    "weightedFrequentPattern": ("crisp", _weighted, ()),
    "periodicFrequentPattern": ("crisp", _periodicFrequent, ("temporal",)),
    ("periodicFrequentPattern", "kPFPMiner"): ("crisp", _mostPeriodic, ("temporal",)),
    "partialPeriodicPattern": ("crisp", _partialPeriodic, ("temporal",)),
    ("partialPeriodicPattern", "GThreePGrowth"): ("crisp", _relativePeriodic, ("temporal",)),
    "partialPeriodicPatternInMultipleTimeSeries": ("crisp", _partialPeriodic, ("temporal",)),
    "partialPeriodicFrequentPattern": ("crisp", _partialPeriodicFrequent, ("temporal",)),
    "localPeriodicPattern": ("crisp", _local, ("temporal",)),
    "recurringPattern": ("crisp", _recurring, ("temporal",)),
    "stablePeriodicFrequentPattern": ("crisp", _stable, ("temporal",)),
    "periodicCorrelatedPattern": ("crisp", _periodicCorrelated, ("temporal",)),
    "weightedFrequentRegularPattern": ("crisp", _weightedRegular, ("temporal",)),
    "georeferencedFrequentPattern": ("crisp", _frequent, ("mutual",)),
    "geoReferencedPeriodicFrequentPattern": ("crisp", _periodicFrequent, ("temporal", "mutual")),
    "georeferencedPartialPeriodicPattern": ("crisp", _partialPeriodic, ("temporal", "mutual")),
    "weightedFrequentNeighbourhoodPattern": ("valued", _weightedSum, ("totals", "mutual")),
    "highUtilityPattern": ("valued", _utility, ("totals",)),
    "highUtilityFrequentPattern": ("valued", _utilityFrequent, ("totals",)),
    "highUtilitySpatialPattern": ("valued", _utility, ("totals",)),
    "highUtilityGeoreferencedFrequentPattern": ("valued", _utilityFrequent, ("totals",)),
    "relativeHighUtilityPattern": ("valued", _relativeUtility, ("totals",)),
    "highUtilityPatternsInStreams": ("valued", _utility, ("totals",)),
    "fuzzyFrequentPattern": ("valued", _fuzzy, ("region",)),
    ("fuzzyFrequentPattern", "MFFIMiner"): ("valued", _fuzzy, ()),
    ("fuzzyFrequentPattern", "cuMFFIMiner"): ("valued", _fuzzy, ()),
    "fuzzyCorrelatedPattern": ("valued", _fuzzyCorrelated, ("quantities", "region")),
    "fuzzyPeriodicFrequentPattern": ("valued", _fuzzyPeriodic, ("temporal", "region")),
    "fuzzyPartialPeriodicPatterns": ("timed", _fuzzy, ("region",)),
    "fuzzyPartialPeriodicFrequentPattern": ("valued", _fuzzyPartial, ("temporal", "region")),
    "fuzzyGeoreferencedFrequentPattern": ("valued", _fuzzy, ("region",)),
    "fuzzyGeoreferencedPeriodicFrequentPattern": ("valued", _fuzzyPeriodic, ("temporal", "region")),
    "uncertainFrequentPattern": ("valued", _uncertain, ()),
    "uncertainPeriodicFrequentPattern": ("valued", _uncertainPeriodic, ("temporal",)),
    "uncertainGeoreferencedFrequentPattern": ("valued", _uncertain, ("mutual",)),
    "weightedUncertainFrequentPattern": ("valued", _weightedUncertain, ()),
}

_OTHERS = {
    "highUtilityPatternsInStreams": StreamModel,
    "sequentialPattern": SequenceModel,
    "multipleMinimumSupportBasedSequentialPattern": SequenceModel,
    "georeferencedFrequentSequencePattern": SequenceModel,
    "sequentialSpatialPattern": SequenceModel,
    "contiguousFrequentPattern": StringModel,
    "AssociationRules": RuleModel,
    "subgraphMining": GraphModel,
    "uncertainGraphMining": UncertainGraphModel,
    "graphTransactionalCoveragePattern": GraphCoverageModel,
}


def _key(entry):
    """The key of ITEMSETS of an algorithm: its own if it differs from its family."""
    return (entry["family"], entry["name"]) if (entry["family"], entry["name"]) in ITEMSETS else entry["family"]


def sameDefinition(entry, other):
    """Whether two algorithms are defined to return the same patterns with the same measures."""
    return entry["family"] == other["family"] and entry["output"] == other["output"] and _key(entry) == _key(other)


def defined(entry):
    """Whether the family of a registry entry has a definition."""
    return entry["family"] in _OTHERS or _key(entry) in ITEMSETS


def _class(entry):
    return _OTHERS.get(entry["family"], ItemModel)


def read(entry, path, sep="\t"):
    """``(header, records)`` of the database of an algorithm. A transaction without items is no transaction: a blank
    line, a line that holds only a timestamp, and a row of zeros of a binary matrix are left out."""
    kind = "binary" if entry["output"] == "binary" else _class(entry).kind
    header, records = readRecords(path, kind)
    if kind == "binary":
        records = [line for line in records if any(float(token) for token in _split(line, sep))]
    elif _key(entry) in ITEMSETS and "temporal" in ITEMSETS[_key(entry)][2]:
        records = [line for line in records if len(_split(line.partition(":")[0], sep)) > 1]
    return header, records


def model(entry, header, records, parameters, sep="\t", reported=None):
    """The :class:`Model` of a registry entry; ``reported`` holds the patterns of a top-k run.

    Raises
    ------
    Unsupported
        If the definition does not cover the parameters or the format of the database.
    """
    try:
        return _class(entry)(entry, header, records, parameters, sep, reported)
    except (IndexError, KeyError, ValueError) as error:
        if isinstance(error, Unsupported):
            raise
        raise Unsupported(f"the definition cannot read the database: {type(error).__name__}: {error}") from None
