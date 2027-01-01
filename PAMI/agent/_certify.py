"""Certificates: prove that a mining result is sound and complete, or name the patterns that are wrong or missing.

The *checker* of this module shares no mining code with the algorithms; what a threshold means, it reads from
:mod:`PAMI.constraints`. It walks the set-enumeration tree of the items,
in which the children of a pattern *X* add one item that follows the items of *X* in a fixed order, and it keeps one
invariant: **a subtree is left out only if no pattern in it can satisfy the definition.** Every pattern that satisfies
the definition is therefore reached, by induction on its prefixes, and compared with the result.

*Extension scan.* One scan of the transactions that contain *X* (the *cover* of *X*) gives the measures of all patterns
``X + {i}`` at once. The minimal patterns that are not in the result, whose number can exceed that of the patterns by
orders of magnitude, are never listed one by one. The scan reads the items of these transactions or, if the
transactions are long, intersects bit vectors.

*Shared covers.* Patterns with the same cover have the same extensions. For databases without values, the number of
scans is therefore the number of distinct covers, i.e., of closed patterns, and not the number of patterns. Sharing is
given up if it does not save as many scans as it makes among the first ones, as in a sparse database.

*Partial certificates.* When the time is over, the checker names the first items whose subtrees it has finished. For
these, the statement is as strong as a full certificate.

A bound that leaves out a subtree must be valid. The checker uses four kinds: a condition that
:mod:`PAMI.agent._definitions` marks as pruning; a lower bound of the support that the thresholds imply; for
utilities and weights that are not negative, the utility of a pattern plus that of the items that follow it (the
remaining utility); and a condition that is anti-monotone for the order of the items.

*Conditional anti-monotone property* (also: conditional or sorted downward closure property). Some conditions can hold
for a pattern although they fail for a subset, but not if they fail for a *prefix* of the pattern in a suitable order of
the items. Since a subtree holds only patterns whose prefix is its root, this is sufficient to leave it out. For itemsets,
these are the convertible anti-monotone constraints of Pei, Han and Lakshmanan (doi:10.1023/B:DAMI.0000023674.74932.4c);
for sequences, Pei, Han and Wang call the property prefix anti-monotonic (doi:10.1007/s10844-006-0006-z).

- *Relative support*, ``sup(X) / min(sup(i))``, and the relative periodic support, with the items in ascending order of
  their support. The first item of a pattern has the smallest support, so that an item that follows leaves the
  denominator as it is, while the numerator cannot grow.
- *Multiple minimum supports*, ``sup(X) >= min(MIS(i))``, in ascending order of the MIS values. The first item
  determines the threshold of the whole subtree.

The weighted support would also qualify, in descending order of the weights. It is not used, because frequent items then
come early and the larger scans cost more than the cuts save.
"""

import time

import numpy as np
import psutil

from PAMI.agent import _definitions as definitions
from PAMI._thresholds import _plain
from PAMI.agent._definitions import EPSILON, Unsupported

VALUED = {"_utility": "sum", "_utilityFrequent": "sum", "_relativeUtility": "sum", "_weightedSum": "sum",
          "_fuzzy": "min", "_fuzzyCorrelated": "min", "_fuzzyPeriodic": "min", "_fuzzyPartial": "min",
          "_uncertain": "product", "_uncertainPeriodic": "product", "_weightedUncertain": "product"}


TRIAL = 256                                # scans after which the sharing of covers must have saved as many scans


class Rows:
    """The cover of a pattern, with the aggregate of its values that the scan has computed."""

    __slots__ = ("rows", "aggregate", "weight")

    def __init__(self, rows, aggregate=None, weight=None):
        self.rows, self.aggregate, self.weight = rows, aggregate, weight

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows.tolist())


class _TimeOver(Exception):
    pass


def leastSupport(model):
    """A lower bound of the support of every pattern that satisfies the thresholds."""
    t, name = model.t, model.condition.__name__
    least = 1
    if name in ("_frequent", "_correlated", "_relative", "_periodicFrequent", "_partialPeriodicFrequent", "_stable",
                "_periodicCorrelated", "_utilityFrequent"):
        least = t["minSup"]
    elif name == "_multipleSupports":
        least = min(model.MIS.values(), default=1)
    elif name in ("_partialPeriodic", "_relativePeriodic"):
        least = t["minPS"]                                           # a periodic support never exceeds the support
    elif name == "_recurring":
        least = t["minPS"] * t["minRec"]
    return max(1, int(np.ceil(least - EPSILON)))


def ordered(model, columns):
    """The items in the order of the walk, for which the conditions marked ``ordered`` are anti-monotone. Otherwise,
    and among equals, rare items come first: the covers, and with them the scans, stay small."""
    least = model.MIS if model.condition.__name__ == "_multipleSupports" else {}
    return sorted(columns, key=lambda item: (least.get(item, 0), len(columns[item]), item))


def covers(entry):
    """Whether the checker covers the family of a registry entry."""
    return entry["family"] not in definitions._OTHERS and definitions._key(entry) in definitions.ITEMSETS and \
        "union" not in definitions.ITEMSETS[definitions._key(entry)][2]


class Checker:
    """The checker for a definition (:class:`PAMI.agent._definitions.ItemModel`).

    Raises
    ------
    Unsupported
        If a pattern of the family can hold in a transaction without all its items, or a value is negative.
    """

    def __init__(self, model, memory=400_000_000):
        if type(model) is not definitions.ItemModel or "union" in model.options:
            raise Unsupported("the checker covers itemsets that hold in the transactions with all their items")
        self.model, self.name = model, model.condition.__name__
        self.how = VALUED.get(self.name)
        self.least = leastSupport(model)
        self.scans = self.reached = self.shared = 0
        self.memory, self.memo = memory, {}
        self.limit = 2 * 2 ** 30                                       # bytes that the walk may add
        columns = {item: column for item, column in model.columns.items() if len(column) >= self.least}
        if self.how and any(value < 0 for column in columns.values() for value in column.values()):
            raise Unsupported("the bounds of the checker need values that are not negative")
        if min(getattr(model, "stamps", None) or [0]) < 0:
            raise Unsupported("the periods start at time 0, so that the checker needs timestamps that are not negative")
        if self.how == "product" and any(value > 1 for column in columns.values() for value in column.values()):
            raise Unsupported("the bounds of the checker need probabilities of at most 1")
        self.items = ordered(model, columns)
        sizes = [len(columns[item]) for item in self.items]
        rows = np.fromiter((row for item in self.items for row in columns[item]), np.int64, sum(sizes))
        codes = np.repeat(np.arange(len(self.items)), sizes)
        values = np.fromiter((value for item in self.items for value in columns[item].values()), float, sum(sizes)) \
            if self.how else None
        order = np.lexsort((codes, rows))
        self.codes = codes[order]
        self.start = np.concatenate(([0], np.cumsum(np.bincount(rows, minlength=model.size)))).astype(np.int64)
        if self.how:
            self.values = values[order]
            largest = float(values.sum())
            # sums of whole numbers are exact, so that a pattern at a threshold is decided
            self.whole = largest < definitions.WHOLE and bool((values == np.floor(values)).all())
        if self.how == "sum":
            self.totals = np.asarray(model.totals)
            total = np.concatenate(([0.0], np.cumsum(self.values)))
            # the values of an entry and of the later items in its transaction
            self.rest = total[self.start[rows[order] + 1]] - total[:-1]
            bound = float(model.t["minUtil" if "minUtil" in model.t else "minWS"])
            # at most the error of the sums of nonnegative numbers, so that rounding never cuts a subtree
            slack = 0 if self.whole else 1e-6 * max(1, abs(bound)) + 8 * len(values) * np.finfo(float).eps * largest
            self.bound = bound - slack
        self.bits = None                                               # bit vectors of the items, made when they pay
        self.near = None
        if model.neighbours is not None:
            self.near = np.array([[a == b or model._near(a, (b,)) for b in self.items] for a in self.items], dtype=bool)

    def total(self, values):
        """The sum of values as in :func:`PAMI.agent._definitions.total`: an int, and exact, if all are whole numbers."""
        found = float(values.sum())
        whole = self.whole or found.is_integer() and found < definitions.WHOLE and (values == np.floor(values)).all()
        return int(found) if whole else found

    def scan(self, rows, last, held, allowed):
        """The extensions of a pattern by the items after ``last``: their codes, covers and aggregates.

        ``held`` is the aggregate of the pattern in each transaction of its cover ``rows``.
        """
        begin, sizes = self.start[rows], self.start[rows + 1] - self.start[rows]
        ends = np.cumsum(sizes)
        self.scans += 1
        if not len(ends) or not ends[-1]:
            return []
        # reading an entry takes about 10 ns, and one intersection 300 ns and 0.3 ns for every transaction
        if self.how is None and 10 * ends[-1] > (len(self.items) - last - 1) * (300 + 0.3 * self.model.size):
            return self.intersect(rows, last, allowed)
        entries = np.repeat(begin - ends + sizes, sizes) + np.arange(ends[-1])
        codes, positions = self.codes[entries], np.repeat(np.arange(len(rows)), sizes)
        counts = np.bincount(codes, minlength=len(self.items))
        keep = counts >= self.least
        keep[:last + 1] = False
        if allowed is not None:
            keep &= allowed
        if self.how == "sum":
            reach = np.bincount(codes, held[positions] + self.rest[entries], len(self.items))
            keep &= reach >= self.bound
        chosen = np.flatnonzero(keep[codes])
        if not len(chosen):
            return []
        chosen = chosen[np.argsort(codes[chosen], kind="stable")]
        found = np.flatnonzero(keep)
        cuts = np.concatenate(([0], np.cumsum(counts[found])))
        covers, before = rows[positions[chosen]], None
        if self.how:
            old, new = held[positions[chosen]], self.values[entries[chosen]]
            before = old + new if self.how == "sum" else np.minimum(old, new) if self.how == "min" else old * new
        return [(int(code), covers[a:b], None if before is None else before[a:b])
                for code, a, b in zip(found, cuts[:-1], cuts[1:])]

    def intersect(self, rows, last, allowed):
        """:meth:`scan` for a database without values, by bit vectors: faster if the transactions are long."""
        size = self.model.size

        def vector(members):
            marks = np.zeros(size, dtype=np.uint8)
            marks[members] = 1
            return int.from_bytes(np.packbits(marks, bitorder="little").tobytes(), "little")

        if self.bits is None:
            self.bits = [vector(np.fromiter(self.model.columns[item], np.int64)) for item in self.items]
        cover, found = vector(rows), []
        for code in range(last + 1, len(self.items)):
            if allowed is None or allowed[code]:
                common = cover & self.bits[code]
                if common.bit_count() >= self.least:
                    marks = np.frombuffer(common.to_bytes((size + 7) // 8, "little"), dtype=np.uint8)
                    found.append((code, np.flatnonzero(np.unpackbits(marks, bitorder="little")), None))
        return found

    def extensions(self, rows, last, held, allowed):
        """:meth:`scan`, with one scan for all patterns of the same cover if the database has no values."""
        if self.how or self.near is not None or self.memo is None:
            return self.scan(rows, last, held, allowed)
        key = rows.tobytes()
        if self.scans == TRIAL and self.shared < TRIAL:            # few covers repeat: sharing costs more than it saves
            self.memo = None
            return self.scan(rows, last, held, allowed)
        known = self.memo.get(key)
        if known is None:
            known = self.scan(rows, -1, None, None)
            size = len(key) + sum(cover.nbytes for _, cover, _ in known)
            if size <= self.memory:
                self.memory -= size
                self.memo[key] = known
        else:
            self.shared += 1
        return [extension for extension in known if extension[0] > last]

    def walk(self, visit, deadline=None, first=None):
        """Call ``visit(items, verdict)`` for every pattern that satisfies the definition, border cases included;
        returns the finished first items, and whether these are all."""
        model, finished = self.model, []
        model._prepare()
        everything = np.arange(model.size, dtype=np.int64)
        neutral = {"sum": 0.0, "min": np.inf, "product": 1.0}.get(self.how)
        held = None if neutral is None else np.full(model.size, neutral)
        verdicts, calls, process = {}, 0, psutil.Process()
        start = process.memory_info().rss

        def judge(items, cover, before):
            if self.how is None:
                rows = Rows(cover)
            else:
                weight = self.total(self.totals[cover]) if self.how == "sum" else None
                rows = Rows(cover, self.total(before), weight)
            if self.name == "_frequent":                         # the measures depend on the size of the cover only
                if len(cover) not in verdicts:
                    verdicts[len(cover)] = model._verdict(items, rows)
                return verdicts[len(cover)]
            if self.how is None and self.name in ("_periodicFrequent", "_mostPeriodic", "_partialPeriodic", "_local",
                                                  "_recurring", "_stable", "_partialPeriodicFrequent"):
                key = cover.tobytes()                            # the measures depend on the cover only
                if key not in verdicts:
                    if len(verdicts) > 200_000:
                        verdicts.clear()
                    verdicts[key] = model._verdict(items, rows)
                return verdicts[key]
            return model._verdict(items, rows)

        def grow(items, rows, last, before, allowed):
            nonlocal calls
            calls += 1
            if deadline is not None and time.monotonic() > deadline:
                raise _TimeOver
            if self.limit and not calls % 256 and process.memory_info().rss - start > self.limit:
                raise _TimeOver
            children = []
            for code, cover, value in self.extensions(rows, last, before, allowed):
                if self.near is not None and not self.near[code][[self.position[item] for item in items]].all():
                    continue
                pattern = (*items, self.items[code])
                verdict = judge(pattern, cover, value)
                self.reached += 1
                if verdict.ok:
                    visit(pattern, verdict)
                if verdict.follow or self.how == "sum":           # the bound of the scan is valid for the subtree
                    children.append((pattern, cover, code, value))
            for pattern, cover, code, value in children:
                if code + 1 < len(self.items):
                    grow(pattern, cover, code, value, None if self.near is None else
                         self.near[code] if allowed is None else allowed & self.near[code])
                if len(pattern) == 1:
                    finished.append(pattern[0])

        self.position = {item: code for code, item in enumerate(self.items)}
        try:
            grow((), everything, -1, held, None)
        except (_TimeOver, RecursionError):                    # a very long pattern: what is finished stays proven
            return finished, False
        return finished, True


def certify(patterns, model, seconds=None):
    """Check a result against the definition of its family.

    Parameters
    ----------
    patterns : dict
        The result: {items: measures}, the items as a tuple in any order.
    model : PAMI.agent._definitions.ItemModel
        The definition, bound to the database and the thresholds.
    seconds : float or None
        The time after which the checker stops with a partial certificate.

    Returns
    -------
    dict
        ``status``: ``certified``, ``partial`` or ``refuted``; ``missing``, ``extra`` and ``different``: the faults, as
        lists of patterns; ``undecided``: the number of patterns whose measure equals a threshold up to rounding, or the
        last measure of a top-k result; ``omitted``: the number of last measures that the result does not hold;
        ``finished``: for a partial certificate, the items (see ``order``) whose subtrees are proven; ``answer``: the
        correct result, unless the certificate is partial; and the numbers of ``scans``, of
        patterns ``reached`` and of ``seconds``.

    Raises
    ------
    Unsupported
        If the checker does not cover the family or the database.
    """
    begin = time.monotonic()
    checker = Checker(model)
    output, answer, border = model.entry["output"], {}, set()

    def visit(items, verdict):
        items = tuple(sorted(items))
        answer[items] = verdict.values
        if verdict.border:
            border.add(items)

    finished, complete = checker.walk(visit, None if seconds is None else begin + seconds)
    reported, repeated = {}, []
    for items, values in patterns.items():
        items = tuple(sorted(items))
        if items in reported:
            repeated.append(items)
        reported[items] = values
    if output in ("closed", "maximal"):
        if not complete:
            raise Unsupported("a closed or maximal result has no partial certificate")
        if border:
            raise Unsupported("a pattern at a threshold up to rounding decides whether others are closed or maximal")
        absorbed = {items[:i] + items[i + 1:] for items in answer for i in range(len(items))} \
            if output == "maximal" else \
            {smaller for items, values in answer.items() for i in range(len(items))
             for smaller in (items[:i] + items[i + 1:],) if smaller in answer and answer[smaller][0] == values[0]}
        answer = {items: values for items, values in answer.items() if items not in absorbed}
    rank, proven = checker.position, set(finished)

    def judged(items):
        """Whether a pattern lies in a part that the checker has finished."""
        return complete or not items or min(items, key=rank.__getitem__) in proven

    missing = [items for items in answer if items not in reported and items not in border and judged(items)]
    extra = set(repeated)
    if model.top and len(reported) > int(model.k):                    # the invalid and the weakest ones are too many
        sign = 1 if model.condition is definitions._mostPeriodic else -1
        extra.update(sorted(reported, key=lambda items: (items not in answer, sign * reported[items][0]
                                                         if reported[items] else 0))[int(model.k):])
    for items in reported:
        if items not in answer and (complete or any(item not in rank for item in items) or judged(items)):
            extra.add(items)
    extra = sorted(extra)
    # an algorithm may leave out the last measures, but then for all patterns; the certificate says how many
    omitted = max(0, min((len(answer[items]) - len(values) for items, values in reported.items() if items in answer),
                         default=0))
    different = [items for items, values in reported.items() if items in answer and
                 _differ(values, answer[items], model.tolerance, omitted)]
    status = "refuted" if missing or extra or different else "certified" if complete else "partial"
    return {"status": status, "missing": missing, "extra": extra, "different": different, "undecided": len(border),
            "omitted": omitted, "finished": finished, "order": checker.items, "answer": answer if complete else None,
            "scans": checker.scans, "shared": checker.shared, "reached": checker.reached,
            "seconds": time.monotonic() - begin}


def certifyResult(patterns, algorithm, database, parameters, sep="\t", seconds=None):
    """Check any result for a pattern family of PAMI, whoever or whatever has computed it.

    Parameters
    ----------
    patterns : dict or str
        ``{items: measures}``, such as ``{("bread", "milk"): [4]}``, or a file of JSON lines
        ``{"items": [...], "values": [...]}``. The items of a pattern may also be one string that joins them by tabs,
        as in the result of ``getPatterns()``. The later measures of the family may be left out.
    algorithm : str
        An algorithm of the registry, such as ``"PAMI.frequentPattern.basic.FPGrowth.FPGrowth"``; it names the family
        and the kind of output, and is not run.
    database : str
        The database.
    parameters : dict
        The thresholds, by their names in the algorithm.
    sep : str
        The separator of the database.
    seconds : float or None
        The time limit, as for :func:`certify`.

    Returns
    -------
    dict
        The result of :func:`certify`.

    Examples
    --------
    >>> import tempfile, os
    >>> from PAMI.agent import certifyResult
    >>> path = os.path.join(tempfile.mkdtemp(), "receipts.txt")
    >>> with open(path, "w") as file:
    ...     _ = file.write("bread\\tmilk\\nbread\\tbutter\\tmilk\\nbread\\tbutter\\n")
    >>> found = {("bread",): [3], ("milk",): [2], ("butter",): [2], ("bread", "milk"): [2]}
    >>> check = certifyResult(found, "PAMI.frequentPattern.basic.FPGrowth.FPGrowth", path, {"minSup": 2})
    >>> check["status"], check["missing"]
    ('refuted', [('bread', 'butter')])
    """
    from PAMI.agent._execute import ExecutionError, arguments, canonicalParameters
    from PAMI.agent._validate import schema
    from PAMI.agent._registry import registry

    if algorithm not in registry():
        raise ExecutionError(f"{algorithm!r} is not a registered PAMI algorithm")
    entry = registry()[algorithm]
    arguments(entry, database, parameters, sep)              # unknown, missing and invalid parameters raise an error
    parameters = {name: _plain(value) for name, value in canonicalParameters(entry, parameters).items()}
    repeated = []
    if not isinstance(patterns, dict):
        try:
            patterns, check = schema(patterns)
        except (ValueError, KeyError, TypeError) as error:
            raise ExecutionError(f"the file is no result of JSON lines: {type(error).__name__}: {error}") from None
        repeated += check["repeated"]
    given, patterns = patterns, {}
    ofItems = definitions._key(entry) in definitions.ITEMSETS
    for items, values in given.items():
        if ofItems and isinstance(items, str) and "\t" in items:   # a key of getPatterns(), such as "bread\tmilk"
            items = tuple(item for item in items.split("\t") if item)
        items = (items,) if isinstance(items, str) else tuple(map(str, items))
        if items in patterns:                                  # such as ("a",) and "a", or (1,) and ("1",)
            repeated.append(items)
        patterns[items] = _numbers(values)
    header, records = definitions.read(entry, database, sep)
    found = certify(patterns, definitions.model(entry, header, records, parameters, sep, patterns), seconds)
    if repeated:
        found.update(status="refuted", extra=sorted({*found["extra"], *(tuple(sorted(map(str, items))) for items in repeated)}))
    return found


def _numbers(values):
    """The measures of a pattern as a list. Some algorithms return them as text, such as ``"4.0"`` or ``"5 : 0.6"``;
    a text that holds anything but numbers stays as it is, and is refuted."""
    out = []
    for value in values if isinstance(values, (list, tuple)) else [values]:
        try:
            out += [float(part) for part in value.split(":")] if isinstance(value, str) else [value]
        except ValueError:
            out.append(value)
    return out


def _differ(found, expected, tolerance, omitted):
    """Whether two lists of measures differ. Whole numbers must be equal; NaN equals nothing."""
    return not found or not all(isinstance(a, (int, float, np.number)) for a in found) or \
        len(found) + omitted != len(expected) or \
        any(not (a == b if isinstance(b, int) else abs(a - b) <= tolerance * abs(b))
            for a, b in zip(found, expected))
