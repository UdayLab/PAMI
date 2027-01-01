"""Statistical significance: tell itemsets whose items belong together from combinations that chance alone produces.

A frequent itemset is not necessarily an association: two frequent items occur together often even if they are
independent, and among many itemsets some look associated by chance. The test therefore has two parts.

**The test of one pattern.** The null hypothesis of a pattern *X* is that, for at least one division of *X* into two
parts *Y* and *Z*, the transactions that contain *Y* contain *Z* no more often than expected from independence. Every
division is tested with the one-sided Fisher exact test, and the p-value of *X* is the largest of these p-values, which
is valid for a hypothesis of this form (an intersection-union test). A pattern in which an unrelated item was added to
an association is thus not significant, although its support exceeds the product of the supports of its items. This is
the *productive* itemset of Webb, "Self-sufficient itemsets", ACM TKDD 4(1), 2010.

**The correction for multiple testing.** The itemsets were selected by their support in the same database, so that a
correction by the number of *reported* patterns would be too small. The correction counts every itemset that could have
been reported: with *m* items, the p-value of a pattern of *L* items is multiplied by C(m, L) and by 2^(L-1), the
weights 2^-(L-1) of the lengths L = 2, 3, ... having the sum 1 (layered critical values, after Webb, Machine Learning
71, 2008). By the union bound, the probability that at least one reported pattern is a false discovery is at most
*alpha*, whatever minSup was used and however often it was changed.

The test assumes that the transactions are independent of each other. In a temporal database whose neighbouring
transactions resemble each other, the p-values are too small. A single item has no association and is not tested.
"""

import json
import math
import time

from PAMI.agent import _definitions

ALPHA = 0.05
MAX_ITEMS = 16                                     # a pattern of L items has 2^(L-1) - 1 divisions
ASSUMPTION = "the transactions are assumed to be independent of each other"


def applicable(entry):
    """None if the patterns of a registry entry can be tested, or the reason why they cannot."""
    found = _definitions.ITEMSETS.get(_definitions._key(entry))
    if found is None:
        return f"the patterns of {entry['family']} are not sets of items"
    kind, _, options = found
    if "union" in options:
        return f"a pattern of {entry['family']} need not occur as a whole in a transaction"
    if entry["family"].startswith(("fuzzy", "uncertain", "weightedUncertain")):
        return f"the items of {entry['family']} occur only to a degree or with a probability"
    return None


def checkAlpha(alpha):
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise ValueError(f"alpha={alpha!r} is invalid: it must be a number between 0 and 1")
    return float(alpha)


def fisher(both, first, second, size):
    """The one-sided p-value of Fisher's exact test: the probability that two parts with the supports ``first`` and
    ``second`` occur together in at least ``both`` of ``size`` transactions if they are independent."""
    low, high = max(both, first + second - size), min(first, second)
    if low > high:
        return 0.0
    if low <= max(0, first + second - size):
        return 1.0

    def logChoose(n, k):
        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)

    term = math.exp(logChoose(first, low) + logChoose(size - first, second - low) - logChoose(size, second))
    if both * size > first * second:                                   # the terms decrease: sum them from the largest
        total = 0.0
        for k in range(low, high + 1):
            total += term
            following = term * (first - k) * (second - k) / ((k + 1) * (size - first - second + k + 1))
            if following < total * 1e-17:
                break
            term = following
        return min(1.0, total)
    return 1.0                                     # not more often than expected: never significant, so not computed


class Tester:
    """The test of the patterns of one database.

    Parameters
    ----------
    entry : dict
        The registry entry of the algorithm, which determines the format of the database.
    database : str
        The name of the database file.
    parameters : dict
        The parameters of the run.
    sep : str
        The separator of the database.

    Raises
    ------
    ValueError
        If the patterns of the algorithm cannot be tested; the message says why.
    """

    def __init__(self, entry, database, parameters, sep="\t"):
        reason = applicable(entry)
        if reason:
            raise ValueError(f"no significance test: {reason}")
        header, records = _definitions.read(entry, database, sep)
        model = _definitions.model(dict(entry, output="binary" if entry["output"] == "binary" else "all"), header,
                                   records, {n: v for n, v in parameters.items() if n != "k"}, sep)
        self.size, self.items = model.size, len(model.columns)
        self.rows = {}
        for item, column in model.columns.items():                     # one bit per transaction
            bits = bytearray(self.size // 8 + 1)
            for row in column:
                bits[row >> 3] |= 1 << (row & 7)
            self.rows[item] = int.from_bytes(bits, "little")
        self.supports = {}

    def support(self, items):
        found = self.supports.get(items)
        if found is None:
            rows = -1
            for item in items:
                rows &= self.rows[item]
            found = rows.bit_count()
            if len(self.supports) < 500_000:
                self.supports[items] = found
        return found

    def factor(self, length):
        """The number by which the p-value of a pattern of ``length`` items is multiplied."""
        return math.comb(self.items, length) * 2 ** (length - 1)

    def test(self, pattern, alpha=ALPHA):
        """The corrected p-value of a pattern of at least two items, or None if it has more than ``MAX_ITEMS`` items.

        The divisions are tested until one of them shows that the pattern is not significant; the value is then a
        lower bound of the corrected p-value, which already exceeds ``alpha``.
        """
        items = tuple(sorted(pattern))
        if len(items) > MAX_ITEMS:
            return None
        both, factor, largest = self.support(items), self.factor(len(items)), 0.0
        for chosen in range(1, 2 ** (len(items) - 1)):                 # the last item is always in the second part
            first = tuple(item for index, item in enumerate(items) if chosen >> index & 1)
            second = tuple(item for index, item in enumerate(items) if not chosen >> index & 1)
            largest = max(largest, fisher(both, self.support(first), self.support(second), self.size))
            if largest * factor > alpha:
                break
        return min(1.0, largest * factor)

    def testAll(self, patterns, alpha=ALPHA, seconds=300):
        """``{pattern: corrected p-value}`` of the patterns of at least two items; None for a pattern that has too many
        items or was not reached within ``seconds``."""
        deadline = None if seconds is None else time.monotonic() + seconds
        found = {}
        for pattern in patterns:
            if len(pattern) > 1:
                late = deadline is not None and time.monotonic() > deadline
                found[pattern] = None if late else self.test(pattern, alpha)
        return found


def select(tester, path, target, alpha=ALPHA, seconds=300):
    """Write the significant patterns of the file ``path`` to ``target``, with their corrected p-values ``p``.

    Returns the numbers of tested, significant and untested patterns, and what they mean.
    """
    with open(path, encoding='utf-8-sig') as file:
        records = [json.loads(line) for line in file]
    values = tester.testAll([tuple(record["items"]) for record in records], alpha, seconds)
    kept = []
    for record in records:
        p = values.get(tuple(record["items"]))
        if p is not None and p <= alpha:
            kept.append(dict(record, p=p))
    with open(target, "w", encoding='utf-8') as file:
        file.writelines(json.dumps(record) + "\n" for record in kept)
    untested = sum(p is None for p in values.values())
    return {"alpha": alpha, "reported": len(records), "tested": len(values) - untested, "significant": len(kept),
            "untested": untested, "singleItems": len(records) - len(values), "items": tester.items,
            "correction": "family-wise error rate over all itemsets of the database", "assumption": ASSUMPTION,
            "patterns": str(target), "allPatterns": str(path)}


def describe(outcome):
    """The outcome in words."""
    text = (f"{outcome['significant']} of {outcome['tested']} tested patterns of two or more items are significant "
            f"at alpha={outcome['alpha']:g} after the correction for multiple testing")
    if outcome["untested"]:
        text += f"; {outcome['untested']} patterns were not tested (too long, or the time was over) and are left out"
    return text
