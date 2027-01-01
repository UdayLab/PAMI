"""Stability: do the patterns hold in both halves of the database, or only in a part of it?

A pattern can be frequent and significant because of one unusual period, such as a sale. The database is split into two halves,
the earlier and the later one if it has timestamps, and otherwise at random with a fixed seed. For every pattern the share of the
transactions that hold it is computed in each half, by software that uses no mining algorithm. A pattern is *not stable* if

- its share is below the threshold of the run in one of the halves, and
- the two shares differ by more than chance explains: a two-sided test of two proportions, with Holm's correction for the number of
  patterns, at the level 0.05.

The first condition alone would reject patterns near the threshold for a difference that every random split has. The test takes the
transactions as independent, which is only roughly true for data with trends or seasons.

The test describes the database at hand. It does not prove that a pattern will hold in the future.
"""

import math
import random
from collections import defaultdict


ALPHA = 0.05


def applicable(entry):
    """None, or why the test does not suit an algorithm."""
    from PAMI.agent._execute import form

    if form(entry) != "items" or entry["database"] not in ("transactional", "temporal", "geo") or "faultTolerant" in entry["family"]:
        return "it needs patterns that are sets of items, in a database without values"
    if entry["output"] == "binary":
        return "it needs a database that lists the items of every transaction, not a matrix of 0 and 1"
    return None


def halves(path, sep="\t", temporal=False, seed=7):
    """``(covers, n)``: for each half, the set of its transactions that hold each item, and the number of transactions."""
    rows = []
    with open(path, encoding="utf-8-sig", errors="replace") as file:
        for line in file:
            fields = [field.strip() for field in line.rstrip("\r\n").split(sep)]
            items = {field for field in (fields[1:] if temporal else fields) if field}
            if items:
                rows.append((int(float(fields[0])) if temporal else 0, items))
    if temporal:
        rows.sort(key=lambda row: row[0])
    else:
        random.Random(seed).shuffle(rows)
    middle, found = len(rows) // 2, []
    for part in (rows[:middle], rows[middle:]):
        cover = defaultdict(set)
        for number, (_, items) in enumerate(part):
            for item in items:
                cover[item].add(number)
        found.append((cover, len(part)))
    return found


def _chance(first, n, second, m):
    """The p-value of the two-sided test that two shares are equal."""
    share = (first + second) / (n + m)
    if share in (0, 1):
        return 1.0
    return math.erfc(abs(first / n - second / m) / math.sqrt(share * (1 - share) * (1 / n + 1 / m)) / math.sqrt(2))


def test(patterns, path, sep="\t", temporal=False, threshold=None):
    """The shares of patterns (tuples of items) in both halves.

    Returns
    -------
    dict
        ``rows``, one ``(first, second, stable)`` per pattern in the given order, the ``threshold`` and the ``split``.
    """
    parts = halves(path, sep, temporal)
    if min(n for _, n in parts) < 1:
        raise ValueError("the database has too few transactions to be split")
    shares = []
    for items in patterns:
        pair = []
        for cover, n in parts:
            sets = sorted((cover.get(item, set()) for item in items), key=len)
            pair.append(len(set.intersection(*sets)) / n if sets else 0.0)
        shares.append(pair)
    total = sum(n for _, n in parts)
    if threshold is None:
        threshold = min((sum(share * n for share, (_, n) in zip(pair, parts)) / total for pair in shares), default=0)
    chances = [_chance(first * parts[0][1], parts[0][1], second * parts[1][1], parts[1][1]) for first, second in shares]
    changed, order = set(), sorted(range(len(chances)), key=chances.__getitem__)
    for rank, position in enumerate(order):
        if chances[position] > ALPHA / (len(order) - rank):
            break
        changed.add(position)
    return {"rows": [(first, second, min(first, second) >= threshold - 1e-12 or position not in changed)
                     for position, (first, second) in enumerate(shares)],
            "threshold": threshold, "alpha": ALPHA, "split": "earlier and later half" if temporal else "two random halves"}
