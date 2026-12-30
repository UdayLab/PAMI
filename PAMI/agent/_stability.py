"""Stability: do the patterns hold in both halves of the database, or only in a part of it?

A pattern can be frequent and significant because of one unusual period, such as a sale. The database is split into two halves,
the earlier and the later one if it has timestamps, and otherwise at random with a fixed seed. For every pattern the share of the
transactions that hold it is computed in each half, by software that uses no mining algorithm. A pattern is *stable* if its share
reaches the threshold in both halves. The lowest share of any reported pattern is that threshold, unless one is given.

The test describes the database at hand. It does not prove that a pattern will hold in the future.
"""

import random
from collections import defaultdict


def applicable(entry):
    """None, or why the test does not suit an algorithm."""
    from PAMI.agent._execute import form

    if form(entry) != "items" or entry["database"] not in ("transactional", "temporal", "geo") or "faultTolerant" in entry["family"]:
        return "it needs patterns that are sets of items, in a database without values"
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
    return {"rows": [(first, second, min(first, second) >= threshold - 1e-12) for first, second in shares], "threshold": threshold,
            "split": "earlier and later half" if temporal else "two random halves"}
