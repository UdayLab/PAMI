"""Random synthetic databases of several types, for the experiments of the tuner.

The sizes, the number of items, the lengths, the skew of the supports and the planted patterns are drawn at random, so
that the databases range from sparse to dense. Every default can be replaced. The same seed gives the same databases.

>>> from PAMI.extras.tuning.databases import generateDatabases
>>> generateDatabases("databases", count=10, maxTransactions=50000)                             # doctest: +SKIP
"""

import json
from pathlib import Path

import numpy as np

TYPES = ("transactional", "temporal", "utility", "uncertain", "fuzzy")
MAX_CELLS = 10_000_000                                     # transactions x average length of one database


def describe(count=25, types=TYPES, minTransactions=1000, maxTransactions=1_000_000, minItems=20, maxItems=500, seed=1):
    """The random descriptions of ``count`` databases, the types taking turns."""
    if not 1 <= minTransactions <= maxTransactions or not 2 <= minItems <= maxItems or count < 1:
        raise ValueError("count, the transactions and the items need 1 <= minimum <= maximum, and at least 2 items")
    if unknown := set(types) - set(TYPES):
        raise ValueError(f"unknown types {sorted(unknown)}; choose from {', '.join(TYPES)}")
    rng, found = np.random.default_rng(seed), []
    logUniform = lambda low, high: float(np.exp(rng.uniform(np.log(low), np.log(high))))
    rounds = -(-count // len(types))
    for index in range(count):
        # the sizes of one type are spread over the whole range, in random places of equal strata
        low = np.log(maxTransactions / minTransactions) / rounds * (index // len(types))
        n = int(minTransactions * np.exp(low + rng.uniform() * np.log(maxTransactions / minTransactions) / rounds))
        items = int(round(logUniform(minItems, maxItems)))
        average = min(logUniform(3, max(4, items * 0.4)), 60, MAX_CELLS / n)
        kind = types[index % len(types)]
        found.append({"name": f"{kind}-{index + 1:02d}", "type": kind, "transactions": n, "items": items,
                      "averageLength": round(average, 2), "skew": round(float(rng.uniform(0, 1.3)), 2),
                      "patterns": int(rng.integers(0, 21)), "planted": round(float(rng.uniform(0, 0.6)), 2),
                      "seed": int(rng.integers(2 ** 31))})
    return found


def transactions(spec):
    """(row, item) arrays without repetitions, sorted by transaction: the items 1..items of a description."""
    rng = np.random.default_rng(spec["seed"])
    n, m = spec["transactions"], spec["items"]
    weights = 1.0 / np.arange(1, m + 1) ** spec["skew"]
    lengths = np.clip(rng.poisson(spec["averageLength"], n), 1, m)
    rows = [np.repeat(np.arange(n), lengths)]
    items = [rng.choice(m, lengths.sum(), p=weights / weights.sum())]
    for _ in range(spec["patterns"]):
        # a pattern of correlated items, in the whole database or in one period of it
        pattern = rng.choice(m, min(m, int(rng.integers(2, 9))), replace=False)
        start, width = (0, n) if rng.uniform() < 0.5 else (int(rng.integers(0, n)), max(1, n // 4))
        holders = np.arange(start, min(n, start + width))
        holders = holders[rng.uniform(size=len(holders)) < spec["planted"] / max(1, spec["patterns"]) * 3]
        kept = rng.uniform(size=(len(holders), len(pattern))) < 0.9
        rows.append(np.repeat(holders, kept.sum(1)))
        items.append(np.broadcast_to(pattern, kept.shape)[kept])
    cells = np.unique(np.concatenate(rows).astype(np.int64) * m + np.concatenate(items))
    return cells // m, cells % m + 1


def write(spec, path):
    """Write the database of a description in the format that the algorithms of its type read."""
    rng = np.random.default_rng(spec["seed"] + 1)
    row, item = transactions(spec)
    kind, n = spec["type"], spec["transactions"]
    times = np.cumsum(rng.geometric(0.7, n)) if kind == "temporal" else None
    if kind == "utility":
        profit = rng.integers(1, 21, spec["items"] + 1)
        values = profit[item] * rng.integers(1, 6, len(item))
        totals = np.bincount(row, values, n).astype(int)
    elif kind in ("uncertain", "fuzzy"):
        values = np.round(rng.uniform(0.05, 1, len(item)), 2)
    ends = np.searchsorted(row, np.arange(n), side="right")
    names, start = item.astype(str), 0
    with open(path, "w", encoding="utf-8") as file:
        for index, end in enumerate(ends):
            line = "\t".join(names[start:end])
            if kind == "temporal":
                line = f"{times[index]}\t{line}"
            elif kind != "transactional":
                own = "\t".join(map(str, values[start:end]))
                line += f":{totals[index]}:{own}" if kind == "utility" else f":{own}"
            file.write(line + "\n")
            start = end


def generateDatabases(folder, count=25, **options):
    """Create the databases in ``folder`` and return their descriptions, with the ``path`` of each.

    ``options`` replace the defaults of :func:`describe`: ``types``, ``minTransactions``, ``maxTransactions``,
    ``minItems``, ``maxItems`` and ``seed``. A database that exists with the same description is kept.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    listing = folder / "databases.json"
    earlier = {d["name"]: d for d in json.loads(listing.read_text())} if listing.exists() else {}
    found = [dict(spec, path=str(folder / f"{spec['name']}.txt")) for spec in describe(count, **options)]
    for spec in found:
        if earlier.get(spec["name"]) != spec or not Path(spec["path"]).exists():
            write(spec, spec["path"])
    listing.write_text(json.dumps(found, indent=1))
    return found
