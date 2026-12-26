"""Data profiling: the kind of a database, its statistics and its problems, computed in one pass over the file.

The profile is the feature vector F(D) of the database that the other agents use: the number of transactions n, the
number of distinct items d, the minimum, average and maximum transaction length, the density (average length / d), the
temporal features (timestamps, gaps, order) and the data-quality problems (empty transactions, items repeated in a
transaction, timestamps out of order, malformed lines). It also holds the item supports at a few quantiles, from which
the Parameter Advisor starts its threshold search.

The kind of a database is inferred from its lines, PAMI's file formats being

- transactional: ``item<sep>item<sep>...``;
- temporal: ``timestamp<sep>item<sep>item...``;
- utility: ``items:total utility:utilities``;
- fuzzy or uncertain: ``items:values``, with values in [0, 1]; the two cannot be told apart from the file, so the
  profile reports both and the user's request decides;
- with a timestamp first, the temporal forms of the last three.

When every token is an integer, a transactional database whose first items increase looks like a temporal one: the
profile then reports the kind as ambiguous instead of guessing.
"""

import math
import re
from collections import Counter
from pathlib import Path

from PAMI.agent._state import sha256

_INTEGER = re.compile(r"^-?\d+$")
_NUMBER = re.compile(r"^-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")


class ProfileError(ValueError):
    """The file cannot be profiled: it is missing, empty or not in a PAMI format."""


def _split(text, sep):
    return [token.strip() for token in (text.split(sep) if sep != " " else text.split()) if token.strip()]


def detectSeparator(lines):
    """The separator of the file: tab, comma or space, whichever splits the first lines most consistently."""
    best, score = "\t", -1.0
    for sep in ("\t", ",", " "):
        counts = [len(_split(line.split(":")[0], sep)) for line in lines if line.strip()]
        if not counts:
            continue
        multi = sum(count > 1 for count in counts) / len(counts)
        if multi > score:
            best, score = sep, multi
    return best


def profile(path, sep=None, kind=None, maxLines=None):
    """Profile a database file.

    Parameters
    ----------
    path : str or pathlib.Path
        The database file.
    sep : str, optional
        The separator of the items; detected from the first lines when not given.
    kind : str, optional
        The kind of database, when the user knows it (transactional, temporal, utility, fuzzy, uncertain,
        temporalUtility, temporalFuzzy, temporalUncertain); otherwise it is inferred.
    maxLines : int, optional
        Read only the first ``maxLines`` lines (the profile then says ``truncated``).

    Returns
    -------
    dict
        The profile; see the module documentation.

    Raises
    ------
    ProfileError
        If the file does not exist or is empty.
    """
    path = Path(path)
    if not path.is_file():
        raise ProfileError(f"the database {str(path)!r} does not exist")
    with open(path, errors="replace") as file:
        head = [line.rstrip("\n") for _, line in zip(range(200), file)]
    if not any(line.strip() for line in head):
        raise ProfileError(f"the database {str(path)!r} is empty")
    sep = sep or detectSeparator(head)

    colons = Counter(line.count(":") for line in head if line.strip())
    shape = {0: "plain", 1: "valued", 2: "utility"}.get(colons.most_common(1)[0][0], "unknown")

    counts = Counter()
    lengths = []
    timestamps = []
    problems = Counter()
    examples = {}
    allIntegers = True
    valuesInUnit = True
    lines = 0
    truncated = False
    with open(path, errors="replace") as file:
        for number, raw in enumerate(file, 1):
            if maxLines and number > maxLines:
                truncated = True
                break
            line = raw.rstrip("\n").rstrip("\r")
            lines += 1
            if not line.strip():
                problems["blank lines"] += 1
                continue
            parts = line.split(":")
            if (shape == "utility" and len(parts) != 3) or (shape == "valued" and len(parts) != 2):
                problems["malformed lines"] += 1
                examples.setdefault("malformed lines", number)
                continue
            tokens = _split(parts[0], sep)
            if shape == "valued":
                values = _split(parts[1], sep)
                if not all(_NUMBER.match(value) for value in values):
                    problems["non-numeric values"] += 1
                    examples.setdefault("non-numeric values", number)
                elif any(not 0 <= float(value) <= 1 for value in values):
                    valuesInUnit = False
            allIntegers = allIntegers and all(_INTEGER.match(token) for token in tokens)
            timestamps.append(int(tokens[0]) if tokens and _INTEGER.match(tokens[0]) else None)
            lengths.append(tokens)
    if not lengths:
        raise ProfileError(f"the database {str(path)!r} has no transactions")

    firstIsTime = all(ts is not None for ts in timestamps)
    increasing = firstIsTime and all(a <= b for a, b in zip(timestamps, timestamps[1:]))
    inferred = False
    if kind is None:
        temporal = firstIsTime and increasing and len(timestamps) > 1
        # integer items could also increase by chance; a first column that never decreases and is distinct in at least
        # half the lines is taken as timestamps, otherwise the kind is reported as ambiguous
        distinctFirst = len(set(timestamps)) if firstIsTime else 0
        ambiguous = temporal and allIntegers and distinctFirst < 0.5 * len(timestamps)
        inferred = temporal and allIntegers and not ambiguous
        base = {"plain": "transactional", "utility": "utility",
                "valued": "fuzzy or uncertain" if valuesInUnit else "unknown"}.get(shape, "unknown")
        if temporal:
            kind = {"transactional": "temporal", "utility": "temporalUtility",
                    "fuzzy or uncertain": "temporal fuzzy or uncertain"}.get(base, "unknown")
        else:
            kind = base
        if ambiguous:
            kind = "transactional or temporal" if base == "transactional" else kind + " (timestamps uncertain)"
    temporal = kind.startswith("temporal") or kind in ("transactional or temporal",)
    if kind.startswith("temporal") and firstIsTime:
        items = [tokens[1:] for tokens in lengths]
    else:
        items = lengths
        timestamps = None

    sizes = []
    for transaction in items:
        if not transaction:
            problems["empty transactions"] += 1
        unique = set(transaction)
        if len(unique) < len(transaction):
            problems["transactions with repeated items"] += 1
        counts.update(unique)
        sizes.append(len(unique))
    n, d = len(items), len(counts)
    average = sum(sizes) / n
    supports = sorted(counts.values(), reverse=True)

    def quantile(q):
        return supports[min(len(supports) - 1, int(q * (len(supports) - 1)))] if supports else 0

    result = {
        "file": str(path), "bytes": path.stat().st_size, "sha256": sha256(path), "separator": sep, "kind": kind,
        "shape": shape, "lines": lines, "truncated": truncated,
        "transactions": n, "items": d, "minLength": min(sizes), "averageLength": round(average, 4),
        "maxLength": max(sizes), "density": round(average / d, 6) if d else 0.0,
        "sparsity": round(1 - average / d, 6) if d else 1.0,
        "itemSupport": {"max": supports[0] if supports else 0, "q10": quantile(0.1), "q25": quantile(0.25),
                        "median": quantile(0.5), "q75": quantile(0.75), "min": supports[-1] if supports else 0},
        "topItems": counts.most_common(10),
        "problems": dict(problems), "problemExamples": examples,
        # transactions x average length x about 100 bytes per item in Python lists and dictionaries
        "estimatedMemoryMB": math.ceil(n * max(average, 1) * 100 / 2 ** 20) + 50,
    }
    if timestamps:
        gaps = [b - a for a, b in zip(timestamps, timestamps[1:])]
        result["temporal"] = {
            "first": timestamps[0], "last": timestamps[-1], "distinct": len(set(timestamps)),
            "duplicates": len(timestamps) - len(set(timestamps)),
            "outOfOrder": sum(gap < 0 for gap in gaps), "meanGap": round(sum(gaps) / len(gaps), 4) if gaps else 0,
            "maxGap": max(gaps) if gaps else 0}
        if result["temporal"]["outOfOrder"]:
            result["problems"]["timestamps out of order"] = result["temporal"]["outOfOrder"]
        if inferred:
            result["note"] = ("every token is an integer; the first column is taken as timestamps because it never "
                              "decreases and its values are distinct in at least half the lines")
    elif temporal is False and firstIsTime and not increasing and allIntegers:
        result["note"] = "every token is an integer; the first column is not a timestamp because it decreases"
    return result


def sample(path, folder, fractions, profileOf, seed=7):
    """Write samples of the database for trial runs and return ``{fraction: path}``.

    A temporal database is sampled by a prefix of its transactions, which keeps the gaps between timestamps and so the
    meaning of periodicity thresholds; any other database by a random subset of its lines with a fixed seed.
    """
    import random

    with open(path, errors="replace") as file:
        lines = [line for line in file if line.strip()]
    temporal = "temporal" in profileOf["kind"] and "temporal" in profileOf
    samples = {}
    for fraction in fractions:
        size = max(1, int(round(len(lines) * fraction)))
        if temporal:
            chosen = lines[:size]
        else:
            indices = sorted(random.Random(seed).sample(range(len(lines)), size))
            chosen = [lines[index] for index in indices]
        target = Path(folder) / f"sample-{fraction:g}.txt"
        target.write_text("".join(line if line.endswith("\n") else line + "\n" for line in chosen))
        samples[fraction] = str(target)
    return samples
