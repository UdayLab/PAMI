"""Data profiling: the kind of a database, its statistics and its problems, computed in one pass over the file.

The profile is the feature vector F(D) of the database that the other agents use: the number of transactions n, the
number of distinct items d, the minimum, average and maximum transaction length, the density (average length / d), the
temporal features (timestamps, gaps, order) and the data-quality problems (empty transactions, items repeated in a
transaction, timestamps out of order, malformed lines). It also holds the item supports at a few quantiles, from which
the Parameter Advisor starts its threshold search.

A transaction without items, such as a blank line or a line that holds only a timestamp, is not a transaction for PAMI's
miners, and the profile does not count it either. It reports the number of blank lines (``blankLines``) and a note
(``blankLinesNote``).

The kind of a database is inferred from its lines, PAMI's file formats being

- transactional: ``item<sep>item<sep>...``;
- temporal: ``timestamp<sep>item<sep>item...``;
- utility: ``items:total utility:utilities``;
- fuzzy or uncertain: ``items:values``, with values in [0, 1]; the two cannot be told apart from the file, so the
  profile reports both and the user's request decides;
- with a timestamp first, the temporal forms of the last three;
- graph: gSpan's format, ``t # <id>`` followed by ``v <vertex> <label>`` and ``e <vertex> <vertex> <label> ...``
  lines; a transaction is then a graph, so that the profile counts graphs and not lines.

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
    """The separator of the file: tab, comma or space.

    A space also occurs inside the names of items, such as ``whole milk``, whereas a tab does not and a comma seldom does.
    The first of tab, comma and space that divides at least half as many lines as any other one is therefore taken.
    """
    shares = {}
    lines = [line.split(":")[0] for line in lines if line.strip()]
    for sep in ("\t", ",", " "):
        shares[sep] = sum(len(_split(line, sep)) > 1 for line in lines) / max(1, len(lines))
    best = max(shares.values())
    return next(sep for sep, share in shares.items() if share >= best / 2) if best else "\t"


def withTimestamps(kind):
    """Whether the first field of a line of this kind is surely a timestamp."""
    return kind.startswith("temporal") and "uncertain)" not in kind


def readsNoTimestamps(entry, kind):
    """Whether an algorithm would take the timestamps of a database of this kind for items."""
    from PAMI import _transactionRules

    return withTimestamps(kind) and entry["database"] in ("transactional", "utility", "fuzzy", "uncertain", "geo") \
        and entry["family"] not in _transactionRules.TEMPORAL and _transactionRules._LAYOUTS.get(entry["family"]) in ("items", "sections")


def withoutTimestamps(source, target, sep):
    """Write a temporal database without its first column, for an algorithm that reads only items."""
    with open(source, encoding="utf-8-sig") as lines, open(target, "w", encoding="utf-8") as file:
        for line in lines:
            _, found, rest = line.rstrip("\r\n").lstrip().partition(sep)
            if found and rest.split(":")[0].replace(sep, " ").strip():     # a timestamp without items is no transaction
                file.write(rest + "\n")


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
        temporalUtility, temporalFuzzy, temporalUncertain, or graph for a file in the format of gSpan); otherwise
        it is inferred.
    maxLines : int, optional
        Read only the first ``maxLines`` lines (the profile then says ``truncated``).

    Returns
    -------
    dict
        The profile; see the module documentation.

    Raises
    ------
    ProfileError
        If the file does not exist or is empty, or, for kind graph, holds no graph.
    """
    if isDataFrame(path):
        raise ProfileError("a DataFrame is profiled through PAMIAgent.run, which writes it to the experiment folder "
                           "first, or after writeDataFrame(frame, path)")
    try:
        path = Path(path)
    except TypeError:
        raise ProfileError(f"the database must be a file name, not a {type(path).__name__}") from None
    if not path.is_file():
        raise ProfileError(f"the database {str(path)!r} does not exist")
    with open(path, encoding="utf-8-sig", errors="replace") as file:
        head = [line.rstrip("\n") for _, line in zip(range(200), file)]
    if not any(line.strip() for line in head):
        raise ProfileError(f"the database {str(path)!r} is empty")
    if kind == "graph" or (kind is None and isGraphFormat(head)):
        return _graphProfile(path, maxLines)
    sep = sep or detectSeparator(head)

    colons = Counter(line.count(":") for line in head if line.strip())
    shape = {0: "plain", 1: "valued", 2: "utility"}.get(colons.most_common(1)[0][0], "unknown")
    if kind in ("transactional", "temporal"):
        shape = "plain"                                                # a name such as DVD: Alien may hold a colon

    counts = Counter()
    lengths = []
    timestamps = []
    problems = Counter()
    examples = {}
    known = {}                                                         # one object for all occurrences of an item
    valuesInUnit = True
    lines = blank = 0
    truncated = False
    with open(path, encoding="utf-8-sig", errors="replace") as file:
        for number, raw in enumerate(file, 1):
            if maxLines and number > maxLines:
                truncated = True
                break
            line = raw.rstrip("\n").rstrip("\r")
            lines += 1
            if not line.strip():
                blank += 1
                continue
            parts = [line] if shape == "plain" and kind else line.split(":")
            if (shape == "utility" and len(parts) != 3) or (shape == "valued" and len(parts) != 2):
                problems["malformed lines"] += 1
                examples.setdefault("malformed lines", number)
                continue
            tokens = [known.setdefault(token, token) for token in _split(parts[0], sep)]
            if shape == "valued":
                values = _split(parts[1], sep)
                if not all(_NUMBER.match(value) for value in values):
                    problems["non-numeric values"] += 1
                    examples.setdefault("non-numeric values", number)
                elif any(not 0 <= float(value) <= 1 for value in values):
                    valuesInUnit = False
            timestamps.append(int(tokens[0]) if tokens and _INTEGER.match(tokens[0]) else None)
            lengths.append(tokens)
    if not lengths:
        raise ProfileError(f"the database {str(path)!r} has no transactions")
    allIntegers = all(map(_INTEGER.match, known))
    if blank:
        problems["blank lines"] = blank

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
        if not all(items) and any(items):                              # lines that hold only a timestamp
            blank += sum(not tokens for tokens in items)
            timestamps = [stamp for stamp, tokens in zip(timestamps, items) if tokens]
            items = [tokens for tokens in items if tokens]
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
    result["blankLines"] = blank
    if blank:
        result["blankLinesNote"] = _blankNote(blank)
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


def isGraphFormat(lines):
    """True if ``lines`` are in the graph format of PAMI's graph miners (gSpan's format): the first non-blank line
    starts a graph with ``t``, and every non-blank line starts with ``t`` (a graph), ``v`` (a vertex) or ``e`` (an
    edge)."""
    first = [line.split()[0] for line in lines if line.strip()]
    return bool(first) and first[0] == "t" and all(token in ("t", "v", "e") for token in first)


def _graphBlocks(lines):
    """The lines of a graph database split into graphs: the lines before the first ``t`` line, and the list of the
    graphs, each the list of its lines from its ``t`` line to the line before the next one."""
    header, graphs = [], []
    for line in lines:
        if line.split()[:1] == ["t"]:
            graphs.append([line])
        elif graphs:
            graphs[-1].append(line)
        else:
            header.append(line)
    return header, graphs


def _graphProfile(path, maxLines=None):
    """The profile of a graph database, in which a transaction is a graph: the ``transactions`` are the graphs that
    have at least one vertex (a ``t`` line without vertices, such as gSpan's closing ``t # -1``, is not a graph), the
    ``items`` the distinct vertex labels, the length of a graph its number of edges, and the item supports the
    numbers of graphs that contain a vertex of each label."""
    lines, truncated = [], False
    with open(path, encoding="utf-8-sig", errors="replace") as file:
        for number, raw in enumerate(file, 1):
            if maxLines and number > maxLines:
                truncated = True
                break
            lines.append(raw.rstrip("\n").rstrip("\r"))
    header, blocks = _graphBlocks([line for line in lines if line.strip()])
    problems, examples = Counter(), {}
    if header:
        problems["lines before the first graph"] = len(header)
    labels, edgeLabels, sizes, vertexCounts = Counter(), set(), [], []
    for block in blocks:
        vertices = [line.split() for line in block[1:] if line.split()[0] == "v"]
        edges = [line.split() for line in block[1:] if line.split()[0] == "e"]
        if not vertices:
            continue
        labels.update({tokens[2] for tokens in vertices if len(tokens) > 2})
        edgeLabels.update(tokens[3] for tokens in edges if len(tokens) > 3)
        sizes.append(len(edges))
        vertexCounts.append(len(vertices))
    if not sizes:
        raise ProfileError(f"the database {str(path)!r} has no graphs")
    n, d = len(sizes), len(labels)
    average = sum(sizes) / n
    supports = sorted(labels.values(), reverse=True)

    def quantile(q):
        return supports[min(len(supports) - 1, int(q * (len(supports) - 1)))] if supports else 0

    blank = sum(not line.strip() for line in lines)
    result = {
        "file": str(path), "bytes": path.stat().st_size, "sha256": sha256(path), "separator": " ", "kind": "graph",
        "shape": "graph", "lines": len(lines), "truncated": truncated,
        "transactions": n, "items": d, "minLength": min(sizes), "averageLength": round(average, 4),
        "maxLength": max(sizes), "density": round(average / d, 6) if d else 0.0,
        "sparsity": round(1 - average / d, 6) if d else 1.0,
        "itemSupport": {"max": supports[0] if supports else 0, "q10": quantile(0.1), "q25": quantile(0.25),
                        "median": quantile(0.5), "q75": quantile(0.75), "min": supports[-1] if supports else 0},
        "topItems": labels.most_common(10),
        "graph": {"graphs": n, "vertices": sum(vertexCounts), "edges": sum(sizes),
                  "averageVertices": round(sum(vertexCounts) / n, 4), "vertexLabels": d,
                  "edgeLabels": len(edgeLabels)},
        "problems": dict(problems), "problemExamples": examples,
        # vertices and edges x about 200 bytes per object in Python
        "estimatedMemoryMB": math.ceil((sum(vertexCounts) + sum(sizes)) * 200 / 2 ** 20) + 50,
        "blankLines": blank,
        "note": "a graph database: a transaction is a graph, its length the number of its edges and an item a "
                "vertex label",
    }
    return result


def isDataFrame(database):
    """True if ``database`` is a pandas DataFrame (pandas is imported only if it is already loaded)."""
    import sys

    pandas = sys.modules.get("pandas")
    return pandas is not None and isinstance(database, pandas.DataFrame)


def describeDataFrame(frame):
    """A short description of a DataFrame for the ledger: its shape and its columns, not its content."""
    return {"type": "pandas.DataFrame", "rows": int(frame.shape[0]), "columns": [str(c) for c in frame.columns]}


def writeDataFrame(frame, path, sep="\t"):
    """Write a DataFrame as a database file in PAMI's text format, with the conversion that the miners apply to a
    DataFrame (:func:`PAMI._databaseIO.openDatabase`): a column ``TS`` (or ``ts``, ``timestamp``) is put in front of
    the items, the column ``Transactions`` may hold lists of items or strings of items joined by ``sep``, and every
    other column becomes one section of the line, separated by ``:``; returns ``path``.

    Raises
    ------
    ValueError
        If the DataFrame has no rows.
    """
    from PAMI import _databaseIO

    if frame.empty:
        raise ValueError("the DataFrame has no rows")
    with _databaseIO.openDatabase(frame, sep) as lines, open(path, "w", encoding="utf-8") as file:
        for line in lines:
            file.write(line)
    return path


def _blankNote(blank):
    return f"{blank} transactions without items, such as blank lines, are not counted, since the miners skip them"


def sample(path, folder, fractions, profileOf, seed=7):
    """Write samples of the database for trial runs and return ``{fraction: path}``.

    A temporal database is sampled by a prefix of its transactions, which keeps the gaps between timestamps and so the
    meaning of periodicity thresholds, and a graph database (profile kind ``graph``) by a random subset of its graphs,
    each with all its lines, since a random subset of lines would separate edges from their vertices; any other
    database is sampled by a random subset of its lines with a fixed seed.
    """
    import random

    with open(path, encoding="utf-8-sig", errors="replace") as file:
        lines = [line for line in file if line.strip()]
    if profileOf.get("kind") == "graph":
        return _sampleGraphs(lines, folder, fractions, seed)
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
        target.write_text("".join(line if line.endswith("\n") else line + "\n" for line in chosen), encoding="utf-8")
        samples[fraction] = str(target)
    return samples


def _sampleGraphs(lines, folder, fractions, seed):
    """The samples of a graph database: random subsets of its graphs, each graph with all its lines, in the order of
    the file; a closing ``t`` line without vertices (gSpan's ``t # -1``) and the lines before the first graph are kept
    in every sample."""
    import random

    header, blocks = _graphBlocks(lines)
    closing = []
    while blocks and not any(line.split()[0] == "v" for line in blocks[-1][1:]):
        closing.insert(0, blocks.pop())
    samples = {}
    for fraction in fractions:
        size = max(1, int(round(len(blocks) * fraction)))
        indices = sorted(random.Random(seed).sample(range(len(blocks)), min(size, len(blocks))))
        chosen = header + [line for index in indices for line in blocks[index]] + [line for block in closing
                                                                                   for line in block]
        target = Path(folder) / f"sample-{fraction:g}.txt"
        target.write_text("".join(line if line.endswith("\n") else line + "\n" for line in chosen), encoding="utf-8")
        samples[fraction] = str(target)
    return samples
