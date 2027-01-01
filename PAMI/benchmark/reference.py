"""Reference (brute-force, depth-first) miners used to validate PAMI's results on samples of the databases.

Definitions (those of the PAMI documentation and of the original papers of the algorithms)
  support      sup(X) = number of transactions (lines) that contain every item of X; lines with the same timestamp
               are distinct transactions, as in PAMI
  periodicity  per(X) = max(ts_1 - 0, ts_2 - ts_1, ..., ts_n - ts_{n-1}, ts_max - ts_n), where ts_1 <= ... <= ts_n
               are the timestamps of the transactions containing X (a repeated timestamp gives a period of 0) and
               ts_max is the largest timestamp of the database
  spatial      every two items of X are neighbours (neighbourhood file)
  fuzzy        only the label of a cell with the largest total membership is kept (k = 1); the fuzzy support of X is the sum,
               over the transactions containing X, of the minimum membership of its items; fuzzy periodicity uses the
               timestamps of those transactions
"""
from collections import defaultdict


def read_crisp_lines(lines, temporal):
    db = []
    for n, line in enumerate(lines, 1):
        f = [x for x in line.rstrip("\n").split("\t") if x]
        ts = int(f[0]) if temporal else n
        db.append((ts, f[1:] if temporal else f))
    return db


def read_fuzzy_lines(lines, temporal):
    db = []
    for n, line in enumerate(lines, 1):
        names, values = line.rstrip("\n").split(":")
        names = [x for x in names.split("\t") if x]
        values = [float(x) for x in values.split("\t") if x]
        ts = int(names[0]) if temporal else n
        if temporal:
            names = names[1:]
        db.append((ts, dict(zip(names, values))))
    return db


def read_crisp(path, temporal):
    with open(path, encoding='utf-8-sig') as f:
        return read_crisp_lines(f, temporal)


def read_fuzzy(path, temporal):
    with open(path, encoding='utf-8-sig') as f:
        return read_fuzzy_lines(f, temporal)


def read_neighbours(path):
    nb = {}
    for line in open(path, encoding='utf-8-sig'):
        f = [x for x in line.rstrip("\n").split("\t") if x]
        if f:
            nb[f[0]] = set(f[1:])
    return nb


def base(item):
    return item.rsplit(".", 1)[0] if ")." in item else item


def periodicity(tss, ts_max):
    if not tss:
        return ts_max
    s = sorted(tss)
    p = s[0]
    for a, b in zip(s, s[1:]):
        p = max(p, b - a)
    return max(p, ts_max - s[-1])


def mine(db, min_sup, max_per=None, nb=None, fuzzy=False, labels="best"):
    """Return {frozenset(items): (support, periodicity or None)}.

    For a fuzzy database, labels="best" keeps only the label of every cell with the largest total membership (the
    fuzzy frequent model of FFI-Miner), whereas labels="all" keeps every label and allows at most one label of a cell
    in a pattern (the multiple fuzzy frequent model of MFFI-Miner)."""
    ts_max = max(ts for ts, _ in db)
    stamps = [ts for ts, _ in db]                 # line index -> timestamp
    tid = defaultdict(dict)                       # item -> {line index: membership}
    for n, (ts, t) in enumerate(db):
        for i in t:
            tid[i][n] = t[i] if fuzzy else 1.0
    if fuzzy and labels == "best":                 # k = 1: keep the label with the largest total membership
        best = {}
        for i, d in tid.items():
            b, s = base(i), sum(d.values())
            if b not in best or s > best[b][1]:
                best[b] = (i, s)
        keep = {i for i, _ in best.values()}
        tid = {i: d for i, d in tid.items() if i in keep}

    def ok(d):
        sup = sum(d.values())
        if sup < min_sup - 1e-9:
            return None
        per = periodicity([stamps[n] for n in d], ts_max) if max_per is not None else None
        if per is not None and per > max_per:
            return None
        return sup, per

    single = {}
    for i, d in tid.items():
        r = ok(d)
        if r:
            single[i] = r
    items = sorted(single)
    out = {}

    def adj(a, b):
        return nb is None or base(b) in nb.get(base(a), ())

    def dfs(prefix, d, cands):
        for k, i in enumerate(cands):
            nd = {n: min(m, tid[i][n]) for n, m in d.items() if n in tid[i]} if prefix else dict(tid[i])
            r = ok(nd)
            if not r:
                continue
            pat = prefix + (i,)
            out[frozenset(pat)] = r
            nxt = [j for j in cands[k + 1:] if all(adj(j, p) and base(j) != base(p) for p in pat)]
            if nxt:
                dfs(pat, nd, nxt)

    dfs((), {}, items)
    return out


def mine_case(files, params, form, periodic=False, spatial=False, labels="best"):
    """Mine the files of a benchmark case ({"database": path, "neighbours": path}) with the case parameters; returns
    {tuple(sorted items): [support] or [support, periodicity]}, the format of the expected results."""
    temporal = form.endswith("te")
    fuzzy = form.startswith("f")
    db = (read_fuzzy if fuzzy else read_crisp)(files["database"], temporal)
    nb = read_neighbours(files["neighbours"]) if spatial else None
    out = mine(db, params["minSup"], params.get("maxPer") if periodic else None, nb, fuzzy, labels)
    return {tuple(sorted(p)): ([s, per] if periodic else [s]) for p, (s, per) in out.items()}


def multiple_fuzzy_frequent(files, params):
    """Reference of the multiple fuzzy frequent pattern type (MFFI-Miner), for PAMI/benchmark/register.py --reference."""
    return mine_case(files, params, "ftr", labels="all")
