"""Regression tests of the bug report of 2026-12-25 for the temporal families of PAMI (second check).

A pattern is a set of items, so an item that is repeated within a transaction counts once. The report found the
violation in GPFgrowth; the miners below had the same defect and returned inflated measures and patterns such as
{a, a}. The report also found that TSPIN fails for a proportional k; kPFPMiner had the same defect.
"""

import contextlib
import importlib
import io
import itertools
import os
import sys

import pandas as pd
import pytest

# timestamp 4 is absent
ROWS = [(1, "ab"), (2, "acb"), (3, "ca"), (5, "bad"), (6, "acb"), (9, "cb"), (11, "a")]
LAST = 11

PERIODIC = ["basic.PFPGrowth", "basic.PFPGrowthPlus", "basic.PSGrowth", "basic.PFECLAT", "basic.PFPMC"]
PARTIAL = ["partialPeriodicPattern.basic.PPPGrowth", "partialPeriodicPattern.basic.PPP_ECLAT",
           "partialPeriodicPattern.basic.GThreePGrowth", "partialPeriodicPatternInMultipleTimeSeries.PPGrowth"]


def _class(path, name=None):
    return getattr(importlib.import_module("PAMI." + path), name or path.rsplit(".", 1)[1])


def _frame(rows):
    return pd.DataFrame({"TS": [t for t, _ in rows], "Transactions": [list(i) for _, i in rows]})


def _mine(miner):
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    patterns = {}
    for key, value in miner.getPatterns().items():
        items = key.split()
        assert len(items) == len(set(items)), f"the pattern {key!r} repeats an item"
        patterns[frozenset(items)] = value
    return patterns


def _timestamps():
    """The timestamps of the transactions that contain each pattern, by enumeration."""
    items = sorted({i for _, t in ROWS for i in t})
    for size in range(1, len(items) + 1):
        for pattern in itertools.combinations(items, size):
            stamps = [ts for ts, t in ROWS if set(pattern) <= set(t)]
            if stamps:
                yield frozenset(pattern), stamps


def _periodicFrequent(minSup, maxPer):
    measures = {p: [len(ts), max(b - a for a, b in zip([0] + ts, ts + [LAST]))] for p, ts in _timestamps()}
    return {p: v for p, v in measures.items() if v[0] >= minSup and v[1] <= maxPer}


def _partialPeriodic(minPS, maxPer):
    measures = {p: sum(b - a <= maxPer for a, b in zip(ts, ts[1:])) for p, ts in _timestamps()}
    return {p: v for p, v in measures.items() if v >= minPS}


def _maximal(patterns):
    return {p: v for p, v in patterns.items() if not any(p < q for q in patterns)}


@pytest.mark.parametrize("name", PERIODIC)
def test_periodicFrequent_every_pattern(name):
    got = _mine(_class("periodicFrequentPattern." + name)(_frame(ROWS), 3, 5))
    assert {p: list(v[:2]) for p, v in got.items()} == _periodicFrequent(3, 5)


def test_MaxPFGrowth_every_pattern():
    miner = _class("periodicFrequentPattern.maximal.MaxPFGrowth")(_frame(ROWS), 3, 5)
    assert _mine(miner) == _maximal(_periodicFrequent(3, 5))


def test_TopkPFPGrowth_every_pattern():
    miner = _class("periodicFrequentPattern.topk.TopkPFP.TopkPFP", "TopkPFPGrowth")(_frame(ROWS), 100, 5)
    assert _mine(miner)[frozenset("a")] == _periodicFrequent(1, 5)[frozenset("a")] == [6, 5]


@pytest.mark.parametrize("path", PARTIAL)
def test_partialPeriodic_every_pattern(path):
    extra = (0,) if path.endswith("GThreePGrowth") else ()
    got = _mine(_class(path)(_frame(ROWS), 2, 3, *extra))
    assert {p: v[0] if extra else v for p, v in got.items()} == _partialPeriodic(2, 3)


def test_Max3PGrowth_every_pattern():
    miner = _class("partialPeriodicPattern.maximal.Max3PGrowth")(_frame(ROWS), 2, 3)
    assert _mine(miner) == _maximal(_partialPeriodic(2, 3))


@pytest.mark.parametrize("k", [0.4, "0.4"])
def test_kPFPMiner_proportional_k(k):
    """0.4 * 7 transactions = 2.8, rounded down to 2 patterns; the float raised TypeError as a slice index."""
    kPFPMiner = _class("periodicFrequentPattern.topk.kPFPMiner.kPFPMiner")
    got = _mine(kPFPMiner(_frame(ROWS), k))
    assert len(got) == 2 and got == _mine(kPFPMiner(_frame(ROWS), 2))


@pytest.mark.parametrize("path", ["periodicFrequentPattern.pyspark.parallelPFPGrowth",
                                  "periodicFrequentPattern.basic.parallelPFPGrowth",
                                  "partialPeriodicPattern.pyspark.parallel3PGrowth"])
def test_spark_every_pattern(realPyspark, tmp_path, monkeypatch, path):
    monkeypatch.setenv("PYSPARK_PYTHON", sys.executable)
    number = {"a": "1", "b": "2", "c": "3", "d": "4"}                 # the periodic-frequent miners read int items
    file = os.path.join(tmp_path, "db.txt")
    with open(file, "w") as writer:
        writer.writelines("\t".join([str(ts), *(number[i] for i in t)]) + "\n" for ts, t in ROWS)
    periodic = path.endswith("parallelPFPGrowth")
    got = _mine(_class(path)(file, *((3, 5) if periodic else (2, 3)), 2))
    expected = _periodicFrequent(3, 5) if periodic else _partialPeriodic(2, 3)
    support = {p: v[0] if isinstance(v, (list, tuple)) else v for p, v in got.items()}
    assert support == {frozenset(number[i] for i in p): v[0] if periodic else v for p, v in expected.items()}


def test_GPPF_DFS_order_of_the_patterns_does_not_depend_on_the_hash_seed(tmp_path):
    """The items of a transaction were read from a set, whose order changes from one process to the next."""
    import os
    import subprocess
    import sys

    (tmp_path / "db.txt").write_text("1\tmilk\tbread\tjam\n2\tbread\tmilk\tjam\tegg\n3\tegg\tjam\tmilk\tbread\n")
    code = ("from PAMI.partialPeriodicFrequentPattern.basic.GPPF_DFS import GPPF_DFS\n"
            f"m = GPPF_DFS({str(tmp_path / 'db.txt')!r}, 2, 2, 0.1); m.mine(); print('@', list(m.getPatterns()))")
    runs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env=dict(os.environ, PYTHONHASHSEED=str(seed))).stdout.split("@")[1] for seed in range(5)}
    assert len(runs) == 1, runs
