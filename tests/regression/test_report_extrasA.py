"""Regression tests for the entries of the bug report on PAMI.extras (statistics, converters, fuzzy files, MIS values)."""

import importlib
import os
import random
import subprocess
import sys

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

MATRIX_CLASSES = [
    ("dbStats.TransactionalDatabase", "TransactionalDatabase", False),
    ("dbStats.GeoreferencedTransactionalDatabase", "GeoreferencedTransactionalDatabase", False),
    ("dbStats.UncertainTransactionalDatabase", "UncertainTransactionalDatabase", False),
    ("stats.TransactionalDatabase", "TransactionalDatabase", False),
    ("dbStats.SequentialDatabase", "SequentialDatabase", False),
    ("dbStats.seqentialDatabase", "sequentialDatabase", False),
    ("dbStats.TemporalDatabase", "TemporalDatabase", True),
    ("dbStats.GeoreferencedTemporalDatabase", "GeoreferencedTemporalDatabase", True),
    ("dbStats.UncertainTemporalDatabase", "UncertainTemporalDatabase", True),
    ("stats.temporalDatabase", "temporalDatabase", True),
]


def _class(module, name):
    return getattr(importlib.import_module("PAMI.extras." + module), name)


@pytest.fixture(autouse=True)
def _inTmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def plots(monkeypatch):
    """Record the arguments of every graph; the graphs are still drawn, so that wrong arguments fail."""
    module = importlib.import_module("PAMI.extras.graph.plotLineGraphFromDictionary")
    original, calls = module.plotLineGraphFromDictionary, []

    def record(data, end=100, start=0, title='', xlabel='', ylabel='', **options):
        calls.append((dict(data), title, xlabel, ylabel))
        return original(data, end, start, title, xlabel, ylabel, **options)

    monkeypatch.setattr(module, "plotLineGraphFromDictionary", record)
    return calls


def _write(name, text):
    with open(name, "w") as f:
        f.write(text)
    return name


def _read(name):
    with open(name) as f:
        return f.read()


@pytest.mark.parametrize("module,name,temporal", MATRIX_CLASSES)
def test_density_does_not_build_the_matrix(module, name, temporal, monkeypatch):
    rng = random.Random(1)
    rows = [rng.sample("abcdefgh", rng.randint(1, 6)) for _ in range(30)]
    _write("db.txt", "".join("\t".join(([str(k)] if temporal else []) + row) + "\n"
                             for k, row in enumerate(rows, start=1)))
    cls = _class(module, name)
    stats = cls("db.txt")
    stats.run()
    items = {item for row in rows for item in row}
    density = sum(item in row for row in rows for item in items) / (len(rows) * len(items))
    monkeypatch.setattr(cls, "convertDataIntoMatrix", lambda self: pytest.fail("the full matrix was built"))
    assert stats.getDensity() == pytest.approx(density)
    assert stats.getSparsity() == pytest.approx(1 - density)


@pytest.mark.parametrize("module,name,temporal", MATRIX_CLASSES)
def test_sparsity_with_repeated_items(module, name, temporal):
    lines = ["a\t-1\ta\t-1\ta\t-1\t-2", "b\t-1\t-2"] if "eq" in module else ["a\ta\ta", "b"]
    _write("db.txt", "".join((f"{k}\t" if temporal else "") + line + "\n" for k, line in enumerate(lines, start=1)))
    stats = _class(module, name)("db.txt")
    stats.run()
    assert stats.getSparsity() == 0.5
    assert stats.getDensity() == 0.5


@pytest.mark.parametrize("module,name", [row[:2] for row in MATRIX_CLASSES[:4]])
@pytest.mark.parametrize("column", ["Transactions", "Patterns"])
def test_data_frame_with_additional_columns(module, name, column):
    df = pd.DataFrame({"ts": [5, 6], "tid": [1, 2], "note": ["xy", "z"], column: [["a"], ["a", "b"]]})
    stats = _class(module, name)(df)
    stats.run()
    assert stats.database == {1: ["a"], 2: ["a", "b"]}
    assert stats.lengthList == [1, 2]


ITEM_LABELS = ("Item frequencies", "Item rank", "Frequency (number of transactions)")


@pytest.mark.parametrize("module,name,line,expected,labels", [
    ("dbStats.GeoreferencedTransactionalDatabase", "GeoreferencedTransactionalDatabase", "a\tb\na\n", {"a": 2, "b": 1},
     ITEM_LABELS),
    ("stats.TransactionalDatabase", "TransactionalDatabase", "a\tb\na\n", {"a": 2, "b": 1}, ITEM_LABELS),
    ("dbStats.MultipleTimeSeriesFuzzyDatabaseStats", "MultipleTimeSeriesFuzzyDatabaseStats",
     "1\t2:a\tb:0.5\t0.25\n", {"(1,a)": 0.5, "(2,b)": 0.25},
     ("Fuzzy item frequencies", "Fuzzy item rank", "Fuzzy frequency (sum of the memberships)")),
])
def test_plot_graphs_before_print_stats(module, name, line, expected, labels, plots):
    stats = _class(module, name)(_write("db.txt", line))
    stats.run()
    stats.plotGraphs()
    assert plots[0] == (expected, *labels)


def test_misspelt_sequential_plot_graphs(plots):
    stats = _class("dbStats.seqentialDatabase", "sequentialDatabase")(_write("s.txt", "a\t-1\tb\t-2\na\t-2\n"))
    stats.run()
    stats.plotGraphs()
    assert plots == [({1: 1, 2: 1}, "Item frequency distribution",
                      "Item frequency (upper bound of the range)", "Number of items"),
                     ({1: 1, 2: 1}, "Sequence length distribution", "Sequence length (number of items)",
                      "Number of sequences")]


def test_stats_sequential_plot_labels_and_input_type(plots):
    cls = _class("stats.sequentialDatabase", "sequentialDatabase")
    stats = cls(_write("s.txt", "a b -1 a -2\n"))
    stats.run()
    stats.plotGraphs()
    assert plots == [({"a": 2, "b": 1}, "Item frequencies", "Item rank", "Frequency (number of occurrences)"),
                     ({2: 1}, "Sequence length distribution", "Sequence length (number of itemsets)",
                      "Number of sequences"),
                     ({1: 1, 2: 1}, "Subsequence length distribution", "Subsequence length (number of items)",
                      "Number of subsequences")]
    with pytest.raises(ValueError):
        cls(pd.DataFrame({"tid": [1], "Transactions": [["a"]]})).run()


def test_misspelt_sequential_main():
    _write("s.txt", "a\t-1\tb\t-2\n")
    result = subprocess.run([sys.executable, "-m", "PAMI.extras.dbStats.seqentialDatabase", "s.txt"],
                            env={**os.environ, "MPLBACKEND": "Agg"}, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name,line,expected", [
    ("transactionalToFuzzy", "a\tb:1\t20\n", "a.L\tb.H:1\t1\n"),
    ("temporalToFuzzy", "3\ta\tb:1\t20\n", "3\ta.L\tb.H:1\t1\n"),
    ("utilityToFuzzy", "a\tb:21:1\t20\n", "a.L\tb.H:1\t1\n"),
])
def test_last_fuzzy_region_uses_its_own_label(name, line, expected):
    # H is registered before M, so that the last registered label is not the label of the last region
    _write("r.txt", "0\t2\tL\tL\n2\t6\tL\tH\n6\t10\tH\tM\n10\t50\tH\tH\n")
    _write("db.txt", line)
    _class("fuzzyTransformation." + name, name)("db.txt", "r.txt", "o.txt").startConvert()
    assert _read("o.txt") == expected


def test_multiple_time_series_last_region_uses_its_own_label():
    _write("r.txt", "0 2 low low\n2 6 low High\n6 10 high Middle\n10 50 high high\n")
    _write("m.txt", "1\t2:a\tb:1\t20\n")
    _class("convertMultiTSIntoFuzzy", "convertMultipleTSIntoFuzzy")("m.txt", "r.txt").save("o.txt")
    assert _read("o.txt") == "1\t2:a.Low\tb.High:1\t1\n"


def test_dense_utility_skips_rows_without_values():
    df = pd.DataFrame({"a": [1, None, 3], "b": [2, None, None]})
    _class("convert.denseDF2DB", "denseDF2DB")(df).convert2UtilityDatabase("o.txt")
    assert _read("o.txt") == "a\tb:3:1\t2\na:3:3\n"          # whole numbers, which the utility miners read


@pytest.mark.parametrize("name,arguments", [("usingBeta", (0.5, 1)), ("usingSD", (1, "\t"))])
def test_mis_data_frame_without_transactions(name, arguments):
    mis = _class("calculateMISValues." + name, name)(pd.DataFrame({"items": [["a"], ["b"]]}), *arguments)
    with pytest.raises(ValueError, match="Transactions"):
        mis.calculateMIS()


def test_geodesic_save_before_create_raises():
    pytest.importorskip("geopy")
    neighbours = _class("neighbours.FindNeighboursUsingGeodesic", "FindNeighboursUsingGeodesic")(
        _write("p.txt", "1\tPoint(0 0)\n"), 10)
    with pytest.raises(ValueError):
        neighbours.save("n.txt")
    neighbours.create()
    neighbours.save("n.txt")
    assert _read("n.txt") == ""
