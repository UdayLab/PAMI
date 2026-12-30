"""Faults found by the review of December 2026 in the converters, statistics and neighbour finders."""
import importlib

import pandas as pd
import pytest

from PAMI.extras.calculateMISValues.usingBeta import usingBeta
from PAMI.extras.convert.denseDF2DB import denseDF2DB
from PAMI.extras.convert.DF2DB import DF2DB
from PAMI.extras.convert.sparseDF2DB import sparseDF2DB
from PAMI.extras.dbStats.FuzzyDatabase import FuzzyDatabase
from PAMI.extras.dbStats.GeoreferencedTransactionalDatabase import GeoreferencedTransactionalDatabase
from PAMI.extras.dbStats.TransactionalDatabase import TransactionalDatabase
from PAMI.extras.dbStats.UncertainTransactionalDatabase import UncertainTransactionalDatabase
from PAMI.extras.dbStats.UtilityDatabase import UtilityDatabase
from PAMI.extras.neighbours.FindNeighboursUsingEuclidean import FindNeighboursUsingEuclidean
from PAMI.extras.stats.sequentialDatabase import sequentialDatabase
from PAMI.extras.stats.TransactionalDatabase import TransactionalDatabase as OtherTransactionalDatabase
from PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth import FCPGrowth
from PAMI.highUtilityPattern.basic.EFIM import EFIM

NAN = float("nan")


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def read(name):
    with open(name) as f:
        return f.read()


def write(name, text):
    with open(name, "w") as f:
        f.write(text)
    return name


@pytest.mark.parametrize("converter", [DF2DB, denseDF2DB])
def test_missing_cells_and_repeated_labels(converter):
    frame = pd.DataFrame([[5, 1, 2], [3, NAN, 7]], columns=["a", "b", "c"], index=[0, 0])
    converter(frame).convert2UtilityDatabase("u.txt")
    assert read("u.txt") == "a\tb\tc:8:5\t1\t2\na\tc:10:3\t7\n"
    miner = EFIM("u.txt", 10)
    miner.mine()
    assert len(miner.getPatterns()) == 1                                # a and c, with the utility 17
    converter(frame).convert2TransactionalDatabase("t.txt", "!=", 5)
    assert read("t.txt") == "b\tc\na\tc\n"                               # the missing cell of b is no item
    converter(frame).convert2MultipleTimeSeries("m.txt", ">=", 3, 2)
    assert read("m.txt").startswith("1\t2\t2:a\ta\tc:")


@pytest.mark.parametrize("converter", [DF2DB, denseDF2DB])
def test_unknown_condition_leaves_the_file(converter):
    write("t.txt", "kept")
    for convert in ("convert2TransactionalDatabase", "convert2TemporalDatabase"):
        with pytest.raises(ValueError, match="condition must be one of"):
            getattr(converter(pd.DataFrame({"a": [1]})), convert)("t.txt", "=", 1)
    assert read("t.txt") == "kept"


def test_sparse_frame_with_a_missing_value():
    frame = pd.DataFrame({"tid": [1, 1, 2], "item": ["a", "b", "a"], "value": [5, NAN, 2]})
    sparseDF2DB(frame).convert2UtilityDatabase("u.txt")
    assert read("u.txt") == "a:5:5\na:2:2\n"
    sparseDF2DB(frame).convert2TransactionalDatabase("t.txt", "!=", 2)
    assert read("t.txt") == "a\n"


@pytest.mark.parametrize("finder", ["Euclidean", "Geodesic"])
@pytest.mark.parametrize("stamps", [False, True])
def test_neighbours_with_and_without_time_stamps(finder, stamps):
    lines = ["Point(0 0)\tPoint(0 1)", "Point(0 2)"]
    write("db.txt", "".join((f"{k}\t" if stamps else "") + line + "\n" for k, line in enumerate(lines, 1)))
    found = finder("db.txt", 1.5 if finder is FindNeighboursUsingEuclidean else 150)
    found.create()
    found.save("n.txt")
    neighbours = {line.split("\t")[0]: set(line.split("\t")[1:]) for line in read("n.txt").splitlines()}
    assert neighbours == {"Point(0 0)": {"Point(0 1)"}, "Point(0 1)": {"Point(0 0)", "Point(0 2)"},
                          "Point(0 2)": {"Point(0 1)"}}


def test_exact_product_of_beta():
    if finder == "Geodesic":
        pytest.importorskip("geopy")
    module = importlib.import_module("PAMI.extras.neighbours.FindNeighboursUsing" + finder)
    finder = getattr(module, "FindNeighboursUsing" + finder)
    write("db.txt", "x\n" * 100)
    mis = usingBeta("db.txt", 0.07, 1, "\t")
    mis.calculateMIS()
    mis.save("mis.txt")
    assert read("mis.txt") == "x\t7\n"


@pytest.mark.parametrize("statistics", [TransactionalDatabase, OtherTransactionalDatabase, GeoreferencedTransactionalDatabase,
                                        UncertainTransactionalDatabase])
def test_frames_with_string_transactions(statistics):
    frame = pd.DataFrame({"tid": [1, 2], "Transactions": ["ab\tcd", "ab"]})
    found = statistics(frame, sep="\t")
    found.run()
    assert found.getTotalNumberOfItems() == 2 and found.getDatabaseSize() == 2
    with pytest.raises(ValueError, match="different identifier"):
        statistics(frame.assign(tid=1), sep="\t").run()


def test_run_twice():
    write("u.txt", "a\tb:5:2\t3\na:5:5\n")
    found = UtilityDatabase("u.txt", "\t")
    found.run()
    first = found.getTotalUtility()
    found.run()
    assert first == found.getTotalUtility() == 10
    write("f.txt", "a\tb:0.2\t0.3\n")
    fuzzy = FuzzyDatabase("f.txt", "\t")
    fuzzy.run()
    once = fuzzy.getTotalUtility()
    fuzzy.run()
    assert once == fuzzy.getTotalUtility()


def test_minus_one_inside_an_item():
    write("s.txt", "a -10 -1 b-1 -1 -2\n")
    found = sequentialDatabase("s.txt", " ")
    found.run()
    assert found.database == {1: [["-10", "a"], ["b-1"]]}


def test_empty_fuzzy_transaction():
    write("f.txt", "a.L\tb.L:0.5\t0.5\n:\na.L\tb.L:0.5\t0.5\n")
    miner = FCPGrowth("f.txt", 1, 0.5)
    miner.mine()
    assert len(miner.getPatterns()) == 3
