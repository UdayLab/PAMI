"""Regression tests of the review of the miners and extras: the forms of an input, repeated items, layouts of files."""

import importlib
import json
import pathlib

import pandas as pd
import pytest

from PAMI.agent import _definitions, _execute, _validate, registry


def _mine(name, *arguments):
    module, className = name.rsplit(".", 1)
    miner = getattr(importlib.import_module(f"PAMI.{module}"), className)(*arguments)
    miner.mine()
    return miner


def _patterns(name, *arguments):
    """{items: value or first measure} of a run; the items as a frozenset of str."""
    found = {}
    for key, value in _mine(name, *arguments).getPatterns().items():
        items = key.strip().split("\t") if isinstance(key, str) else key
        assert all(isinstance(item, str) for item in items)
        found[frozenset(items)] = float(value[0] if isinstance(value, (list, tuple)) else value)
    return found


def _sets(**values):
    return {frozenset(items): value for items, value in values.items()}


@pytest.fixture
def write(tmp_path):
    def write(name, *lines):
        path = tmp_path / name
        path.write_text("".join(line + "\n" for line in lines))
        return path
    return write


# ---- a path

@pytest.mark.parametrize("name, arguments", [
    ("periodicFrequentPattern.basic.PFPGrowth.PFPGrowth", (2, 2)),
    ("partialPeriodicPattern.basic.PPPGrowth.PPPGrowth", (1, 2)),
    ("periodicFrequentPattern.basic.PFECLAT.PFECLAT", (2, 2))])
def test_path_is_read_as_its_name(write, name, arguments):
    path = write("t.txt", "1\ta\tb", "2\ta\tb", "3\ta")
    assert isinstance(path, pathlib.Path)
    assert _patterns(name, path, *arguments) == _patterns(name, str(path), *arguments) != {}


def test_path_of_neighbours(write):
    database, near = write("t.txt", "a\tb", "a\tb"), write("n.txt", "a\tb", "b\ta")
    name = "georeferencedFrequentPattern.basic.FSPGrowth.FSPGrowth"
    assert _patterns(name, database, near, 2) == _sets(a=2, b=2, ab=2)


@pytest.mark.parametrize("module", ["dbStats.TransactionalDatabase", "stats.TransactionalDatabase"])
def test_statistics_of_a_path_count_transactions(write, module):
    className = module.rsplit(".", 1)[1]
    stats = getattr(importlib.import_module(f"PAMI.extras.{module}"), className)(write("t.txt", "a\ta\tb", "a"))
    stats.run()
    assert stats.getSortedListOfItemFrequencies() == {"a": 2, "b": 1}


# ---- items that are not str

FRAME = pd.DataFrame({"TS": [1, 2, 3], "Transactions": [[1, 2], [1, 2], [2]]})
NEAR = pd.DataFrame({"items": [1, 2], "Neighbours": [[2], [1]]})


@pytest.mark.parametrize("asFrame", [False, True])
@pytest.mark.parametrize("name, arguments", [
    ("geoReferencedPeriodicFrequentPattern.basic.GPFPMiner.GPFPMiner", (2, 2)),
    ("georeferencedFrequentPattern.basic.SpatialECLAT.SpatialECLAT", (2,)),
    ("georeferencedPartialPeriodicPattern.basic.STEclat.STEclat", (1, 2))])
def test_int_items_and_their_neighbours(write, name, arguments, asFrame):
    near = NEAR if asFrame else write("n.txt", "1\t2", "2\t1")
    assert frozenset("12") in _patterns(name, FRAME, near, *arguments)
    assert FRAME["Transactions"].tolist() == [[1, 2], [1, 2], [2]]                    # the frame of the user is kept


@pytest.mark.parametrize("name", ["CFPGrowth", "CFPGrowthPlus", "MSECLAT"])
def test_int_items_and_their_minimum_supports(name, tmp_path):
    miner = f"multipleMinimumSupportBasedFrequentPattern.basic.{name}.{name}"
    supports = pd.DataFrame({"items": [1, 2], "MIS": [2, 2]})
    assert _patterns(miner, FRAME[["Transactions"]], supports) == _sets(**{"1": 2, "2": 3, "12": 2})
    _mine(miner, FRAME[["Transactions"]], supports).save(tmp_path / "out.txt")


# ---- items that are repeated in a transaction

@pytest.mark.parametrize("name", ["CoMine", "CoMinePlus"])
def test_repeated_items_count_once(write, name):
    name = f"correlatedPattern.basic.{name}.{name}"
    assert _patterns(name, write("r.txt", "a\ta\tb", "a\tb\tb", "a"), 1, 0.1) == _sets(a=3, b=2, ab=2)


@pytest.mark.parametrize("name", ["CMine", "CPPG"])
def test_repeated_items_in_coverage_patterns(write, name):
    database = write("r.txt", "a\ta\tb", "a\tb\tb", "a")
    found = _patterns(f"coveragePattern.basic.{name}.{name}", database, 1, 1, 0.9)
    assert found[frozenset("a")] == 3 and found[frozenset("b")] == 2


@pytest.mark.parametrize("asFrame", [False, True])
@pytest.mark.parametrize("name, arguments", [
    ("highUtilityPattern.basic.EFIM.EFIM", (1,)), ("highUtilityPattern.basic.HMiner.HMiner", (1,)),
    ("highUtilityPattern.basic.UPGrowth.UPGrowth", (1,)),
    ("relativeHighUtilityPattern.basic.RHUIM.RHUIM", (1, 0.1)),
    ("highUtilityFrequentPattern.basic.HUFIM.HUFIM", (1, 1))])
def test_utilities_of_a_repeated_item_are_added(write, name, arguments, asFrame):
    database = write("u.txt", "1\t1\t2:9:3\t3\t3", "1\t2:5:2\t3")
    if asFrame:
        database = pd.DataFrame({"Transactions": [[1, 1, 2], [1, 2]], "UtilitySum": [9, 5],
                                 "Utilities": [[3, 3, 3], [2, 3]]})
    assert _patterns(name, database, *arguments) == _sets(**{"1": 8, "2": 6, "12": 14})


def test_minimum_supports_count_transactions(write, tmp_path):
    from PAMI.extras.calculateMISValues.usingBeta import usingBeta
    calculation = usingBeta(write("r.txt", "a\ta\ta\tb", "a"), 1, 1, "\t")
    calculation.calculateMIS()
    assert dict(calculation.getMISDataFrame().values.tolist())["a"] == 2


# ---- layouts of files

def test_detections_become_an_uncertain_database_that_the_miners_read(tmp_path):
    from PAMI.extras.imageProcessing.imagery2Databases import createDatabase
    database = createDatabase([[("car", 0.9), ("dog", 0.7)], [("car", 0.8)]], 0.1)
    database.saveAsUncertainTransactionalDB(str(tmp_path / "u.txt"), "\t")
    found = _patterns("uncertainFrequentPattern.basic.PUFGrowth.PUFGrowth", tmp_path / "u.txt", 0.5)
    assert found[frozenset(["car"])] == pytest.approx(1.7)


def test_number_of_probabilities_must_be_that_of_the_items(write):
    with pytest.raises(ValueError, match="2 items but 1 probabilities"):
        _mine("uncertainFrequentPattern.basic.PUFGrowth.PUFGrowth", write("u.txt", "car\tdog:1:0.9\t0.7"), 0.5)


def test_header_of_a_matrix_keeps_names_with_spaces(write):
    from PAMI.frequentPattern.binary._bitsets import readTransactions
    assert readTransactions(write("b.txt", "ice cream\tbeer", "1\t1", "1\t0")) == \
        ([["ice cream", "beer"], ["ice cream"]], ["ice cream", "beer"])
    with pytest.raises(ValueError, match="the header names 3 items"):
        readTransactions(write("c.txt", "ice cream beer", "1\t1"))


def test_transaction_without_a_fuzzy_item(write):
    crisp = write("f.txt", "a.L\tb.H:0.5\t0.6", ":", "a.L:0.5")
    assert _patterns("fuzzyFrequentPattern.basic.FFIMiner.FFIMiner", crisp, 1) == {frozenset(["a.L"]): 1.0}
    timed = write("t.txt", "1\ta.L\tb.H:0.5\t0.6", "2\t:", "3\ta.L:0.5")
    assert _patterns("fuzzyPeriodicFrequentPattern.basic.FPFPMiner.FPFPMiner", timed, 1, 3) == {frozenset(["a.L"]): 1.0}


def test_generated_sequences_are_read_by_the_miners(tmp_path):
    import numpy
    from PAMI.extras.syntheticDataGenerator.SequentialDatabase import SequentialDatabase
    numpy.random.seed(0)
    generator = SequentialDatabase(30, 5, 2, 3)
    generator.create()
    generator.save(str(tmp_path / "s.txt"))
    tokens = {token for line in open(tmp_path / "s.txt") for token in line.split()}
    assert tokens == {"-1", "1", "2", "3", "4", "5"}


def test_dense_data_frame_with_repeated_labels(tmp_path):
    from PAMI.extras.convert.denseDF2DB import denseDF2DB
    denseDF2DB(pd.DataFrame({"a": [1, 0], "b": [1, 1]}, index=[7, 7])).convert2TransactionalDatabase(
        str(tmp_path / "d.txt"), ">=", 1)
    assert (tmp_path / "d.txt").read_text() == "a\tb\nb\n"


# ---- the validation by the agent accepts these results

@pytest.mark.parametrize("name, lines, near, parameters, sep", [
    ("FSPGrowth", ["3.1\t3.2", "3.1\t3.2", "3.1"], ["3.1\t3.2", "3.2\t3.1"], {"minSup": 1}, "\t"),
    ("GPFPMiner", ["1\tPoint(139.7 35.6)\tPoint(139.8 35.7)", "2\tPoint(139.7 35.6)\tPoint(139.8 35.7)"],
     ["Point(139.7 35.6)\tPoint(139.8 35.7)", "Point(139.8 35.7)\tPoint(139.7 35.6)"], {"minSup": 1, "maxPer": 5},
     "\t"),
    ("LPPGrowth", ["1\ta", "2\ta", "3\ta", "9\tb", "10\ta"], None, {"maxPer": 2, "maxSoPer": 1, "minDur": 1}, "\t"),
    ("FPPFPMiner", ["1\ta.L:0.9", "2\ta.L:0.9", "3\ta.L:0.9"], None, {"minSup": 1, "maxPer": 2, "minPS": 1.0}, "\t"),
    ("FCPGrowth", ["a:6:6", "a:6:6"], None, {"minSup": 1, "minAllConf": 0.1}, "\t"),
    ("SPAM", ["a,-1,b", "a,-1,b"], None, {"minSup": 1}, ","),
    ("VBFTMine", ["a\tb", "", "a\tb"], None, {"minSup": 1.0, "itemSup": 0.5, "minLength": 1, "faultTolerance": 0},
     "\t")])
def test_definitions_accept_correct_results(write, tmp_path, name, lines, near, parameters, sep):
    entry = next(e for e in registry().values() if e["name"] == name and e["backend"] == "cpu")
    if near:
        parameters = {**parameters, "nFile": str(write("near.txt", *near))}
    database = write("db.txt", *lines)
    result = _execute.run(entry["id"], database, parameters, tmp_path / "p.jsonl", sep, 60, 4096)
    assert result["status"] == "ok", result
    with open(result["output"]) as file:
        assert [json.loads(line) for line in file]
    header, records = _definitions.read(entry, database, sep)
    assert records
    outcome = _validate.validate(entry, result, database, parameters, tmp_path, None, sep=sep)
    assert outcome["status"] == "validated", outcome


@pytest.mark.parametrize("name, lines, arguments", [
    ("HDSHUIM", ["1\t2:5:2\t3", "1\t2:5:2\t3"], (1,)), ("SHUIM", ["1\t2:5:2\t3:5\t5", "1\t2:5:2\t3:5\t5"], (1,))])
def test_neighbours_in_a_data_frame(write, name, lines, arguments):
    found = _patterns(f"highUtilitySpatialPattern.basic.{name}.{name}", write("u.txt", *lines), NEAR, *arguments)
    assert found == _sets(**{"1": 4, "2": 6, "12": 10})


def test_weights_are_required(write):
    frame = pd.DataFrame({"Transactions": [["a", "b"]]})
    with pytest.raises(ValueError, match="without the column 'Weights'"):
        _mine("weightedFrequentNeighbourhoodPattern.basic.SWFPGrowth.SWFPGrowth", frame, write("n.txt", "a\tb"), 1)
