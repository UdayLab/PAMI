"""Faults found by the review of December 2026 in the frequent, correlated and coverage miners, and in shared code."""
import importlib
import json

import pandas as pd
import pytest

from PAMI import _databaseIO
from PAMI._thresholds import proportion
from PAMI.AssociationRules.basic.confidence import confidence
from PAMI.AssociationRules.basic.leverage import leverage
from PAMI.AssociationRules.basic.lift import lift
from PAMI.contiguousFrequentPattern.basic.PositionMining import PositionMining
from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
from PAMI.frequentPattern.maximal.GenMax import GenMax
from PAMI.frequentPattern.topk.FAE import FAE

MIS = "multipleMinimumSupportBasedFrequentPattern.basic."


def _mined(miner):
    miner.mine()
    return miner


def _class(module):
    return getattr(importlib.import_module("PAMI." + module), module.rsplit(".", 1)[1])


def _frame(rows):
    return pd.DataFrame({"Transactions": rows})


def _write(path, text, **options):
    path.write_text(text, **options)
    return str(path)


@pytest.mark.parametrize("module, arguments", [
    ("frequentPattern.closed.CHARM", (1,)), ("frequentPattern.maximal.GenMax", (1,)),
    ("frequentPattern.maximal.MaxFPGrowth", (1,)), ("frequentPattern.topk.FAE", (5,)),
    ("correlatedPattern.basic.CoMine", (1, 0.1)), ("relativeFrequentPattern.basic.RSFPGrowth", (1, 0.1)),
    ("faultTolerantFrequentPattern.basic.FTECLAT", (1, 1, 1, 0)), ("coveragePattern.basic.CMine", (1, 1, 1.0)),
    ("periodicFrequentPattern.basic.PFPGrowthPlus", (1, 5))])
@pytest.mark.parametrize("fileFormat", ["json", "xlsx"])
def test_saved_items_keep_their_spaces(tmp_path, module, arguments, fileFormat):
    if fileFormat == "xlsx":
        pytest.importorskip("openpyxl")
    frame = _frame([["whole milk", "bread"], ["whole milk", "bread"], ["whole milk"]])
    if "periodic" in module:
        frame.insert(0, "TS", [1, 2, 3])
    miner = _mined(_class(module)(frame, *arguments))
    path = tmp_path / f"patterns.{fileFormat}"
    miner.save(str(path), fileFormat=fileFormat)
    if fileFormat == "json":
        saved = {frozenset(row["Patterns"]) for row in json.loads(path.read_text(encoding="utf-8"))}
    else:
        saved = {item for row in pd.read_excel(path).astype(str).values.tolist() for item in row}
        assert "whole milk" in saved and "whole" not in saved
        return
    assert saved == {frozenset(i for i in (k if isinstance(k, tuple) else k.split("\t")) if i) for k in miner.getPatterns()}


def test_an_allConf_that_equals_the_threshold():
    rows = [["a", "b"]] * 7 + [["b"]] * 18
    assert len(_mined(_class("correlatedPattern.basic.CoMinePlus")(_frame(rows), 1, 0.28)).getPatterns()) == 3


def test_an_overlap_ratio_that_equals_the_threshold():
    rows = [["a", "b"]] * 29 + [["a"]] * 31 + [["b"]] * 21
    assert len(_mined(_class("coveragePattern.basic.CPPG")(_frame(rows), 0.1, 0.1, 0.58)).getPatterns()) == 3


def test_sequences_are_text(tmp_path):
    zeros = _write(tmp_path / "zeros.csv", "id,seq\n1,001\n2,001\n")
    assert "001" in _mined(PositionMining(2, zeros)).getPatterns()
    missing = _write(tmp_path / "missing.csv", "id,seq\n1,NA\n2,NA\n3,\n")
    assert set(_mined(PositionMining(2, missing)).getPatterns()) == {"N", "A", "NA"}
    with pytest.raises(ValueError, match="two columns"):
        _mined(PositionMining(2, _write(tmp_path / "one.csv", "seq\nACG\n")))


def test_conversion_keeps_colons(tmp_path):
    source = _write(tmp_path / "d.txt", "10:30\tb\n")
    _databaseIO.convertDatabase(source, str(tmp_path / "d.json"))
    assert "10:30" in (tmp_path / "d.json").read_text(encoding="utf-8")


def test_a_proportion_computed_from_a_support():
    assert proportion(15 / 29, 29) == 15.0 and 15 / 29 * 29 > 15
    assert all(proportion(count / size, size) == count for size in range(1, 200) for count in range(1, size + 1))
    assert proportion(0.51, 29) == 0.51 * 29


def test_rules_count_empty_transactions(tmp_path):
    database = _write(tmp_path / "d.txt", "a\tb\na\tb\na\n\nb\n")
    patterns = str(tmp_path / "p.txt")
    _mined(FPGrowth(database, 0.4)).save(patterns)
    for rule in (lift, leverage):
        assert _mined(rule(patterns, 0.1, dbFile=database)).getPatterns() == \
            _mined(rule(patterns, 0.1, dbLen=5)).getPatterns()


def test_byte_order_mark(tmp_path):
    path = _write(tmp_path / "d.csv", "a,b\na,b\n", encoding="utf-8-sig")
    assert len(_mined(FPGrowth(path, 2, ",")).getPatterns()) == 3
    with _databaseIO.openDatabase(path, ",") as lines:
        assert next(lines) == "a,b\n"


def test_ties_do_not_multiply_the_candidates():
    miner = _mined(FAE(_frame([[f"i{n}" for n in range(20)]] * 3), 20))
    assert len(miner.getPatterns()) == 20 and miner.getNumberOfCandidates() < 1000


def test_a_maximal_pattern_of_many_items():
    miner = _mined(GenMax(_frame([[f"i{n}" for n in range(1500)]] * 2), 2))
    assert len(miner.getPatterns()) == 1


@pytest.mark.parametrize("text", ["0.5", "50%"])
def test_ratios_given_as_text(tmp_path, text):
    frame = _frame([["a", "b"], ["a", "b"], ["a"]])
    for name in ("CoMine", "CoMinePlus", "CorrelatedECLAT"):
        assert len(_mined(_class("correlatedPattern.basic." + name)(frame, 1, text)).getPatterns()) == 3
    patterns = _write(tmp_path / "p.txt", "a:3\nb:2\na\tb:2\n")
    assert _mined(confidence(patterns, text)).getPatterns() == _mined(confidence(patterns, 0.5)).getPatterns()
    assert _mined(lift(patterns, "0.5", dbLen=3)).getPatterns() == _mined(lift(patterns, 0.5, dbLen=3)).getPatterns()
    assert _mined(FPGrowth(frame, text)).getPatterns() == _mined(FPGrowth(frame, 0.5)).getPatterns()


@pytest.mark.parametrize("name", ["CFPGrowth", "CFPGrowthPlus", "MSECLAT"])
def test_the_file_of_minimum_supports(tmp_path, name):
    database = _write(tmp_path / "d.txt", "a\tb\na\n")
    assert len(_mined(_class(MIS + name)(database, _write(tmp_path / "m.txt", "a\t1\n\nb\t1\n\n"))).getPatterns()) == 3
    with pytest.raises(ValueError, match="MIS"):
        _mined(_class(MIS + name)(database, _write(tmp_path / "m.txt", "a\t1\nb\n")))


def test_a_list_is_no_database():
    for module, arguments in (("frequentPattern.basic.ECLAT", (1,)), ("periodicFrequentPattern.basic.PFECLAT", (1, 1))):
        with pytest.raises(TypeError, match="DataFrame"):
            _class(module)([["a", "b"]], *arguments)


def test_the_binary_column_whose_name_holds_a_space(tmp_path):
    path = _write(tmp_path / "d.txt", "whole milk\n1\n0\n1\n")
    assert len(_mined(_class("frequentPattern.binary.BinaryECLAT")(path, 1)).getPatterns()) == 1


def test_coverage_of_more_transactions_than_there_are():
    miner = _mined(_class("coveragePattern.basic.CPPG")(_frame([["a", "b"], ["a"]]), 1, 3, 0.5))
    assert miner.getPatterns() == {} == _mined(miner).getPatterns()
    with pytest.raises(ValueError, match="range"):
        _mined(_class("coveragePattern.basic.CPPG")(_frame([["a", "b"], ["a"]]), 0.5, 1.5, 0.5))
