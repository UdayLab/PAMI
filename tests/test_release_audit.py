"""Regression tests for the errors that the audit of all mining algorithms before the release found."""

import contextlib
import io
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pandas as pd
import pytest

from PAMI._thresholds import argumentNumber, exactProportion
from PAMI.agent import _definitions, _execute

ROOT = Path(__file__).resolve().parents[1]


def _mined(miner):
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    return miner.getPatterns()


def _sets(patterns):
    return {frozenset(key.split("\t") if isinstance(key, str) else key) for key in patterns}


def _write(path, *lines):
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return str(path)


def _command(module, *arguments):
    environment = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-m", module, *map(str, arguments)], capture_output=True, text=True,
                          stdin=subprocess.DEVNULL, env=environment, timeout=300)


# ---- a proportion computed as i / size stands for the support i --------------------------------------------------------

def test_exact_proportion():
    assert Fraction(repr(7 / 30)) * 30 > 7                         # the reason for the function
    assert all(exactProportion(i / size, size) == i for size in range(1, 80) for i in range(1, size + 1))
    assert exactProportion(0.25, 10) == Fraction(5, 2) and exactProportion("0.25", 10) == Fraction(5, 2)


def test_the_constructor_keeps_a_ratio():
    # a helper of the command line must not replace the function that reads the thresholds of every constructor
    from PAMI.correlatedPattern.basic.CoMine import CoMine
    frame = pd.DataFrame({"Transactions": [["a"], ["a", "b", "c"], ["b", "c"]]})
    assert _sets(_mined(CoMine(frame, 1, 5 / 9))) == {frozenset("a"), frozenset("b"), frozenset("c"), frozenset("bc")}


def test_VBFTMine_itemSup_of_seven_thirtieths(tmp_path):
    from PAMI.uncertainFaultTolerantFrequentPattern.VBFTMine import VBFTMine
    path = _write(tmp_path / "db.txt", *["a\tb"] * 7, *["a"] * 23)
    count = _mined(VBFTMine(path, 1, 7, 2, 1))
    assert frozenset("ab") in _sets(count)
    assert _mined(VBFTMine(path, 1, 7 / 30, 2, 1)) == count


def test_WFIM_threshold_of_seven_thirtieths():
    from PAMI.weightedFrequentPattern.basic.WFIM import _exactThreshold
    assert _exactThreshold(7 / 30, 30) == 7 and _exactThreshold("0.1", 30) == 3 and _exactThreshold(4, 30) == 4


def test_ADFPGrowth_minSup_of_seven_thirtieths():
    pytest.importorskip("pyspark")
    from PAMI.frequentPattern.pyspark.ADFPGrowth import ADFPGrowth
    miner = ADFPGrowth("unused.txt", 7 / 30, 1)
    miner._dbSize = 30
    assert miner._convert(7 / 30) == 7 and miner._convert("0.1") == 3 and miner._convert(0.11) == 4


# ---- input files -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["BinaryApriori", "BinaryECLAT", "BinaryFPGrowth"])
def test_binary_matrix_with_a_long_separator(name, tmp_path):
    module = __import__("PAMI.frequentPattern.binary." + name, fromlist=[name])
    rows = ["a||b||c", "1||1||0", "1||0||1", "1||1||0"]
    long = _mined(getattr(module, name)(_write(tmp_path / "long.txt", *rows), 2, "||"))
    tab = _mined(getattr(module, name)(_write(tmp_path / "tab.txt", *[r.replace("||", "\t") for r in rows]), 2))
    assert long == tab and _sets(long) == {frozenset("a"), frozenset("b"), frozenset("ab")}


def test_SHUIM_names_the_missing_section(tmp_path):
    from PAMI.highUtilitySpatialPattern.basic.SHUIM import SHUIM
    database = _write(tmp_path / "db.txt", "a\tb:5:2\t3")
    neighbours = _write(tmp_path / "nb.txt", "a\tb", "b\ta")
    with pytest.raises(ValueError, match="pmus"):
        _mined(SHUIM(database, neighbours, 1))


def test_PositionMining_input_types(tmp_path):
    from PAMI.contiguousFrequentPattern.basic.PositionMining import PositionMining
    path = Path(_write(tmp_path / "db.csv", "Id,Sequence", "1,ACA", "2,CA"))
    assert _mined(PositionMining(2, path)) == _mined(PositionMining(2, str(path))) == {"A": 3, "C": 2, "CA": 2}
    with pytest.raises(TypeError, match="iFile must be"):
        _mined(PositionMining(2, pd.DataFrame({"Id": [1], "Sequence": ["ACA"]})))


def test_Muse_names_the_line_of_a_label_that_is_no_number(tmp_path):
    from PAMI.uncertainGraphMining.muse.muse import Muse
    for number_, lines in ((2, ["t # 0", "v 0 A", "v 1 1", "e 0 1 1 0.5"]),
                           (4, ["t # 0", "v 0 1", "v 1 1", "e 0 1 x 0.5"])):
        with pytest.raises(ValueError, match=f"line {number_}: the ids and labels must be integers"):
            Muse(_write(tmp_path / "g.txt", *lines)).mine(0.5)


@pytest.mark.parametrize("name", ["highUtilityPattern.basic.HMiner", "highUtilitySpatialPattern.basic.HDSHUIM"])
def test_items_2_and_02_of_equal_weight(name, tmp_path):
    # the two items had the same key in the order of the items, so that the pattern of both was lost
    path = _write(tmp_path / "db.txt", "02\t2:4:3\t1", "2\t02:3:1\t2")
    neighbours = _write(tmp_path / "nb.txt", "2\t02", "02\t2")
    miner = getattr(__import__("PAMI." + name, fromlist=["x"]), name.rsplit(".", 1)[1])
    arguments = (path, neighbours, 5) if "Spatial" in name else (path, 5)
    assert _sets(_mined(miner(*arguments))) == {frozenset(["02"]), frozenset(["2", "02"])}


# ---- the command line --------------------------------------------------------------------------------------------------

def test_command_line_of_a_binary_miner(tmp_path):
    # in python -m, the module is called __main__: the 0/1 matrix was checked as a list of items, and rejected
    path = _write(tmp_path / "db.txt", "a\tb\tc", "1\t1\t0", "1\t0\t1")
    run = _command("PAMI.frequentPattern.binary.BinaryApriori", path, tmp_path / "out.txt", 2)
    assert run.returncode == 0, run.stderr
    assert (tmp_path / "out.txt").read_text().split() == ["a:2"]


def test_command_line_of_FuzzyCMine_with_equal_memberships(tmp_path):
    path = _write(tmp_path / "db.txt", "a.L|b.M|c.H:1.0|0.5|0.5", "a.L|b.M|c.H:0.5|1.0|1.0")
    run = _command("PAMI.coveragePattern.basic.FuzzyCMine", path, tmp_path / "out.txt", 0.1, 0.5, 0.5, "|")
    assert run.returncode == 0, run.stderr


def test_command_line_accepts_a_fractional_minUtil(tmp_path):
    path = _write(tmp_path / "db.txt", "a\tb:5:2\t3", "a:2:2")
    run = _command("PAMI.highUtilityPattern.basic.EFIM", path, tmp_path / "out.txt", 3.5)
    assert run.returncode == 0, run.stderr
    assert [line.split(":")[0].split() for line in (tmp_path / "out.txt").read_text().splitlines()] in (
        [["a"], ["a", "b"]], [["a", "b"], ["a"]], [["a"], ["b", "a"]], [["b", "a"], ["a"]])
    assert isinstance(argumentNumber("4"), int) and argumentNumber("4") == 4 and argumentNumber("3.5") == 3.5


# ---- the checker of PAMI.agent -----------------------------------------------------------------------------------------

def _reader(database, split="\t"):
    """The functions of the child process that read the patterns of a miner."""
    import ast
    import json
    code = _execute._CHILD
    tree = ast.parse(code)
    wanted = [node for node in tree.body
              if isinstance(node, ast.FunctionDef) and node.name in ("items", "words", "points", "inDatabase")
              or isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("POINT", "NUMBER", "known")]
    space = {"re": re, "json": json, "ast": ast, "spec": {"database": str(database), "split": split, "form": "set"}}
    exec(compile(ast.Module(wanted, []), "child", "exec"), space)
    return space


def test_the_reader_keeps_the_region_of_a_point(tmp_path):
    read = _reader(_write(tmp_path / "db.txt", "Point(0 1)\tPoint(2 3):1\t2"))["items"]
    assert read("Point(0 1).Low\tPoint(2 3).High") == ["Point(0 1).Low", "Point(2 3).High"]
    assert read("Point(0 1) Point(2 3)") == ["Point(0 1)", "Point(2 3)"]


def test_the_reader_keeps_items_with_spaces(tmp_path):
    read = _reader(_write(tmp_path / "db.txt", "whole milk(0.5)\tbread(0.7)"))["items"]
    assert read("bread whole milk") == ["bread", "whole milk"]
    assert read("whole milk.L\tbread.H") == ["bread.H", "whole milk.L"]


def test_a_ratio_equal_to_a_threshold_of_two_thirds():
    # as maxOR = 2 / 3, whose decimal number 0.6666666666666666 is below the ratio
    for value, kept in ((Fraction(1, 3), True), (Fraction(2, 3), True), (Fraction(3, 4), False)):
        verdict = _definitions.Verdict()
        verdict.atMost(value, 2 / 3)
        assert verdict.ok is kept


def test_a_leverage_of_zero_up_to_rounding_is_a_border_case():
    verdict = _definitions.Verdict()
    verdict.atLeast(-1e-17, 0)
    assert verdict.ok and verdict.border
    verdict.atLeast(-0.01, 0)
    assert not verdict.ok


def _validated(algorithm, database, parameters, folder):
    """The status of the check of the agent for a run of an algorithm."""
    from PAMI.agent import _validate, registry

    def noRun(*arguments):
        raise AssertionError("a small database is compared with the result itself")
    run = _execute.run(algorithm, database, parameters, folder / "out.jsonl", "\t", 120, 4096)
    assert run["status"] == "ok" and run["patterns"], run
    return _validate.validate(registry()[algorithm], run, Path(database), parameters, folder, noRun, sep="\t")["status"]


def test_the_checker_reads_a_maxPer_given_as_a_string(tmp_path):
    # TypeError in the choice of the region of an item
    path = _write(tmp_path / "db.txt", *[f"{t}\ta.L\tb.M:{0.5 + t / 20}\t0.8" for t in range(1, 9)])
    algorithm = "PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPMiner.FPPFPMiner"
    assert _validated(algorithm, path, {"minSup": 1, "maxPer": "4", "minPS": 1}, tmp_path) == "validated"


def test_the_checker_multiplies_a_proportional_minWS_by_the_size(tmp_path):
    path = _write(tmp_path / "db.txt", *["a\tb:5\t3"] * 6, *["b\tc:1\t1"] * 4)
    neighbours = _write(tmp_path / "nb.txt", "a\tb", "b\ta\tc", "c\tb")
    algorithm = "PAMI.weightedFrequentNeighbourhoodPattern.basic.SWFPGrowth.SWFPGrowth"
    assert _validated(algorithm, path, {"nFile": neighbours, "minWS": 0.5}, tmp_path) == "validated"


def test_the_checker_breaks_ties_of_coverage_as_FuzzyCMine(tmp_path):
    # the memberships of a.Low add up to 0.3 + 0.6 = 0.8999999999999999 and those of d.High to 0.9: a tie, in which the
    # item that occurs first is ranked first
    path = _write(tmp_path / "db.txt", "a.Low\td.Low\tf.Middle:0.3\t0.9\t0.5",
                  "d.High\ta.Low\ta.Middle\tf.Low\td.Low:0.9\t0.6\t1.0\t0.1\t0.3",
                  "d.Low\td.Middle\ta.High:0.7\t0.5\t0.2")
    algorithm = "PAMI.coveragePattern.basic.FuzzyCMine.FuzzyCMine"
    assert _validated(algorithm, path, {"minRF": 0.2, "minCS": 0.1, "maxOR": 5 / 7}, tmp_path) == "validated"
