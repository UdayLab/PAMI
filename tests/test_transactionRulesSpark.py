"""The two rules of PAMI._transactionRules for the miners that run on Spark: they are checked without a temporary copy, which
the computers of a cluster could not read."""
import contextlib
import importlib
import io
import os
import shutil
import sys

import pandas as pd
import pytest

import PAMI
from PAMI import _transactionRules as rules

MINERS = {
    "frequentPattern.pyspark.parallelFPGrowth.parallelFPGrowth": (0.5,),
    "frequentPattern.pyspark.parallelECLAT.parallelECLAT": (0.5,),
    "frequentPattern.pyspark.ADFPGrowth.ADFPGrowth": (0.5,),
    "frequentPattern.pyspark.parallelApriori.parallelApriori": (0.5, 2),
    "periodicFrequentPattern.pyspark.parallelPFPGrowth.parallelPFPGrowth": (0.5, 3, 2),
    "periodicFrequentPattern.basic.parallelPFPGrowth.parallelPFPGrowth": (0.5, 3, 2),
    "partialPeriodicPattern.pyspark.parallel3PGrowth.parallel3PGrowth": (0.25, 3, 2)}


def minerOf(name, database):
    pytest.importorskip("pyspark")
    if shutil.which("java") is None:
        pytest.skip("could not import 'pyspark' with a Java")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    module, className = ("PAMI." + name).rsplit(".", 1)
    return getattr(importlib.import_module(module), className)(database, *MINERS[name])


def supports(miner):
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    return {frozenset(key if isinstance(key, tuple) else key.split("\t")) - {""}: value
            for key, value in miner.getPatterns().items()}


@pytest.mark.parametrize("name", MINERS)
def testEmptyTransactionsAreSkippedOnSpark(tmp_path, name):
    temporal = "eriodic" in name
    lines = ["1\t2", "1\t2", "1", "2\t3"]
    plain = [f"{k}\t{line}" for k, line in enumerate(lines, start=1)] if temporal else lines
    holes = [plain[0], "", *plain[1:], "9" if temporal else "  ", "", "", ""]
    for file, content in (("plain.txt", plain), ("holes.txt", holes)):
        (tmp_path / file).write_text("\n".join(content) + "\n")
    expected = supports(minerOf(name, str(tmp_path / "plain.txt")))
    assert frozenset({"1", "2"}) in expected and len(expected) == 3
    with pytest.warns(PAMI.EmptyTransactionWarning, match="5 empty transactions"):
        assert supports(minerOf(name, str(tmp_path / "holes.txt"))) == expected


@pytest.mark.parametrize("name", MINERS)
def testARepeatedItemIsAnErrorOnSpark(tmp_path, name):
    (tmp_path / "d.txt").write_text("1\t2\n7\t2\t3\t2\n")
    with pytest.raises(PAMI.RepeatedItemError, match="line 2, item '2'"):
        minerOf(name, str(tmp_path / "d.txt")).mine()


def testTablesOfSparkMiners(tmp_path):
    def check(source):
        rules.checkOnly(source, "\t", "items", False, "parallelFPGrowth")

    check(pd.DataFrame({"tid": [3, 3], "item": ["3", "4"]}))              # one row per item is no repetition
    twice = pd.DataFrame({"Transactions": [["a", "b"], ["a", "a"]]})
    with pytest.raises(PAMI.RepeatedItemError, match="row 2"):
        check(twice)
    pytest.importorskip("pyarrow")
    twice.to_parquet(tmp_path / "d.parquet")
    with pytest.raises(PAMI.RepeatedItemError, match="row 2"):
        check(str(tmp_path / "d.parquet"))
