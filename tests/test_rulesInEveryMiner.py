"""The rules of a database in the miners that tests/test_transaction_rules.py does not run: those on a GPU, whose kernels run
on the processor here, and the parallel, utility and geo-referenced miners."""
import contextlib
import importlib
import io
import shutil
import sys
import types
import warnings
from pathlib import Path

import pandas as pd
import pytest

import PAMI
from PAMI import _transactionRules as rules
from PAMI.extras.inputOutputExamples import databases

FUZZY_GEO = {"PAMI.fuzzyGeoreferencedFrequentPattern.basic.FFSPMiner": ("fuzzy", (4,)),
             "PAMI.fuzzyGeoreferencedFrequentPattern.cuda.cuFFSPMiner": ("fuzzy", (4,)),
             "PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner": ("fuzzyTemporal", (4, 30)),
             "PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.cuda.cuFGPFPMiner": ("fuzzyTemporal", (4, 30))}
BIT_VECTORS = ["PAMI.partialPeriodicPattern.cuda.cpucuGPPMiner", "PAMI.partialPeriodicPattern.cuda.gdscuGPPMiner"]
TIMED = ["PAMI.fuzzyPartialPeriodicPatterns.basic.F3PMiner", "PAMI.fuzzyPartialPeriodicPatterns.cuda.cuF3PMiner"]
WHOLE = {"PAMI.highUtilityPattern.basic.EFIM.EFIM": (40,), "PAMI.highUtilityPattern.basic.HMiner.HMiner": (40,),
         "PAMI.highUtilityPattern.basic.UPGrowth.UPGrowth": (40,),
         "PAMI.highUtilityPattern.basic.efimParallel.efimParallel": (40,),
         "PAMI.highUtilityPattern.parallel.efimparallel.efimParallel": (40,),
         "PAMI.highUtilityFrequentPattern.basic.HUFIM.HUFIM": (40, 5),
         "PAMI.highUtilitySpatialPattern.basic.HDSHUIM.HDSHUIM": ("neighbours", 40),
         "PAMI.highUtilitySpatialPattern.basic.SHUIM.SHUIM": ("neighbours", 40),
         "PAMI.highUtilitySpatialPattern.topk.TKSHUIM.TKSHUIM": ("neighbours", 10),
         "PAMI.highUtilityGeoreferencedFrequentPattern.basic.SHUFIM.SHUFIM": ("neighbours", 40, 5),
         "PAMI.relativeHighUtilityPattern.basic.RHUIM.RHUIM": (40, 0.3),
         "PAMI.relativeHighUtilityPattern.parallel.parallelRHUIM.efimParallel": (40, 0.3)}


@pytest.fixture
def load(monkeypatch):
    """A function that loads a miner, on the processor if it is one for a GPU."""
    def loaded(module, name=None):
        if ".cuda." in module:
            if shutil.which("g++") is None:
                pytest.skip("g++ is needed to run the CUDA kernels on the CPU")
            monkeypatch.syspath_prepend(str(Path(__file__).parent))
            shim = importlib.import_module("_cudaShim")
            monkeypatch.setitem(sys.modules, "cupy", shim.fakeCupy())
            monkeypatch.setitem(sys.modules, "cudf", types.ModuleType("cudf"))
            for cached in [m for m in sys.modules if m.startswith("PAMI.") and ".cuda" in m]:
                monkeypatch.delitem(sys.modules, cached)
        elif "efim" in module or "parallelRHUIM" in module:
            pytest.importorskip("joblib")
        return getattr(importlib.import_module(module), name or module.rsplit(".", 1)[1])
    return loaded


def written(folder, kind):
    path = folder / kind
    databases.writeDatabase(kind, str(path))
    return str(path)


def mined(miner):
    """The patterns and the number of warnings about empty transactions."""
    with warnings.catch_warnings(record=True) as given, contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("always")
        miner.mine()
    return miner.getPatterns(), sum(issubclass(w.category, PAMI.EmptyTransactionWarning) for w in given)


@pytest.mark.parametrize("module", FUZZY_GEO)
def testBothItemsMustListEachOther(load, tmp_path, module):
    kind, thresholds = FUZZY_GEO[module]
    database = written(tmp_path, kind)
    rows = [line.split("\t") for line in Path(written(tmp_path, "neighbours")).read_text().splitlines()]

    def patterns(name, removed):
        path = tmp_path / name
        path.write_text("\n".join("\t".join([row[0]] + [x for x in row[1:] if (row[0], x) not in removed])
                                  for row in rows) + "\n")
        return mined(load(module)(database, str(path), *thresholds))[0]
    one, other = {("b", "d"), ("d", "e")}, {("d", "b"), ("e", "d")}
    neither = patterns("neither", one | other)
    assert neither != patterns("all", set())
    assert patterns("one", one) == neither and patterns("other", other) == neither


@pytest.mark.parametrize("module", BIT_VECTORS)
def testRulesOfAMinerThatAlsoReadsBitVectors(load, tmp_path, module):
    miner = load(module)
    database = Path(written(tmp_path, "temporal"))
    lines = database.read_text().splitlines()
    expected, none = mined(miner(str(database), 5, 6))
    changed = tmp_path / "changed.txt"
    changed.write_text("\n".join(["", *lines, "5000"]) + "\n")
    assert expected and not none
    assert mined(miner(str(changed), 5, 6)) == (expected, 1)
    changed.write_text("\n".join([*lines, "5000\ta\tb\ta"]) + "\n")
    with pytest.raises(PAMI.RepeatedItemError, match=f"line {len(lines) + 1}"):
        mined(miner(str(changed), 5, 6))


@pytest.mark.parametrize("module", BIT_VECTORS)
def testBitVectorsAreNotADatabase(load, tmp_path, module):
    path = tmp_path / "vectors.parquet"
    pytest.importorskip("pyarrow")
    pd.DataFrame({"0": [1, 2], "1": [3, 4]}).to_parquet(path)
    assert rules.layoutOf(load(module)(str(path), 5, 6)) == (None, False)


@pytest.mark.parametrize("module", TIMED)
def testALineWithOnlyATimestamp(load, tmp_path, module):
    database = Path(written(tmp_path, "fuzzyTimeSections"))
    expected, none = mined(load(module)(str(database), 4))
    changed = tmp_path / "changed.txt"
    changed.write_text(database.read_text().rstrip("\n") + "\n5000\n")
    assert expected and not none
    assert mined(load(module)(str(changed), 4)) == (expected, 1)


@pytest.mark.parametrize("asFrame", [False, True], ids=["file", "frame"])
@pytest.mark.parametrize("name", WHOLE)
def testAFractionalUtilityIsRefused(load, tmp_path, name, asFrame):
    arguments = [written(tmp_path, x) if x == "neighbours" else x for x in WHOLE[name]]
    lines = Path(written(tmp_path, "utilityBounded")).read_text().splitlines()
    rows = [[part.split("\t") for part in line.split(":")] for line in lines]
    for row in rows:                                             # the same items, with half the utilities
        row[1:] = [[float(x) / 2 for x in part] for part in row[1:]]
    if asFrame:
        database = pd.DataFrame({"Transactions": [r[0] for r in rows], "UtilitySum": [r[1][0] for r in rows],
                                 "Utilities": [r[2] for r in rows], "PMUs": [r[3] for r in rows]})
    else:
        database = tmp_path / "half.txt"
        database.write_text("\n".join(":".join("\t".join(map(str, part)) for part in row) for row in rows) + "\n")
        database = str(database)
    module, cls = name.rsplit(".", 1)
    with pytest.raises(ValueError, match="no whole number"):
        mined(load(module, cls)(database, *arguments))


def testTheKeysOfCPPGKeepItemsWithASpace():
    from PAMI.coveragePattern.basic.CPPG import CPPG
    database = pd.DataFrame({"Transactions": [["whole milk"], ["bread"], ["whole milk"], ["bread"]]})
    miner = CPPG(database, 0.2, 0.8, 0.5)
    patterns, _ = mined(miner)
    assert {frozenset(key.split("\t")) for key in patterns} == {frozenset(["whole milk", "bread"])}


@pytest.mark.parametrize("module, arguments", [
    ("PAMI.partialPeriodicPattern.cuda.cuGPPMiner", (2, 2)), ("PAMI.partialPeriodicPattern.cuda.cpucuGPPMiner", (2, 2)),
    ("PAMI.partialPeriodicPattern.cuda.gdscuGPPMiner", (2, 2)), ("PAMI.periodicFrequentPattern.cuda.cuGPFMiner", (2, 2))])
def testSavedPatternsKeepItemsWithASpace(load, tmp_path, module, arguments):
    database = tmp_path / "database.txt"
    database.write_text("".join(f"{k}\twhole milk\tbread\n" for k in range(1, 6)))
    miner = load(module)(str(database), *arguments)
    patterns, _ = mined(miner)
    assert frozenset(["whole milk", "bread"]) in {frozenset(key.split("\t")) for key in patterns}
    miner.save(str(tmp_path / "patterns.txt"))
    saved = [line.split(":")[0].split("\t") for line in (tmp_path / "patterns.txt").read_text().splitlines()]
    assert {frozenset(item.strip() for item in line) for line in saved} == {
        frozenset(["whole milk"]), frozenset(["bread"]), frozenset(["whole milk", "bread"])}


@pytest.mark.parametrize("module", TIMED)
def testOneTimeHoldsForAllItemsOfALine(load, tmp_path, module):
    def patterns(name, lines):
        path = tmp_path / name
        path.write_text("\n".join(lines) + "\n")
        found = mined(load(module)(str(path), 1))[0]
        return {frozenset(key.split("\t") if isinstance(key, str) else key): round(float(value), 6)
                for key, value in found.items()}
    one = patterns("one", ["2:f\te:0.6\t0.8", "2:f\te:0.7\t0.5", "3:f:1"])
    assert one == patterns("each", ["2\t2:f\te:0.6\t0.8", "2\t2:f\te:0.7\t0.5", "3:f:1"])
    assert one == {frozenset(["(2,f)"]): 1.3, frozenset(["(2,e)"]): 1.3, frozenset(["(2,f)", "(2,e)"]): 1.1,
                   frozenset(["(3,f)"]): 1}
    with pytest.raises(PAMI.RepeatedItemError, match="line 1"):
        patterns("twice", ["2:f\te\tf:0.6\t0.8\t0.4"])
    with pytest.raises(ValueError, match="2 times and 3 items"):
        patterns("wrong", ["2\t3:f\te\tg:0.6\t0.8\t0.4"])


def testTheCertificateOfALineWithOneTime(tmp_path):
    from PAMI.agent import certifyResult
    from PAMI.fuzzyPartialPeriodicPatterns.basic.F3PMiner import F3PMiner
    database = written(tmp_path, "fuzzyTimeSections")
    patterns, _ = mined(F3PMiner(database, 4))
    assert any("\t" in key.strip() for key in patterns)
    name = "PAMI.fuzzyPartialPeriodicPatterns.basic.F3PMiner.F3PMiner"
    assert certifyResult(patterns, name, database, {"minSup": 4})["status"] == "certified"
    wrong = {key: value + "1" for key, value in patterns.items()}
    assert certifyResult(wrong, name, database, {"minSup": 4})["status"] == "refuted"
    unreadable = {key: value + " times" for key, value in patterns.items()}
    assert certifyResult(unreadable, name, database, {"minSup": 4})["status"] == "refuted"


def testTheCertificateReadsMeasuresGivenAsText(tmp_path):
    from PAMI.agent import certifyResult
    from PAMI.relativeFrequentPattern.basic.RSFPGrowth import RSFPGrowth
    path = tmp_path / "receipts.txt"
    path.write_text("bread\tmilk\nbread\tbutter\tmilk\nbread\tbutter\n")
    patterns, _ = mined(RSFPGrowth(str(path), 2, 0.5))
    assert any(isinstance(value, str) for value in patterns.values())
    name = "PAMI.relativeFrequentPattern.basic.RSFPGrowth.RSFPGrowth"
    check = certifyResult(patterns, name, str(path), {"minSup": 2, "minRS": 0.5})
    assert check["status"] == "certified", check
