"""Regression tests for the transactional part of the bug report of 2026-12-25 (lines 1-290).

The families are frequentPattern, correlatedPattern, faultTolerantFrequentPattern,
multipleMinimumSupportBasedFrequentPattern, relativeFrequentPattern, coveragePattern, weightedFrequentPattern and
AssociationRules. Most entries of the report have a test in test_frequent.py or test_transactional.py; this file holds
those that had none. The CUDA kernels run on the CPU through tests/_cudaShim.py, which needs g++.
"""

import contextlib
import gc
import importlib
import io
import os
import random
import shutil
import sys
import types
import warnings

import pandas as pd
import pytest

from PAMI import InvalidThresholdError
from PAMI.coveragePattern.basic.CMine import CMine

EXAMPLE = [["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"], ["bread", "milk", "jam"],
           ["bread", "butter", "milk"]]


def _mined(cls, *args):
    miner = cls(*args)
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    return miner


def _norm(patterns):
    return {frozenset(k.split("\t")): v for k, v in patterns.items()}


def _shimmed(monkeypatch, module):
    """The miner of a cuda module, imported on the CPU stand-ins of cupy and pycuda."""
    if shutil.which("g++") is None:
        pytest.skip("g++ is needed to run the CUDA kernels on the CPU")
    monkeypatch.syspath_prepend(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    shim = importlib.import_module("_cudaShim")
    monkeypatch.setitem(sys.modules, "cupy", shim.fakeCupy())
    for name, stub in shim.fakePycuda().items():
        monkeypatch.setitem(sys.modules, name, stub)
    # imported by the GCT miners, but not needed by their save()
    monkeypatch.setitem(sys.modules, "pycuda.gpuarray", types.ModuleType("pycuda.gpuarray"))
    for cached in [m for m in sys.modules if m.startswith("PAMI.") and ".cuda" in m]:
        monkeypatch.delitem(sys.modules, cached)
    return getattr(importlib.import_module(module), module.rsplit(".", 1)[1])


def _savesAndCloses(miner, path):
    """Save the patterns as text while the miner is alive; the file must be closed, hence complete, on return."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        miner.save(str(path))
        text = path.read_text()
        gc.collect()
    assert not [w for w in caught if issubclass(w.category, ResourceWarning)]
    return text


def test_save_of_cudaAprioriGCT_closes_the_file(monkeypatch, tmp_path):
    miner = object.__new__(_shimmed(monkeypatch, "PAMI.frequentPattern.cuda.cudaAprioriGCT"))
    miner._finalPatterns = {"bread": 5, "bread milk": 4}
    assert _savesAndCloses(miner, tmp_path / "out.txt") == "bread:5 \nbread milk:4 \n"


def test_save_of_parallelApriori_closes_the_file(tmp_path):
    pytest.importorskip("pyspark")
    module = importlib.import_module("PAMI.frequentPattern.pyspark.parallelApriori")
    miner = object.__new__(module.parallelApriori)
    miner._finalPatterns = {"bread": 5, "milk": 4}
    assert _savesAndCloses(miner, tmp_path / "out.txt") == "bread : 5 \nmilk : 4 \n"


def test_cuCMine_equals_CMine_on_string_cells_and_random_databases(monkeypatch):
    """cuCMine applies minCS to single items, splits string cells and reads int thresholds as counts, as CMine does.

    test_transactional.py tests this with a real cupy only; here the kernels run on the CPU.
    """
    cuCMine = _shimmed(monkeypatch, "PAMI.coveragePattern.cuda.cuCMine")
    strings = pd.DataFrame({"Transactions": ["\t".join(t) for t in EXAMPLE]})
    assert _norm(_mined(cuCMine, strings, 0.2, 0.8, 0.5).getPatterns()) == {
        frozenset({"bread"}): 5, frozenset({"milk"}): 4, frozenset({"butter", "jam"}): 4}
    rng = random.Random(3)
    for trial in range(20):
        rows = [rng.sample("abcdefg", rng.randint(1, 3)) for _ in range(rng.randint(5, 16))]
        minRF, minCS = [(rng.randint(1, 4), rng.randint(1, 5)),
                        (rng.choice([0.1, 0.2]), rng.choice([0.3, 0.7]))][trial % 2]
        thresholds = (minRF, minCS, rng.choice([1e-9, 0.2, 0.5, 1.0]))
        frame = pd.DataFrame({"Transactions": rows})
        assert (_norm(_mined(cuCMine, frame, *thresholds).getPatterns())
                == _norm(_mined(CMine, frame, *thresholds).getPatterns())), (rows, thresholds)


@pytest.mark.parametrize("name", ["GenMax", "MaxMiner", "MaxFPGrowth"])
def test_maximal_miners_reject_a_missing_minSup(name):
    cls = getattr(importlib.import_module("PAMI.frequentPattern.maximal." + name), name)
    with pytest.raises(InvalidThresholdError, match="minSup"):
        cls(pd.DataFrame({"Transactions": EXAMPLE}), None)


@pytest.mark.parametrize("module,wrong", [
    ("PAMI.AssociationRules.basic.lift", "a non-negative number"),
    ("PAMI.correlatedPattern.basic.CoMine", "a proportion in [0, 1]"),
    ("PAMI.correlatedPattern.basic.CoMinePlus", "a proportion in [0, 1]"),
    ("PAMI.correlatedPattern.basic.CorrelatedECLAT", "a proportion in [0, 1]"),
    ("PAMI.relativeFrequentPattern.basic.RSFPGrowth", "a proportion in [0, 1]"),
    ("PAMI.coveragePattern.basic.CPPG", "a proportion in [0, 1]")])
def test_documented_range_of_a_threshold_excludes_zero(module, wrong):
    """The constructors reject a threshold of 0, so the documented range must not contain it."""
    cls = getattr(importlib.import_module(module), module.rsplit(".", 1)[1])
    assert wrong not in cls.__doc__
