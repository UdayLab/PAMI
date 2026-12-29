"""Faults found by the review of December 2026 in the periodic miners."""
import importlib
import random

import pandas as pd
import pytest

from PAMI._thresholds import commonUnit
from PAMI.agent import _definitions

STABLE = "PAMI.stablePeriodicFrequentPattern."
LOCAL = ["LPPGrowth", "LPPMBreadth", "LPPMDepth"]


def _patterns(module, *arguments, **options):
    miner = getattr(importlib.import_module(module), module.rsplit(".", 1)[1])(*arguments, **options)
    miner.mine()
    return miner.getPatterns()


def test_common_unit():
    assert commonUnit(3, 2) == (1, 3, 2)
    assert commonUnit(0.8, 1) == (5, 4, 5)
    assert commonUnit(3, 5.8) == (5, 15, 29)
    assert commonUnit(float("inf"), 0.5) == (2, float("inf"), 1)


@pytest.mark.parametrize("name", ["basic.SPPEclat", "basic.SPPGrowth", "topK.TSPIN"])
def test_a_lability_that_equals_its_limit(name):
    frame = pd.DataFrame({"TS": range(1, 6), "Transactions": [["a"]] * 5})
    limits = {"maxPer": 0.16, "maxLa": 1}                       # maxPer is 0.8, so that the lability grows to 5 * 0.2
    limits.update({"k": 5} if name.endswith("TSPIN") else {"minSup": 1})
    assert [value for value in _patterns(STABLE + name, frame, **limits).values()] == [[5, 1.0]]


@pytest.mark.parametrize("name", LOCAL)
def test_a_spillover_that_equals_its_limit(name):
    present = {1, 4, 7, 10, 13, 16, 20}
    frame = pd.DataFrame({"TS": range(1, 21), "Transactions": [["a"] if ts in present else ["b"] for ts in range(1, 21)]})
    found = _patterns("PAMI.localPeriodicPattern.basic." + name, frame, maxPer=3, maxSoPer=0.29, minDur=1)
    assert any("a" in str(pattern) and (1, 16) in intervals for pattern, intervals in found.items())


def test_the_checker_computes_the_same():
    assert _definitions.largestLability([1, 2, 3, 4, 5], 5, 0.8) == 1.0
    assert (1, 16) in _definitions.localIntervals([1, 4, 7, 10, 13, 16, 20], 20, 3, 5.8, 1)


@pytest.mark.parametrize("name", [
    "partialPeriodicPattern.basic.PPPGrowth", "periodicFrequentPattern.basic.PFPGrowthPlus"])
def test_the_faster_tree_miners_agree_with_the_vertical_ones(name):
    """The lists of timestamps are extended in place, which must not change the lists of other nodes."""
    other = {"PPPGrowth": "partialPeriodicPattern.basic.PPP_ECLAT", "PFPGrowthPlus": "periodicFrequentPattern.basic.PFECLAT"}
    for seed in range(25):
        choose = random.Random(seed)
        frame = pd.DataFrame({"TS": range(1, 16), "Transactions": [
            choose.sample("abcde", choose.randint(1, 5)) for _ in range(15)]})
        results = []
        for module in (name, other[name.rsplit(".", 1)[1]]):
            found = _patterns("PAMI." + module, frame, 3, 3)
            results.append({frozenset(key.split("\t") if isinstance(key, str) else key) - {""}:
                            value[:2] if isinstance(value, (list, tuple)) else value for key, value in found.items()})
        assert results[0] == results[1] and results[0]
