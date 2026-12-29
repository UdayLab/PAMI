"""Faults found by the review of December 2026 in the utility, weighted and uncertain miners."""
import importlib
import random
from itertools import combinations

import pandas as pd
import pytest

INTEGER = {"highUtilityPattern.basic.EFIM": (1,), "highUtilityPattern.basic.HMiner": (1,),
           "highUtilityFrequentPattern.basic.HUFIM": (1, 1), "relativeHighUtilityPattern.basic.RHUIM": (1, 1)}
SPATIAL = {"highUtilitySpatialPattern.basic.SHUIM": (1,), "highUtilitySpatialPattern.basic.HDSHUIM": (1,),
           "highUtilitySpatialPattern.topk.TKSHUIM": (3,),
           "highUtilityGeoreferencedFrequentPattern.basic.SHUFIM": (1, 1)}


def _patterns(module, *arguments, **options):
    name = module.rsplit(".", 1)[1].replace("UVECLAT", "UVEclat")
    miner = getattr(importlib.import_module("PAMI." + module), name)(*arguments, **options)
    miner.mine()
    return {frozenset(item for item in (key.split("\t") if isinstance(key, str) else key) if item): value
            for key, value in miner.getPatterns().items()}


def _write(path, text):
    path.write_text(text)
    return str(path)


@pytest.mark.parametrize("name", INTEGER)
def test_fractional_utilities_are_refused(name):
    frame = pd.DataFrame({"Transactions": [["a", "b"]], "UtilitySum": [4.0], "Utilities": [[1.5, 2.5]]})
    with pytest.raises(ValueError, match="whole number"):
        _patterns(name, frame, *INTEGER[name])


@pytest.mark.parametrize("name", [name for name in INTEGER if "HMiner" not in name])
def test_a_fractional_minUtil_is_not_cut(tmp_path, name):
    path = _write(tmp_path / "d.txt", "a\tb:9:4\t5\n")
    assert frozenset("a") not in _patterns(name, path, 4.9, *INTEGER[name][1:])
    assert frozenset("a") in _patterns(name, path, 4, *INTEGER[name][1:])


def test_relative_utility_with_zeros_and_at_the_threshold(tmp_path):
    zero = _write(tmp_path / "zero.txt", "a\tb:5:5\t0\na:3:3\n")
    found = _patterns("relativeHighUtilityPattern.basic.RHUIM", zero, 1, 60)
    assert {key: value[0] for key, value in found.items()} == {frozenset("a"): 8, frozenset("ab"): 5}
    exact = _write(tmp_path / "exact.txt", "a\tb:29:14\t15\na:36:36\nb:35:35\n")
    assert frozenset("ab") in _patterns("relativeHighUtilityPattern.basic.RHUIM", exact, 1, 29)


@pytest.mark.parametrize("name", ["HUPMS", "SHUGrowth"])
def test_streams_with_utilities_of_zero(tmp_path, name):
    module = importlib.import_module("PAMI.highUtilityPatternsInStreams." + name)
    path = _write(tmp_path / "d.txt", "a,b:0:0,0\na:0:0\nc:5:5\n")
    miner = getattr(module, name)(path, str(tmp_path / "o.txt"), 5, 2, 1, sep=",")
    miner.mine()
    assert "c" in str(miner.getPatterns())


@pytest.mark.parametrize("name", SPATIAL)
def test_neighbours_are_mutual(tmp_path, name):
    near = _write(tmp_path / "n.txt", "a\tb\nb\nc\n")
    for left, right in ((5, 6), (6, 5)):
        path = _write(tmp_path / "d.txt", f"a\tb\tc:15:{left}\t{right}\t4:15\t15\t15\n")
        assert set(_patterns(name, path, near, *SPATIAL[name])) == {frozenset("a"), frozenset("b"), frozenset("c")}


@pytest.mark.parametrize("module, arguments", [
    ("weightedFrequentPattern.basic.WFIM", (4, 0.1)), ("weightedFrequentRegularPattern.basic.WFRIMiner", (4, 5))])
def test_a_weighted_support_at_the_threshold(tmp_path, module, arguments):
    timed = "WFRI" in module
    data = _write(tmp_path / "d.txt", "".join((f"{n}\t" if timed else "") + "a\tb\tc\n" for n in range(1, 6)))
    weights = _write(tmp_path / "w.txt", "a\t0.5\n\nb\t0.9\nc\t1\n")
    assert frozenset("abc") in _patterns(module, data, weights, *arguments)


UNCERTAIN = ["CUFPTree", "PUFGrowth", "TubeP", "TubeS", "UVECLAT", "UFGrowth"]      # the class of UVECLAT.py is UVEclat


@pytest.mark.parametrize("name", UNCERTAIN)
def test_expected_supports(name):
    for seed in range(20):
        choose = random.Random(seed)
        rows = [{item: choose.randint(1, 10) / 10 for item in choose.sample("abcde", choose.randint(1, 5))}
                for _ in range(8)]
        frame = pd.DataFrame({"Transactions": [list(row) for row in rows], "uncertain": [list(row.values()) for row in rows]})
        expected = {}
        for size in range(1, 6):
            for pattern in combinations("abcde", size):
                support = 0
                for row in rows:
                    product = 1
                    for item in pattern:
                        product *= row.get(item, 0)
                    support += product
                if support >= 1 - 1e-9:
                    expected[frozenset(pattern)] = support
        found = _patterns("uncertainFrequentPattern.basic." + name, frame, 1)
        assert set(found) == set(expected)
        assert all(found[pattern] == pytest.approx(support) for pattern, support in expected.items())
