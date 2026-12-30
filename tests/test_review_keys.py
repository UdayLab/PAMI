"""An item that holds a space and the pattern of its two words have different keys in getPatterns()."""
import importlib

import pandas as pd
import pytest

TEMPORAL = {"periodicFrequentPattern.closed.CPFPMiner": (1, 5), "periodicFrequentPattern.maximal.MaxPFGrowth": (1, 5),
            "periodicFrequentPattern.topk.kPFPMiner.kPFPMiner": (20,),
            "partialPeriodicPattern.basic.GThreePGrowth": (1, 5, 0.1), "stablePeriodicFrequentPattern.topK.TSPIN": (5, 5, 20)}


def _miner(module, *arguments):
    miner = getattr(importlib.import_module("PAMI." + module), module.rsplit(".", 1)[1])(*arguments)
    miner.mine()
    return miner


def _items(key):
    return frozenset(item for item in key.split("\t") if item)


@pytest.mark.parametrize("module", TEMPORAL)
def test_temporal_miners(tmp_path, module):
    rows = [["a b", "c"], ["a", "b c"]] * 2
    miner = _miner(module, pd.DataFrame({"TS": [1, 2, 3, 4], "Transactions": rows}), *TEMPORAL[module])
    found = {_items(key) for key in miner.getPatterns()}
    assert {frozenset(["a b", "c"]), frozenset(["a", "b c"])} <= found
    assert found <= {frozenset(pattern) for row in rows for pattern in (row, row[:1], row[1:])}
    path = tmp_path / "patterns.txt"
    miner.save(str(path))
    assert {_items(line.rstrip("\n").split(":")[0]) for line in path.read_text().splitlines()} == found


@pytest.mark.parametrize("module, arguments", [
    ("uncertainFrequentPattern.basic.TUFP", (10,)),
    ("uncertainPeriodicFrequentPattern.basic.UPFPGrowthPlus", (0.1, 5))])
def test_uncertain_miners(module, arguments):
    frame = pd.DataFrame({"Transactions": [["x y"], ["x", "y"]], "uncertain": [[0.9], [0.8, 0.8]]})
    if arguments[1:]:
        frame.insert(0, "TS", [1, 2])
    found = {_items(key) for key in _miner(module, frame, *arguments).getPatterns()}
    assert found == {frozenset(["x y"]), frozenset("x"), frozenset("y"), frozenset("xy")}
