"""Faults found by the review of December 2026 in the fuzzy and geo-referenced miners."""
import importlib
import random
from itertools import combinations

import pandas as pd
import pytest

GEO = "PAMI.georeferencedFrequentPattern.basic."
VERTICAL = ["GFPBitDFS", "GFPCBitDFS", "GFPTidDFS", "GFPBitDFSPlus", "GFPCBitDFSPlus", "GFPTidDFSPlus"]
FUZZY = {"FFIMiner": "fuzzyFrequentPattern", "FPFPMiner": "fuzzyPeriodicFrequentPattern",
         "FFSPMiner": "fuzzyGeoreferencedFrequentPattern", "FGPFPMiner": "fuzzyGeoreferencedPeriodicFrequentPattern"}
PAIR = pd.DataFrame({"items": ["a", "b"], "Neighbours": [["b"], ["a"]]})


def _load(module):
    return getattr(importlib.import_module(module), module.rsplit(".", 1)[1])


def _mined(miner):
    miner.mine()
    found = {}
    for key, value in miner.getPatterns().items():
        items = key.split("\t") if isinstance(key, str) else key
        items = frozenset(item for part in items for item in part.split(","))
        found[items] = float((value[0] if isinstance(value, (list, tuple)) else value))
    return found


def _fuzzy(name, lines, minSup, tmp_path, neighbours=PAIR, sep="\t"):
    """Mine lines of (items, degrees); every region is kept."""
    algorithm = _load(f"PAMI.{FUZZY[name]}.basic.{name}")
    timed = "Periodic" in FUZZY[name]
    text = "".join((f"{n}{sep}" if timed else "") + sep.join(items) + ":" + sep.join(map(str, degrees)) + "\n"
                   for n, (items, degrees) in enumerate(lines, 1))
    path = tmp_path / f"{name}.txt"
    path.write_text(text)
    arguments = {"iFile": str(path), "minSup": minSup, "sep": sep, "numRegions": 0}
    if timed:
        arguments["maxPer"] = 100
    if "Georeferenced" in FUZZY[name]:
        arguments["nFile"] = neighbours
    return _mined(algorithm(**arguments))


@pytest.mark.parametrize("name", VERTICAL)
def test_file_and_frame_together(tmp_path, name):
    if name.endswith("Plus"):
        pytest.importorskip("numba")
    path = tmp_path / "d.csv"
    path.write_text("a,b\na,b\n")
    expected = {frozenset("a"): 2, frozenset("b"): 2, frozenset("ab"): 2}
    assert _mined(_load(GEO + name)(str(path), PAIR, 2, sep=",")) == expected


@pytest.mark.parametrize("name", VERTICAL)
def test_a_separator_of_two_characters(tmp_path, name):
    if name.endswith("Plus"):
        pytest.importorskip("numba")
    (tmp_path / "d.txt").write_text("a::b\na::b\n")
    (tmp_path / "n.txt").write_text("a::b\nb::a\n")
    found = _mined(_load(GEO + name)(str(tmp_path / "d.txt"), str(tmp_path / "n.txt"), 1, sep="::"))
    assert found == {frozenset("a"): 2, frozenset("b"): 2, frozenset("ab"): 2}


def test_empty_rows_and_indented_lines(tmp_path):
    miner = _load(GEO + "SpatialECLAT")
    frame = pd.DataFrame({"Transactions": [["a", "b"], [], ["a", "b"], []]})
    assert len(_mined(miner(frame, PAIR, 0.6))) == 3
    (tmp_path / "d.txt").write_text(" a\tb\na\tb\n")
    assert _mined(miner(str(tmp_path / "d.txt"), PAIR, 2)) == {frozenset("a"): 2, frozenset("b"): 2, frozenset("ab"): 2}


@pytest.mark.parametrize("name", ["FPFPMiner", "FGPFPMiner"])
def test_items_with_a_leading_zero(tmp_path, name):
    near = pd.DataFrame({"items": ["1", "01"], "Neighbours": [["01"], ["1"]]})
    found = _fuzzy(name, [(["1", "01"], [0.5, 0.5])] * 3, 1, tmp_path, near)
    assert found == {frozenset(["1"]): 1.5, frozenset(["01"]): 1.5, frozenset(["1", "01"]): 1.5}


@pytest.mark.parametrize("name", ["FFSPMiner", "FGPFPMiner"])
def test_neighbours_are_mutual(tmp_path, name):
    oneSided = pd.DataFrame({"items": ["a", "b"], "Neighbours": [["b"], []]})
    for rare, often in ("ab", "ba"):
        lines = [([f"{rare}.L", f"{often}.L"], [1.0, 1.0]), ([f"{often}.L"], [1.0])]
        assert frozenset(["a.L", "b.L"]) not in _fuzzy(name, lines, 1, tmp_path, oneSided)
        assert frozenset(["a.L", "b.L"]) in _fuzzy(name, lines, 1, tmp_path)


@pytest.mark.parametrize("name", FUZZY)
def test_repeated_items_and_missing_degrees(tmp_path, name):
    found = _fuzzy(name, [(["a.L", "a.L", "b.L"], [0.3, 0.8, 0.9])], 0.1, tmp_path)
    assert found[frozenset(["a.L"])] == 0.8 and found[frozenset(["a.L", "b.L"])] == 0.8
    for degrees in ([0.5], [0.5, 0.3, 0.9]):
        with pytest.raises(ValueError, match="fuzzy items and"):
            _fuzzy(name, [(["a.L", "b.L"], degrees)], 0.1, tmp_path)


def test_strings_in_a_frame():
    near = pd.DataFrame({"items": ["ab", "cd"], "Neighbours": ["cd", "ab"]})
    frame = pd.DataFrame({"TS": [1, 2], "Transactions": ["ab\tcd", "ab\tcd"]})
    miner = _load("PAMI.geoReferencedPeriodicFrequentPattern.basic.GPFPMiner")(frame, near, 2, 5)
    assert set(_mined(miner)) == {frozenset(["ab"]), frozenset(["cd"]), frozenset(["ab", "cd"])}


@pytest.mark.parametrize("name", FUZZY)
def test_the_faster_miners_agree_with_the_definition(tmp_path, name):
    labels = [f"{item}.{region}" for item in "abc" for region in "LH"]
    everyone = pd.DataFrame({"items": list("abc"), "Neighbours": [["b", "c"], ["a", "c"], ["a", "b"]]})
    for seed in range(15):
        choose = random.Random(seed)
        lines = [(items, [choose.randint(1, 8) / 8 for _ in items])
                 for items in (choose.sample(labels, choose.randint(1, 5)) for _ in range(7))]
        expected = {}
        for size in (1, 2, 3):
            for pattern in combinations(labels, size):
                if len({label[0] for label in pattern}) < size:
                    continue
                support = sum(min(dict(zip(items, degrees)).get(label, 0) for label in pattern) for items, degrees in lines)
                if support >= 1:
                    expected[frozenset(pattern)] = support
        assert _fuzzy(name, lines, 1, tmp_path, everyone) == expected
