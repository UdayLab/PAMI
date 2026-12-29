"""Faults found by the review of December 2026 in the agent and in its checker."""
import json

import pytest

from PAMI.agent import _conditions, _definitions, certifyResult
from PAMI.agent._execute import ExecutionError
from PAMI.agent._explain import Facts, check
from PAMI.agent._profile import profile
from PAMI.agent._registry import registry
from PAMI.agent._state import Ledger
from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

FPGROWTH = "PAMI.frequentPattern.basic.FPGrowth.FPGrowth"


def certify(algorithm, database, parameters, patterns):
    return certifyResult(patterns, algorithm, database, parameters)


RIGHT = {("a",): 4, ("b",): 2, ("a", "b"): 2}


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "d.txt"
    path.write_text("a\tb\na\tb\na\na\n")
    return str(path)


def test_a_ratio_at_the_threshold_is_decided(database):
    algorithm = "PAMI.correlatedPattern.basic.CoMine.CoMine"
    parameters = {"minSup": 2, "minAllConf": 0.5}
    right = {("a",): [4, 1.0], ("b",): [2, 1.0], ("a", "b"): [2, 0.5]}
    assert certify(algorithm, database, parameters, right)["status"] == "certified"
    del right["a", "b"]
    check = certify(algorithm, database, parameters, right)
    assert (check["status"], check["undecided"], check["missing"]) == ("refuted", 0, [("a", "b")])


def test_a_pattern_reported_twice(database, tmp_path):
    lines = [{"items": list(items), "values": [value]} for items, value in RIGHT.items()]
    path = tmp_path / "result.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert certify(FPGROWTH, database, {"minSup": 2}, path)["status"] == "certified"
    path.write_text("".join(json.dumps(line) + "\n" for line in [dict(lines[0], values=[3]), *lines]))
    assert certify(FPGROWTH, database, {"minSup": 2}, path)["status"] == "refuted"
    assert certify(FPGROWTH, database, {"minSup": 2}, {("a",): 3, "a": 4, **{
        items: value for items, value in RIGHT.items() if len(items) > 1 or items == ("b",)}})["status"] == "refuted"


@pytest.mark.parametrize("parameters", [{"minSup": 2, "minLength": 2}, {"minSupp": 2}, {"minSup": 0}, {"minSup": 1.5},
                                        {"minSup": None}, {"minSup": float("nan")}, {}])
def test_wrong_parameters_are_refused(database, parameters):
    with pytest.raises(ExecutionError):
        certify(FPGROWTH, database, parameters, RIGHT)


def test_a_value_that_is_no_number(database):
    assert certify(FPGROWTH, database, {"minSup": 2}, dict(RIGHT, **{}) | {("a",): None})["status"] == "refuted"


@pytest.mark.parametrize("item", ["a\x85b", "a\u2028b", "a\x0cb", "\u725b\u4e73"])
def test_unusual_signs_within_an_item(tmp_path, item):
    path = tmp_path / "d.txt"
    path.write_text(f"{item}\tc\n{item}\tc\n", encoding="utf-8")
    miner = FPGrowth(str(path), 2)
    miner.mine()
    assert certify(FPGROWTH, str(path), {"minSup": 2}, miner.getPatterns())["status"] == "certified"


def test_byte_order_mark(tmp_path):
    path = tmp_path / "d.txt"
    path.write_text("a\tb\na\tb\nb\ta\n", encoding="utf-8-sig")
    miner = FPGrowth(str(path), 3)
    miner.mine()
    assert len(miner.getPatterns()) == 3
    assert certify(FPGROWTH, str(path), {"minSup": 3}, miner.getPatterns())["status"] == "certified"
    assert "\ufeff" not in str(profile(path))


def test_a_very_long_pattern_gives_a_partial_certificate(tmp_path):
    path = tmp_path / "d.txt"
    path.write_text(("\t".join(f"i{n:04}" for n in range(1200)) + "\n") * 2)
    entry = registry()[FPGROWTH]
    header, records = _definitions.read(entry, str(path), "\t")
    from PAMI.agent import _certify
    model = _definitions.model(entry, header, records, {"minSup": 2}, "\t", {})
    finished, complete = _certify.Checker(model).walk(lambda items, verdict: None, _certify.time.monotonic() + 20)
    assert not complete


def test_two_lines_of_neighbours_for_an_item(tmp_path):
    path = tmp_path / "n.txt"
    path.write_text("a\tb\na\tc\nb\ta\nc\ta\n")
    with pytest.raises(_definitions.Unsupported, match="two lines"):
        _definitions._neighboursOfFile(str(path), "\t")


def test_the_strongest_patterns():
    entries = registry()
    local = next(entry for entry in entries.values() if entry["family"] == "localPeriodicPattern")
    recurring = next(entry for entry in entries.values() if entry["family"] == "recurringPattern")
    smallest = next(entry for entry in entries.values() if entry["name"] == "kPFPMiner")
    assert _conditions._strength(local, [1, 40]) > _conditions._strength(local, [41, 45])
    assert _conditions._strength(recurring, [1, 5, 3, 9]) == 9
    assert _conditions._strength(smallest, [2]) > _conditions._strength(smallest, [7])
    assert _conditions._strength(entries[FPGROWTH], [7]) == 7


def test_a_torn_ledger(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.record("a", "b")
    with open(ledger.path, "a") as file:
        file.write('{"id": "L2", "ti')
    assert not Ledger(ledger.path).verify()


@pytest.mark.parametrize("text, status", [
    ("Bread and milk occur together in 3 transactions.", "unsupported"),                      # the difference 7 - 4
    ("Bread and milk occur together in 5 transactions.", "unsupported"),                      # the expected support
    ("Bread and milk occur together in 4 transactions.", "supported"),
    ("By chance, bread and milk would occur together in 5 transactions.", "supported"),
    ("Bread occurs without milk in 3 transactions.", "supported")])
def test_a_wrong_support_is_not_taken_for_a_difference(text, status):
    facts = Facts([(("bread",), [7]), (("milk",), [7]), (("jam",), [3]), (("bread", "milk"), [4])], 10)
    assert check(text, [facts])["status"] == status
