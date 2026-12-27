"""The benchmark of PAMI.agent: its answers, its checks, and the abilities that must not be lost."""

import pytest

from PAMI.agent import _execute
from PAMI.agent.benchmark import ABILITIES, TASKS, _tasks, _truth, evaluate, table
from PAMI.agent.benchmark._corrupt import corrupted

ROWS = [{"a": 1, "b": 1}, {"a": 1}, {"b": 1, "c": 1}, {"a": 1, "b": 1, "c": 1}]
f = frozenset


def test_truth_by_hand():
    assert _truth.frequent(ROWS, 2) == {f("a"): [3], f("b"): [3], f("c"): [2], f("ab"): [2], f("bc"): [2]}
    assert set(_truth.maximal(ROWS, 2)) == {f("ab"), f("bc")}
    assert set(_truth.closed(ROWS, 2)) == {f("a"), f("b"), f("ab"), f("bc")}
    assert _truth.correlated(ROWS, 2, 0.7) == {f("a"): [3, 1.0], f("b"): [3, 1.0], f("c"): [2, 1.0]}
    assert _truth.periodicFrequent(ROWS, 2, 2) == {f("a"): [3, 2], f("b"): [3, 2]}
    assert _truth.partialPeriodic(ROWS, 1, 1) == {f("a"): [1], f("b"): [1], f("c"): [1], f("bc"): [1]}
    values = [{"a": 2, "b": 3}, {"a": 1}, {"b": 4}]
    assert _truth.highUtility(values, 5) == {f("b"): [7], f("ab"): [5]}
    assert _truth.fuzzyFrequent([{"a": 0.2, "b": 0.7}, {"a": 0.5}], 0.7) == {f("a"): [0.7], f("b"): [0.7]}
    assert _truth.uncertainFrequent([{"a": 0.5, "b": 0.5}], 0.25)[f("ab")] == [0.25]
    assert _truth.sequential([["a", "b"], ["b", "a", "b"]], 2, 2) == {("a",): [2], ("b",): [2], ("a", "b"): [2]}


def test_tasks():
    assert len({task.id for task in TASKS}) == len(TASKS) and {task.ability for task in TASKS} == set(ABILITIES)


@pytest.mark.parametrize("found, reason", [
    ({("a", "b"): [2]}, None), ({("b", "a"): [2.0]}, None), ({("a", "b"): [3]}, "wrong values"),
    ({}, "1 patterns missing"), ({("a", "b"): [2], ("a",): [2]}, "1 too many")])
def test_check_of_patterns(found, reason):
    result = _tasks._difference(_tasks._normal(found), {f("ab"): [2]})
    assert result is None if reason is None else reason in result


def test_corruption_is_undone(tmp_path):
    database = tmp_path / "d.txt"
    database.write_text("a\tb\na\n")
    original = _execute.run
    algorithm = "PAMI.frequentPattern.basic.FPGrowth.FPGrowth"
    with corrupted(_tasks._dropPattern):
        assert _execute.run(algorithm, database, {"minSup": 1}, tmp_path / "o")["patterns"] == 2
    assert _execute.run is original and original(algorithm, database, {"minSup": 1}, tmp_path / "o")["patterns"] == 3


def test_abilities_are_kept():
    outcome = evaluate(tasks=["frequent-count", "maximal", "utility", "clarify", "validate-frequent"])
    assert outcome["score"] == 1, table(outcome)
    with pytest.raises(ValueError):
        evaluate(tasks=["nothing"])
