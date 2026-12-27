"""The significance test of PAMI.agent: the p-values are exact, chance rarely passes, and associations are found."""

import itertools
import math
import random

import pytest

from PAMI.agent import PAMIAgent, Policy, _significance, registry

FP = "PAMI.frequentPattern.basic.FPGrowth.FPGrowth"


def _tester(tmp_path, rows, algorithm=FP, parameters=None):
    path = tmp_path / "database.txt"
    path.write_text("".join("\t".join(sorted(row)) + "\n" for row in rows))
    return _significance.Tester(registry()[algorithm], str(path), parameters or {"minSup": 1})


def test_fisher_equals_the_sum_of_the_exact_probabilities():
    size = 14
    for first, second in itertools.product(range(size + 1), repeat=2):
        for both in range(min(first, second) + 1):
            exact = sum(math.comb(first, k) * math.comb(size - first, second - k)
                        for k in range(both, min(first, second) + 1) if 0 <= second - k <= size - first)
            exact /= math.comb(size, second)
            found = _significance.fisher(both, first, second, size)
            if both * size > first * second:
                assert found == pytest.approx(exact, rel=1e-9)
            else:                                                   # not more often than expected: reported as 1
                assert found == 1.0


def test_large_supports_do_not_overflow():
    assert _significance.fisher(300_000, 500_000, 500_000, 1_000_000) == pytest.approx(0, abs=1e-300)
    assert 0.4 < _significance.fisher(250_001, 500_000, 500_000, 1_000_000) < 0.5


def test_the_p_value_is_the_largest_of_all_divisions(tmp_path):
    draw = random.Random(2)
    rows = [{item for item in "abcde" if draw.random() < 0.5} | ({"a", "b", "c"} if draw.random() < 0.3 else set())
            or {"e"} for _ in range(80)]
    tester = _tester(tmp_path, rows)

    def support(items):
        return sum(set(items) <= row for row in rows)

    for size in (2, 3, 4):
        for items in itertools.combinations("abcde", size):
            if support(items):
                largest = max(_significance.fisher(support(items), support(part), support(set(items) - set(part)), 80)
                              for length in range(1, size) for part in itertools.combinations(items, length))
                expected = min(1, largest * math.comb(5, size) * 2 ** (size - 1))
                assert tester.test(items, alpha=2) == pytest.approx(expected)


def test_the_weights_of_all_itemsets_sum_to_at_most_one(tmp_path):
    tester = _tester(tmp_path, [set("abcdefgh")])
    assert sum(math.comb(8, size) / tester.factor(size) for size in range(2, 9)) <= 1


def test_false_discoveries_are_rare_among_independent_items(tmp_path):
    """The share of databases without any association in which something is reported stays below alpha."""
    items, false = [f"i{k}" for k in range(8)], 0
    for seed in range(100):
        draw = random.Random(seed)
        rows = [{item for item in items if draw.random() < 0.4} or {"i0"} for _ in range(120)]
        tester = _tester(tmp_path, rows)
        pairs = [items_ for size in (2, 3) for items_ in itertools.combinations(items, size)]
        false += any(p is not None and p <= 0.05 for p in tester.testAll(pairs).values())
    assert false <= 9                                               # 5 expected at most; 10 has a probability of 3%


def test_an_unrelated_item_added_to_an_association_is_not_significant(tmp_path):
    draw = random.Random(5)
    rows = [({"a", "b"} if draw.random() < 0.4 else set()) | {i for i in "cd" if draw.random() < 0.5} or {"d"}
            for _ in range(400)]
    tester = _tester(tmp_path, rows)
    assert tester.test(("a", "b")) < 1e-20
    assert tester.test(("a", "b", "c")) > 0.05                      # although a, b and c are positively associated
    assert tester.support(("a", "b", "c")) * 400 ** 2 > tester.support(("a",)) * tester.support(("b",)) * \
        tester.support(("c",))


def test_long_patterns_and_a_spent_budget_are_reported_as_untested(tmp_path):
    items = [f"i{k:02}" for k in range(20)]
    tester = _tester(tmp_path, [set(items)] * 5 + [{"i00"}] * 5)
    assert tester.test(tuple(items)) is None
    assert tester.testAll([("i00", "i01")], seconds=-1) == {("i00", "i01"): None}


@pytest.mark.parametrize("family, reason", [("sequentialPattern", "not sets"), ("fuzzyFrequentPattern", "degree"),
                                            ("coveragePattern", "as a whole"), ("subgraphMining", "not sets")])
def test_unsuitable_families_are_refused(family, reason):
    entry = next(entry for entry in registry().values() if entry["family"] == family)
    assert reason in _significance.applicable(entry)


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    draw = random.Random(8)
    path = tmp_path_factory.mktemp("significance") / "database.txt"
    with open(path, "w") as file:
        for _ in range(500):
            row = {f"i{k}" for k in range(9) if draw.random() < 0.3} | ({"x", "y"} if draw.random() < 0.3 else set())
            file.write("\t".join(sorted(row or {"i0"})) + "\n")
    return str(path)


def test_agent_keeps_only_the_significant_patterns(tmp_path, database):
    asked = []
    agent = PAMIAgent(policy=Policy(), folder=tmp_path, approve=lambda request: asked.append(request) or True)
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 20},
                                                "significant": True})
    assert result.state == "COMPLETED", result.reason
    assert set(result.getPatterns()) == {("x", "y")}
    outcome = result.extra["significance"]
    assert outcome["significant"] == 1 and outcome["reported"] == result.run["patterns"] > 30
    assert len(open(outcome["allPatterns"]).readlines()) == outcome["reported"]
    assert "statistically significant at alpha=0.05" in asked[0]["summary"]
    assert "Significance: 1 of" in result.summary()
    report = open(result.report).read()
    assert "## Significance [L" in report and "| x y |" in report
    assert result.validation["status"] == "validated" and result.experiment.ledger.verify()


def test_agent_counts_the_significant_patterns_for_a_goal(tmp_path, database):
    agent = PAMIAgent(policy=Policy(autonomy="full"), folder=tmp_path)
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {}, "missing": ["minSup"],
                                                "significant": True, "goal": {"minPatterns": 1, "maxPatterns": 1}})
    assert result.state == "COMPLETED" and result.extra["goal"]["met"], result.extra.get("goal")
    assert set(result.getPatterns()) == {("x", "y")}


@pytest.mark.parametrize("change, reason", [
    ({"alpha": 1.5}, "between 0 and 1"), ({"family": "sequentialPattern"}, "no significance test")])
def test_agent_explains_what_it_cannot_test(tmp_path, database, change, reason):
    agent = PAMIAgent(policy=Policy(autonomy="full"), folder=tmp_path)
    spec = dict({"family": "frequentPattern", "parameters": {"minSup": 20}, "significant": True}, **change)
    result = agent.run(database=database, spec=spec)
    assert result.state == "REQUIRES_USER_INPUT" and reason in result.reason


def test_terminal(tmp_path, database, capsys):
    from PAMI.agent.__main__ import main

    code = main(["--database", database, "--family", "frequentPattern", "--minSup", "20", "--significant", "--alpha",
                 "0.01", "--yes", "--folder", str(tmp_path)])
    assert code == 0 and "at alpha=0.01" in capsys.readouterr().out
