"""Conditions of a request: they select from the complete result, after it was checked."""

import json
from itertools import combinations

import pytest

from PAMI.agent import ModelProvider, PAMIAgent, Policy, _conditions, _understand, registry

ROWS = [line.split() for line in ("bread milk 112", "bread milk beer 112", "bread beer", "milk 112 tea", "bread milk 12",
                                  "bread milk 112 tea", "beer tea", "bread beer 112")]
ENTRY = registry()["PAMI.frequentPattern.basic.FPGrowth.FPGrowth"]


def supports(least):
    names, found = sorted({item for row in ROWS for item in row}), {}
    for size in range(1, 5):
        for items in combinations(names, size):
            count = sum(set(items) <= set(row) for row in ROWS)
            if count >= least:
                found[items] = [count]
    return found


@pytest.fixture
def shop(tmp_path):
    path = tmp_path / "shop.txt"
    path.write_text("".join("\t".join(row) + "\n" for row in ROWS))
    return path


def run(tmp_path, shop, conditions, **spec):
    agent = PAMIAgent(policy=Policy(autonomy="full"), folder=tmp_path / "exp")
    return agent.run(database=shop, spec={"family": "frequentPattern", "parameters": {"minSup": 2}, "conditions": conditions, **spec})


@pytest.mark.parametrize("conditions, wanted", [
    ({"minLength": 2}, lambda p: len(p) >= 2),
    ({"minLength": 2, "maxLength": 2}, lambda p: len(p) == 2),
    ({"items": "bread"}, lambda p: "bread" in p),
    ({"items": "bread, -beer", "minLength": 2}, lambda p: "bread" in p and "beer" not in p and len(p) >= 2),
    ({"items": "beer | tea"}, lambda p: {"beer", "tea"} & set(p)),
    ({"items": "only: bread, milk"}, lambda p: set(p) <= {"bread", "milk"}),
])
def test_the_selection_agrees_with_plain_enumeration(tmp_path, shop, conditions, wanted):
    result = run(tmp_path, shop, conditions)
    assert result.state == "COMPLETED", result.reason
    assert result.getPatterns() == {items: values for items, values in supports(2).items() if wanted(items)}
    assert result.run["patterns"] == len(supports(2)) and result.validation["certificate"] == "certified"
    assert "Shown: " in result.summary() and "## Conditions" in result.experiment.path("report.md").read_text()


def test_the_strongest_patterns_with_their_ties(tmp_path, shop):
    everything = supports(2)
    for top in range(1, 8):
        found = run(tmp_path, shop, {"top": top, "minLength": 2})
        pairs = {items: values for items, values in everything.items() if len(items) > 1}
        last = sorted((values[0] for values in pairs.values()), reverse=True)[top - 1]
        assert found.getPatterns() == {items: values for items, values in pairs.items() if values[0] >= last}
        assert found.extra["conditions"]["ties"] == len(found.getPatterns()) - top


def test_an_item_without_a_pattern_is_not_taken_for_a_part_of_another_one(tmp_path, shop):
    result = run(tmp_path, shop, {"items": "12"})                      # 12 occurs once, and 112 often
    assert result.getPatterns() == {} and "no pattern has an item '12'" in result.summary()


def test_a_closed_pattern_stays_closed(tmp_path, shop):
    """The condition selects from the closed patterns; it does not look for sets that are closed within the selection."""
    everything = supports(2)
    closed = {p: v for p, v in everything.items() if not any(set(p) < set(q) and v == w for q, w in everything.items())}
    result = run(tmp_path, shop, {"maxLength": 2}, output="closed")
    assert result.getPatterns() == {p: v for p, v in closed.items() if len(p) <= 2}


@pytest.mark.parametrize("conditions", [{"minLength": -1}, {"top": True}, {"minLength": 3, "maxLength": 2}, {"length": 2}])
def test_impossible_conditions_are_refused(tmp_path, shop, conditions):
    with pytest.raises(ValueError):
        _conditions.normalize(conditions)
    assert run(tmp_path, shop, conditions).state in ("REQUIRES_USER_INPUT", "FAILED")


@pytest.mark.parametrize("left, state", [(None, "COMPLETED"), ("none", "COMPLETED"), ("only December", "REQUIRES_USER_INPUT")])
def test_a_part_that_cannot_be_done_is_named_and_not_ignored(tmp_path, shop, left, state):
    class Model(ModelProvider):
        def structured(self, messages, schema, system=None, maxTokens=4096):
            return {"family": "frequentPattern", "output": "all", "primary": None, "missing": [], "unsupported": left,
                    "parameters": [{"name": "minSup", "value": 2}]}

    result = PAMIAgent(Model(), Policy(autonomy="full"), folder=tmp_path / "exp").run("sets in 2 receipts, only December", shop)
    assert result.state == state and ("only December" in result.reason) == (state != "COMPLETED"), result.reason


def test_two_readings_with_other_conditions_differ():
    spec = {"family": "frequentPattern", "output": "all", "parameters": {"minSup": 2}, "conditions": None}
    assert _understand._reading(spec) != _understand._reading(dict(spec, conditions={"minLength": 2}))
    assert "at least 2 items" in _understand.meaning("frequentPattern", "all", {"minSup": 2}, {"minLength": 2})
    assert json.dumps(_conditions.SCHEMA)


@pytest.mark.parametrize("items, left", [("garlic, -", "garlic"), ("-", None), ("- , garlic", "garlic"),
                                         ("garlic, -salt", "garlic, -salt")])
def test_a_minus_sign_without_a_name_excludes_nothing(items, left):
    assert _conditions.normalize({"items": items}) == (left and {"items": left})
