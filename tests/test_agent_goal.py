"""Goals on the result: the search, the budget, and what the agent may and may not change."""

import random

import pytest

from PAMI.agent import PAMIAgent, Policy, _execute, _goal
from PAMI.agent.benchmark import _tasks, _truth

SPEC = {"family": "frequentPattern", "goal": {"minPatterns": 10, "maxPatterns": 20}}


@pytest.fixture
def shop(tmp_path):
    path = tmp_path / "shop.txt"
    path.write_text(_tasks._shop)
    return path


def agent(tmp_path, asked=None, **policy):
    def approve(request):
        if asked is not None:
            asked.append(request["summary"])
        return True
    return PAMIAgent(policy=Policy(**policy), approve=approve, folder=tmp_path / "experiments")


def test_search_finds_every_reachable_goal():
    draw = random.Random(1)
    for _ in range(500):
        high = draw.randint(1, 60)
        counts = sorted((draw.randint(0, 80) for _ in range(high)), reverse=True)      # counts[value - 1]
        low = draw.randint(1, 40)
        goal = _goal.normalize({"minPatterns": low, "maxPatterns": low + draw.randint(0, 15)})
        limit = draw.randint(50, 100)                                                   # above it, a run fails
        measure = lambda value: counts[value - 1] if counts[value - 1] <= limit else None
        met, trail, _ = _goal.search(measure, goal, draw.randint(1, high), high, 100)
        assert met == any(_goal.judge(goal, number) == "met" for number in counts)
        assert len({value for value, _ in trail}) == len(trail) <= 14


@pytest.mark.parametrize("goal", [{}, {"minLength": 2}, {"minPatterns": 0}, {"minPatterns": 5, "maxPatterns": 4},
                                  {"maxPatterns": 2.5}, {"patterns": 3}, {"minPatterns": True}])
def test_invalid_goals(goal):
    with pytest.raises(ValueError):
        _goal.normalize(goal)


def test_one_approval_states_goal_and_budget(shop, tmp_path):
    asked = []
    result = agent(tmp_path, asked, maxRounds=7, budgetSeconds=90).run(database=shop, spec=SPEC)
    assert len(asked) == 1 and "10 to 20 patterns" in asked[0] and "7 runs and 90 s" in asked[0]
    assert result.extra["goal"]["met"] and 10 <= result.run["patterns"] <= 20
    assert "## Goal" in open(result.report).read() and "Goal: 10 to 20 patterns: met" in result.summary()
    assert result.experiment.ledger.verify()


def test_given_threshold_is_not_changed(shop, tmp_path):
    result = agent(tmp_path).run(database=shop, spec=dict(SPEC, parameters={"minSup": 25}))
    assert result.state == "COMPLETED" and not result.extra["goal"]["met"]
    assert result.run["patterns"] == len(_truth.frequent(_tasks.SHOP, 25))
    result = agent(tmp_path).run(database=shop, spec=dict(SPEC, family="correlatedPattern"))
    assert result.state == "REQUIRES_USER_INPUT" and "minAllConf" in result.reason


def test_another_algorithm_replaces_a_failing_one(shop, tmp_path, monkeypatch):
    original, failed = _execute.run, []

    def run(algorithm, database, parameters, output, *arguments, **keywords):
        if "round-" in str(output) and (not failed or failed == [algorithm]):
            failed[:] = [algorithm]
            return {"status": "error", "error": "RuntimeError", "message": "broken", "algorithm": algorithm}
        return original(algorithm, database, parameters, output, *arguments, **keywords)

    monkeypatch.setattr(_execute, "run", run)
    result = agent(tmp_path).run(database=shop, spec=SPEC)
    assert result.state == "COMPLETED" and result.extra["goal"]["met"] and result.algorithm not in failed


def test_budget(shop, tmp_path, monkeypatch):
    result = agent(tmp_path, budgetSeconds=0.001).run(database=shop, spec=SPEC)
    assert result.state == "FAILED"
    monkeypatch.setattr(PAMIAgent, "_goalStart", lambda self, *a: {"value": 60})
    result = agent(tmp_path, maxRounds=2).run(database=shop, spec=SPEC)
    assert result.state == "COMPLETED" and not result.extra["goal"]["met"]
    assert "2 rounds are used up" in result.extra["goal"]["why"] and len(result.extra["goal"]["rounds"]) == 2
    with pytest.raises(ValueError):
        Policy(maxRounds=0)


def test_top_k_goal_is_k(shop, tmp_path):
    result = agent(tmp_path).run(database=shop, spec={"family": "frequentPattern", "output": "topk",
                                                      "goal": {"maxPatterns": 7}})
    assert result.run["patterns"] == 7 and result.extra["goal"]["met"]


def test_utility_bound(tmp_path):
    path = tmp_path / "u.txt"
    path.write_text("a\tb:5:2\t3\na:4:4\n")
    assert _goal.upperBound("minUtil", path, 2) == 9 and _goal.upperBound("minSup", path, 2) == 2
