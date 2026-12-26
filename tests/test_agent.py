"""Tests of PAMI.agent with small databases and a scripted language model (no model is downloaded)."""

import json
import random

import pytest

from PAMI.agent import ModelProvider, PAMIAgent, Policy, ProviderError, profile
from PAMI.agent import _execute, _validate
from PAMI.agent.__main__ import main
from PAMI.agent._providers import _firstJson, validate
from PAMI.agent._state import Experiment, Ledger


class Scripted(ModelProvider):
    """A provider that returns the given replies in turn."""

    name = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, system=None, maxTokens=4096):
        self.seen.append(messages)
        return self.replies.pop(0)


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    rng = random.Random(3)
    path = tmp_path_factory.mktemp("db") / "transactions.txt"
    lines = []
    for _ in range(400):
        items = {f"i{rng.randint(1, 12)}" for _ in range(rng.randint(2, 6))}
        if rng.random() < 0.6:
            items |= {"a", "b"}
        lines.append("\t".join(sorted(items)))
    path.write_text("\n".join(lines) + "\n")
    return str(path)


@pytest.fixture(scope="module")
def temporal(tmp_path_factory):
    rng = random.Random(5)
    path = tmp_path_factory.mktemp("db") / "temporal.txt"
    path.write_text("".join(f"{ts}\t" + "\t".join(sorted({f"i{rng.randint(1, 8)}" for _ in range(4)})) + "\n"
                            for ts in range(1, 301)))
    return str(path)


def _agent(tmp_path, approve=True, **policy):
    asked = []
    agent = PAMIAgent(policy=Policy(trialSeconds=60, **policy), folder=tmp_path,
                      approve=lambda request: asked.append(request) or approve)
    return agent, asked


def test_validate_schema():
    schema = {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1},
                                               "k": {"type": "string", "enum": ["a", "b"]}},
              "required": ["n"], "additionalProperties": False}
    assert validate({"n": 2, "k": "a"}, schema) == []
    assert validate({"n": True}, schema) == ["$.n must be integer"]
    assert set(validate({"n": 0, "k": "c", "x": 1}, schema)) == {"$.n must be at least 1",
                                                                 "$.k must be one of ['a', 'b']", "$.x is not allowed"}
    assert validate({}, schema) == ["$.n is required"]


def test_first_json():
    assert _firstJson('<think>{"no": 1}</think> Here: ```json\n{"a": {"b": "}"}}\n```') == {"a": {"b": "}"}}
    with pytest.raises(ValueError):
        _firstJson("no object")


def test_structured_repairs_then_fails():
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    provider = Scripted("not json", '{"n": "x"}', '{"n": 3}')
    assert provider.structured([{"role": "user", "content": "give n"}], schema) == {"n": 3}
    assert "invalid" in provider.seen[-1][-1]["content"]
    with pytest.raises(ProviderError):
        Scripted("x", "y", "z").structured([{"role": "user", "content": "give n"}], schema)


def test_ledger_detects_tampering(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.record("a", "x", {"k": 1}, {"v": 2})
    ledger.record("b", "y", {}, None)
    assert ledger.verify()
    text = (tmp_path / "ledger.jsonl").read_text().replace('"v": 2', '"v": 3')
    (tmp_path / "ledger.jsonl").write_text(text)
    assert not Ledger(tmp_path / "ledger.jsonl").verify()


def test_illegal_transition(tmp_path):
    experiment = Experiment(tmp_path / "e", "test")
    with pytest.raises(ValueError):
        experiment.move("COMPLETED")


def test_profile(database, temporal):
    found = profile(database)
    assert found["kind"] == "transactional" and found["transactions"] == 400
    assert profile(temporal)["kind"] == "temporal"


def test_run_with_spec_and_approval(tmp_path, database):
    agent, asked = _agent(tmp_path)
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 0.2}})
    assert result.state == "COMPLETED", result.reason
    assert len(asked) == 1 and "Plan: run" in asked[0]["summary"]
    assert result.validation["status"] == "validated"
    assert result.experiment.ledger.verify()
    patterns = result.getPatterns()
    assert patterns[("a", "b")][0] >= 0.2 * 400 and len(patterns) == result.run["patterns"]
    report = open(result.report).read()
    assert "[L" in report and "Validation" in report
    manifest = json.loads((result.folder / "manifest.json").read_text())
    assert manifest["database"]["sha256"] == profile(database)["sha256"]


def test_refused_plan_is_cancelled(tmp_path, database):
    agent, _ = _agent(tmp_path, approve=False)
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 0.2}})
    assert result.state == "CANCELLED" and result.run is None
    assert not (result.folder / "patterns.jsonl").exists()


def test_full_autonomy_asks_nothing(tmp_path, database):
    agent, asked = _agent(tmp_path, autonomy="full")
    assert agent.run(database=database, spec={"family": "frequentPattern",
                                              "parameters": {"minSup": 0.3}}).state == "COMPLETED"
    assert asked == []


def test_invalid_threshold_needs_user_input(tmp_path, database):
    agent, asked = _agent(tmp_path)
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": -1}})
    assert result.state == "REQUIRES_USER_INPUT" and "minSup=-1 is invalid" in result.reason and asked == []


def test_wrong_kind_of_database(tmp_path, database):
    agent, _ = _agent(tmp_path)
    result = agent.run(database=database, spec={"family": "periodicFrequentPattern",
                                                "parameters": {"minSup": 3, "maxPer": 5}})
    assert result.state == "REQUIRES_USER_INPUT" and "temporal" in result.reason


def test_missing_threshold_other_than_minsup(tmp_path, temporal):
    agent, _ = _agent(tmp_path)
    result = agent.run(database=temporal, spec={"family": "periodicFrequentPattern", "parameters": {"minSup": 3}})
    assert result.state == "REQUIRES_USER_INPUT" and "maxPer" in result.reason


def test_minsup_is_advised(tmp_path, database):
    agent, _ = _agent(tmp_path, autonomy="full", targetPatterns=(5, 60))
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {}})
    assert result.state == "COMPLETED", result.reason
    assert "minSup" in result.run["parameters"]


def test_periodic_frequent(tmp_path, temporal):
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=temporal, spec={"family": "periodicFrequentPattern",
                                                "parameters": {"minSup": 0.3, "maxPer": 10}})
    assert result.state == "COMPLETED", result.reason
    assert result.validation["status"] in ("validated", "partial")


def test_request_in_natural_language(tmp_path, database):
    reply = json.dumps({"family": "frequentPattern", "output": "all", "parameters": {"minSup": 0.25},
                        "primary": "memory", "missing": []})
    provider = Scripted("Sure: " + reply)
    agent = PAMIAgent(provider, Policy(autonomy="full"), folder=tmp_path)
    result = agent.run("frequent itemsets with support 25%, little memory please", database)
    assert result.state == "COMPLETED" and result.spec["primary"] == "memory"
    sent = json.dumps(provider.seen)
    assert "i1\\ti" not in sent and "a\\tb" not in sent         # no row of the database reaches the model


def test_invented_family_is_rejected(tmp_path, database):
    provider = Scripted(*[json.dumps({"family": "magicPattern", "output": "all", "parameters": {},
                                      "primary": "runtime", "missing": []})] * 3)
    result = PAMIAgent(provider, folder=tmp_path).run("find magic", database)
    assert result.state == "REQUIRES_USER_INPUT" and "no valid specification" in result.reason


def test_validation_detects_wrong_result(tmp_path, database):
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 0.2}})
    lines = (result.folder / "patterns.jsonl").read_text().splitlines()
    first = json.loads(lines[0])
    first["values"][0] += 1
    (tmp_path / "bad.jsonl").write_text("\n".join([json.dumps(first)] + lines[2:]) + "\n")
    bad = dict(result.run, output=str(tmp_path / "bad.jsonl"), patterns=len(lines) - 1)
    entry = __import__("PAMI.agent._registry", fromlist=["registry"]).registry()[result.algorithm]
    execute = lambda a, d, p, o: _execute.run(a, d, p, o, "\t", 60, 4096)
    check = _validate.validate(entry, bad, database, {"minSup": 0.2}, tmp_path, execute)
    assert check["status"] == "failed"
    assert {c["check"] for c in check["checks"] if not c["passed"]} >= {"measures", "closure"}   # completeness reruns the algorithm


def test_terminal(tmp_path, database, capsys):
    assert main(["--constraints", "FPGrowth"]) == 0
    assert "minSup" in capsys.readouterr().out
    code = main(["--database", database, "--family", "frequentPattern", "--yes", "--folder", str(tmp_path),
                 "--minSup", "0.3"])
    assert code == 0 and "COMPLETED" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--database", database, "find patterns"])           # a request needs a model
