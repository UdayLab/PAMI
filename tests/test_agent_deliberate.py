"""The stepwise reading of a request, the witnesses between two readings, and the decision."""
import json

import pytest

from PAMI.agent import PAMIAgent, Policy, _deliberate
from PAMI.agent._providers import ModelProvider, validate

pytestmark = pytest.mark.pami_group("general")


def spec(family, output="all", missing=(), **parameters):
    return {"family": family, "output": output, "parameters": [{"name": name, "value": value} for name, value in
                                                               parameters.items()], "missing": list(missing), "primary": None}


def step(action, specification=None, family=None, **more):
    return dict({"thought": "...", "action": action, "family": family, "specification": specification}, **more)


class Script(ModelProvider):
    """Gives specifications to the direct way, steps to the stepwise way and choices to the judge."""
    name = "script"

    def __init__(self, direct, steps, choices=()):
        self.direct, self.steps, self.choices, self.asked = list(direct), list(steps), list(choices), []

    def structured(self, messages, schema, system=None, maxTokens=4096):
        self.asked.append(messages[-1]["content"])
        properties = schema["properties"]
        answers = self.steps if "action" in properties else self.choices if "choice" in properties else self.direct
        answer = answers.pop(0) if len(answers) > 1 or answers is not self.direct else answers[0]
        assert not validate(answer, schema), validate(answer, schema)
        return json.loads(json.dumps(answer))


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("PAMI_ACCEPT_TERMS", "yes")
    path = tmp_path / "sales.txt"
    path.write_text("bread\tmilk\nbread\tbutter\tmilk\nbread\tbutter\nbread\tmilk\tjam\nbread\tbutter\tmilk\n")
    return path


def run(tmp_path, database, script, request="What is bought together in at least 3 receipts?", **policy):
    result = PAMIAgent(provider=script, policy=Policy(autonomy="full", **policy), folder=tmp_path / "e").run(
        request, database=str(database))
    ledger = [json.loads(line) for line in result.experiment.path("ledger.jsonl").read_text().splitlines()]
    return result, [entry for entry in ledger if entry["action"] == "decision"], ledger


FREQUENT, MAXIMAL = spec("frequentPattern", minSup=3), spec("frequentPattern", "maximal", minSup=3)


def test_two_ways_that_agree_need_no_decision(tmp_path, database):
    script = Script([FREQUENT], [step("read_definition", family="frequentPattern"), step("try_specification", FREQUENT),
                                 step("submit", FREQUENT)])
    result, decision, _ = run(tmp_path, database, script)
    assert result.state == "COMPLETED" and decision[0]["result"]["chosen"] == "both"
    seen = "\n".join(script.asked)
    assert "Easily confused with it" in seen and "it returns 5 patterns: 3 of 1 item, 2 of 2 items" in seen


def test_no_item_and_no_row_is_shown_to_the_model(tmp_path, database):
    script = Script([MAXIMAL], [step("try_specification", FREQUENT), step("submit", FREQUENT)],
                    [{"comparison": "", "choice": "2"}, {"comparison": "", "choice": "1"}])
    run(tmp_path, database, script)
    assert not any(item in text for text in script.asked for item in ("bread", "butter", "milk", "jam"))


@pytest.mark.parametrize("choices, output", [(("2", "1"), "all"), (("1", "2"), "maximal")])
def test_witnesses_decide_between_two_readings(tmp_path, database, choices, output):
    script = Script([MAXIMAL], [step("submit", FREQUENT)], [{"comparison": "", "choice": choice} for choice in choices])
    result, decision, _ = run(tmp_path, database, script)
    assert result.state == "COMPLETED" and result.spec["output"] == output
    assert decision[0]["arguments"]["witnesses"] and any("Only reading 2 shows a group of 1 item" in text
                                                         for text in script.asked)


@pytest.mark.parametrize("choices", [("1", "1"), ("neither", "neither")])
def test_without_a_clear_decision_the_user_is_asked(tmp_path, database, choices):
    script = Script([MAXIMAL], [step("submit", FREQUENT)], [{"comparison": "", "choice": choice} for choice in choices])
    result, _, _ = run(tmp_path, database, script)
    assert result.state == "REQUIRES_USER_INPUT" and "more than one way" in result.reason


def test_only_a_specification_that_passes_the_checks_can_be_submitted(tmp_path, database):
    script = Script([FREQUENT], [step("submit", spec("frequentPattern", minSup=3, maxPer=2)), step(
        "submit", spec("frequentPattern", minSup=4)), step("submit", FREQUENT)])
    result, _, _ = run(tmp_path, database, script)
    assert result.state == "COMPLETED"
    assert any("not accepted: frequentPattern has no threshold maxPer" in text for text in script.asked)
    assert any("no number 4 for minSup" in text for text in script.asked)


def test_the_stepwise_way_replaces_a_reading_that_cannot_be_run(tmp_path, database):
    script = Script([spec("frequentPattern", minSup=3, maxPer=2)], [step("submit", FREQUENT)])
    result, decision, _ = run(tmp_path, database, script)
    assert result.state == "COMPLETED" and decision[0]["result"]["chosen"] == "stepwise"


def test_an_invented_threshold_loses_against_the_question(tmp_path, database):
    script = Script([spec("frequentPattern", minSup=2)], [step("ask_user", spec("frequentPattern", missing=["minSup"]),
                                                               question="How often?")])
    result, decision, _ = run(tmp_path, database, script, "What is bought together often?")
    assert decision[0]["result"]["chosen"] == "missing" and result.spec["missing"] == ["minSup"]


def test_a_failure_of_the_stepwise_way_changes_nothing(tmp_path, database):
    script = Script([FREQUENT], [])
    result, _, ledger = run(tmp_path, database, script)
    assert result.state == "COMPLETED" and result.spec["parameters"] == {"minSup": 3}


def test_an_empty_result_is_named():
    assert "returns no pattern" in _deliberate.outcome({"patterns": {}, "columns": [], "of": 0})
    assert "none of them the conditions" in _deliberate.outcome({"patterns": {}, "columns": [], "of": 4})
