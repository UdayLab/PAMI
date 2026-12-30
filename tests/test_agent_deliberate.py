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

    def __init__(self, direct, steps, choices=(), traces=(), probes=()):
        self.direct, self.steps, self.choices, self.asked = list(direct), list(steps), list(choices), []
        self.traces, self.probes = list(traces), list(probes)

    def structured(self, messages, schema, system=None, maxTokens=4096):
        self.asked.append(messages[-1]["content"])
        properties = schema["properties"]
        if set(properties) == {"conditions"}:            # by default every condition has its place
            return self.traces.pop(0) if self.traces else {"conditions": []}
        if "quote" in properties:                        # by default the case confirms the output
            return {"quote": "", "answer": self.probes.pop(0) if self.probes else "no"}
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
    result, _, ledger = run(tmp_path, database, script)
    assert result.state == "COMPLETED" and result.spec["output"] == output
    assert all(entry["arguments"]["witnesses"] for entry in ledger if entry["action"] == "judge") and any("Only reading 2 shows a group of 1 item" in text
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


def test_a_condition_without_a_place_is_added(tmp_path, database):
    longer = dict(FREQUENT, conditions={"minLength": 2})

    class Corrected(Script):
        def structured(self, messages, schema, system=None, maxTokens=4096):
            if "have no place in it" in messages[-1]["content"]:
                return longer
            return super().structured(messages, schema, system, maxTokens)

    script = Corrected([FREQUENT], [step("submit", FREQUENT)],
                       [{"comparison": "", "choice": "2"}, {"comparison": "", "choice": "1"}],
                       [{"conditions": [{"quote": "pairs and larger", "place": "nowhere"}]}])
    result, decision, _ = run(tmp_path, database, script, "The frequent sets of 3 receipts, pairs and larger")
    assert result.state == "COMPLETED" and result.spec["conditions"] == {"minLength": 2}
    assert decision[-1]["result"]["chosen"] == "corrected"


@pytest.mark.parametrize("answer, output", [("yes", "closed"), ("no", "maximal")])
def test_a_case_decides_between_closed_and_maximal(tmp_path, database, answer, output):
    script = Script([MAXIMAL], [step("submit", MAXIMAL)], probes=[answer])
    result, _, ledger = run(tmp_path, database, script)
    assert result.state == "COMPLETED" and result.spec["output"] == output
    assert [entry for entry in ledger if entry["action"] == "probe"]


def test_the_case_is_a_closed_pattern_with_a_larger_one():
    closed = {"patterns": {("a",): [9], ("a", "b"): [5], ("a", "b", "c"): [2]}, "columns": ["support"]}
    assert _deliberate.lostGroup(closed) == (("a", "b"), ("a", "b", "c"))
    assert _deliberate.lostGroup({"patterns": {("a",): [9], ("b",): [5]}, "columns": ["support"]}) is None


def test_a_number_without_a_place_is_a_question_and_no_answer(tmp_path, database):
    script = Script([FREQUENT], [step("submit", FREQUENT)])
    result, _, _ = run(tmp_path, database, script, "Sets in at least 3 receipts, and at most 240 of something")
    assert result.state == "REQUIRES_USER_INPUT" and "has the number 240" in result.reason


def test_the_term_of_the_request_decides_without_a_case(tmp_path, database):
    script = Script([dict(FREQUENT, output="closed")], [step("submit", dict(FREQUENT, output="closed"))])
    result, _, ledger = run(tmp_path, database, script, "The maximal sets of 3 receipts")
    assert result.spec["output"] == "maximal" and not [entry for entry in ledger if entry["action"] == "probe"]


@pytest.mark.parametrize("request_, families", [
    ("Rain again within 6 hours, 380 times", {"partialPeriodicPattern"}), ("periodic-frequent patterns, 380 and 6", set()),
    ("minSup = 380, maxPer = 6", set())])
def test_the_rivals_differ_in_one_threshold(request_, families):
    periodic = {"family": "periodicFrequentPattern", "output": "closed", "parameters": {"minSup": 380, "maxPer": 6}}
    found = _deliberate.rivals(periodic, request_)
    assert {one["family"] for one in found} == families
    assert all(one["parameters"] == {"minPS": 380, "maxPer": 6} for one in found)


@pytest.mark.parametrize("choices, family", [(("2", "1"), "partialPeriodicPattern"), (("1", "1"), "periodicFrequentPattern")])
def test_the_nearest_definition_is_tested_with_patterns(tmp_path, monkeypatch, choices, family):
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("PAMI_ACCEPT_TERMS", "yes")
    path = tmp_path / "rain.txt"
    path.write_text("".join(f"{t}\ta{'' if t % 2 else chr(9) + 'b'}{chr(9) + 'c' if t < 6 else ''}\n" for t in range(1, 21)))
    periodic = spec("periodicFrequentPattern", minSup=4, maxPer=3)
    script = Script([periodic], [step("submit", periodic)], [{"comparison": "", "choice": choice} for choice in choices])
    result, _, _ = run(tmp_path, path, script, "Rain that comes back within 3 hours, 4 times or more")
    assert result.state == "COMPLETED" and result.spec["family"] == family, result.reason


def test_the_terminal_can_read_a_request_once(tmp_path, database, monkeypatch):
    import PAMI.agent
    from PAMI.agent.__main__ import main

    script = Script([FREQUENT], [])
    monkeypatch.setattr(PAMI.agent, "OpenAICompatibleProvider", lambda url, model: script)
    assert main(["--database", str(database), "Sets in at least 3 receipts", "--url", "http://127.0.0.1:1", "--autonomy",
                 "full", "--read-once", "--folder", str(tmp_path / "e")]) == 0
    assert script.asked and not any("Work in steps" in text for text in script.asked)


# ---- the user decides between two readings

def ask(tmp_path, database, script, answer, autonomy="semi"):
    asked, plans = [], []
    agent = PAMIAgent(provider=script, policy=Policy(autonomy=autonomy), folder=tmp_path / "e",
                      approve=lambda request: plans.append(request["summary"]) or True,
                      choose=lambda question: asked.append(question) or answer)
    return agent.run("What is bought together in at least 3 receipts?", database=str(database)), asked, plans


@pytest.mark.parametrize("answer, output", [(1, "maximal"), (2, "all")])
def test_the_user_chooses_with_patterns_that_only_one_reading_returns(tmp_path, database, answer, output):
    script = Script([MAXIMAL], [step("submit", FREQUENT)])
    result, asked, plans = ask(tmp_path, database, script, answer)
    assert result.state == "COMPLETED" and result.spec["output"] == output
    assert not any("The request was read in two ways" in text for text in script.asked)         # no model has to judge
    assert len(asked) == 1 and len(asked[0]["options"]) == 2 and asked[0]["numbers"] == [2, 5]
    assert {tuple(case["items"]) for case in asked[0]["cases"]} <= {("bread",), ("butter",), ("milk",)}
    text = _deliberate.questionText(asked[0])
    assert "1. frequentPattern, output maximal" in text and "is only in the answer to reading 2" in text
    assert "You will get: frequentPattern, output " + output in plans[-1]                       # the plan in words


def test_a_user_who_is_not_sure_leaves_the_decision_to_the_model(tmp_path, database):
    script = Script([MAXIMAL], [step("submit", FREQUENT)], [{"comparison": "", "choice": c} for c in ("2", "1")])
    result, asked, _ = ask(tmp_path, database, script, None)
    assert len(asked) == 1 and result.spec["output"] == "all"


def test_nobody_is_asked_in_the_mode_full_or_if_the_readings_agree(tmp_path, database):
    script = Script([MAXIMAL], [step("submit", FREQUENT)], [{"comparison": "", "choice": c} for c in ("2", "1")])
    assert ask(tmp_path, database, script, 1, "full")[1] == []
    assert ask(tmp_path, database, Script([FREQUENT], [step("submit", FREQUENT)]), 1)[1] == []


def test_the_terminal_asks_for_a_reading(monkeypatch, capsys):
    from PAMI.agent import _agent
    question = _deliberate.question(["first", "second"])
    monkeypatch.setattr("sys.stdin", type("Terminal", (), {"isatty": lambda self: True})())
    for typed, expected in (("2", 2), ("", None), ("3", None)):
        monkeypatch.setattr("builtins.input", lambda prompt, typed=typed: typed)
        assert _agent.terminalChoice(question) == expected
    assert "2. second" in capsys.readouterr().out
    monkeypatch.setattr("sys.stdin", None)
    assert _agent.terminalChoice(question) is None
