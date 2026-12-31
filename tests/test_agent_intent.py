"""The intent record, the examples of the nearest other meanings, and the confirmation by the user."""
import json

import pytest

from PAMI.agent import PAMIAgent, Policy, _agent, _intent, _understand
from test_agent_deliberate import Script, database, spec, step  # noqa: F401 - database is a fixture

pytestmark = pytest.mark.pami_group("general")

REQUEST = "Which articles are bought together in at least 3 receipts?"


def reading(family="frequentPattern", output="all", conditions=None, missing=(), **parameters):
    return {"family": family, "output": output, "parameters": parameters, "conditions": conditions, "missing": list(missing)}


def status(found):
    return {(row["place"] or row["quote"]): row["status"] for row in found}


# ---- the record: software checks what a model proposes

def test_a_condition_is_expressed_only_with_words_and_the_number_of_the_request():
    rows = [{"quote": "at least 3 receipts", "place": "threshold minSup"}]
    assert status(_intent.record(reading(minSup=3), rows, REQUEST)) == {"threshold minSup": "expressed"}
    found = _intent.record(reading(minSup=4), rows, REQUEST)
    assert {row["status"] for row in found} == {"other value", "not stated", "not expressed"}


def test_words_that_are_not_in_the_request_prove_nothing():
    rows = [{"quote": "groups of at least two articles", "place": "condition minLength"},
            {"quote": "at least 3 receipts", "place": "threshold minSup"}]
    bad = reading(minSup=3, conditions={"minLength": 2})
    assert status(_intent.record(bad, rows, REQUEST))["condition minLength"] == "not stated"
    assert _intent.additions(bad, rows, REQUEST) == ["condition minLength = 2"]
    assert _intent.additions(bad, [], REQUEST) == []                     # without a model, it cannot be told


@pytest.mark.parametrize("request_, value", [("in 5% of the receipts", 0.05), ("in 1,000 receipts", 1000),
                                             ("in 0.05 of all receipts", 0.05)])
def test_a_stated_number_needs_no_model(request_, value):
    assert status(_intent.record(reading(minSup=value), None, request_)) == {"threshold minSup": "expressed"}


def test_what_the_request_says_and_the_specification_lacks_is_named():
    rows = [{"quote": "without beer", "place": "nowhere"}, {"quote": "Our shop is small", "place": "remark"}]
    found = _intent.record(reading(minSup=3), rows, "Our shop is small. Sets in 3 receipts without beer, in 7 weeks")
    assert status(found) == {"without beer": "not expressed", "Our shop is small": "remark", "threshold minSup": "expressed",
                             "7": "not expressed"}
    text = "\n".join(_intent.recordText(found))
    assert '"without beer": NOT EXPRESSED' in text and '"7": NOT EXPRESSED' in text


def test_the_numbers_of_a_correction_replace_those_of_the_request():
    corrected = REQUEST + _intent.CORRECTION + "I meant 4 receipts"
    assert _understand.unused(reading(minSup=4), corrected) == []
    assert _understand.unused(reading(minSup=3), corrected) == ["4"]
    assert _understand.unused(reading(minSup=3), REQUEST + _intent.CORRECTION + "only the largest groups") == []


# ---- everyday words

def test_every_family_and_output_has_a_summary():
    for family, item in _understand.menu().items():
        for output, names in item["thresholds"].items():
            values = {name: 0.5 if name.startswith("min") else 3 for name in names}
            text = _intent.summary(reading(family, output, **values))
            assert "you have not said" not in text and "None" not in text, (family, output, text)
            assert text != _intent.summary(reading(family, "maximal" if output != "maximal" else "all", **values))


def test_the_summary_uses_no_technical_name_and_tells_the_outputs_apart():
    texts = [_intent.summary(reading("periodicFrequentPattern", output, minSup=3, maxPer=5))
             for output in ("all", "closed", "maximal")]
    assert len(set(texts)) == 3
    assert not any(word in text for text in texts for word in ("minSup", "maxPer", "periodicFrequentPattern"))
    assert all("at least 3 lines" in text and "5 time units" in text for text in texts)


def test_the_summary_names_conditions_and_missing_values():
    text = _intent.summary(reading("periodicFrequentPattern", minSup=0.25, missing=["maxPer"], conditions={"minLength": 2}))
    assert "25% of the lines" in text and "(you have not said maxPer)" in text and "2 items" in text


# ---- the examples

def test_an_example_is_in_one_of_the_two_answers_only():
    result = lambda *sets: {"patterns": {items: [value] for items, value in sets}, "columns": ["pattern", "support"], "of": 3}
    mine, closed = result((("a",), 5), (("b",), 3), (("a", "b"), 3)), result((("a",), 5), (("a", "b"), 3))
    found = _intent.examples(mine, [(reading(output="closed", minSup=3), closed)])
    assert [(case["items"], case["shown"]) for case in found] == [(["b"], True)]
    found = _intent.examples(closed, [(reading(minSup=3), mine)])
    assert [(case["items"], case["shown"]) for case in found] == [(["b"], False)] and "will NOT be shown" in found[0]["text"]
    assert _intent.examples(mine, [(reading(minSup=3), mine)]) == []


def test_the_neighbours_differ_in_one_respect():
    names = [(other["family"], other["output"]) for other in _intent.neighbours(
        reading("correlatedPattern", minSup=3, minAllConf=0.5), "work done together")]
    assert ("relativeFrequentPattern", "all") in names
    names = [(other["family"], other["output"]) for other in _intent.neighbours(reading(minSup=3), "x")]
    assert names == [("frequentPattern", "closed"), ("frequentPattern", "maximal")]


# ---- the confirmation

FREQUENT, MAXIMAL = spec("frequentPattern", minSup=3), spec("frequentPattern", "maximal", minSup=3)


def ask(tmp_path, database, script, replies, autonomy="semi", request=REQUEST, **policy):  # noqa: F811
    asked, replies = [], list(replies)
    agent = PAMIAgent(provider=script, policy=Policy(autonomy=autonomy, **policy), folder=tmp_path / "e",
                      approve=lambda gate: True, confirm=lambda question: asked.append(question) or replies.pop(0))
    return agent.run(request, database=str(database)), asked


def test_the_user_sees_the_reading_in_everyday_words_with_patterns(tmp_path, database):  # noqa: F811
    result, asked = ask(tmp_path, database, Script([FREQUENT], [step("submit", FREQUENT)]), [True])
    assert result.state == "COMPLETED" and len(asked) == 1 and asked[0]["number"] == 5
    assert "at least 3 lines" in asked[0]["summary"]
    text = _intent.questionText(asked[0])
    assert "will be shown" in text and "Is this what you want?" in text and "Please check" not in text
    assert status(result.extra["intent"]) == {"threshold minSup": "expressed"}
    assert "## Intent" in open(result.report).read()


def test_a_correction_changes_the_reading_and_is_confirmed_again(tmp_path, database):  # noqa: F811
    script = Script([FREQUENT, FREQUENT, MAXIMAL], [step("submit", FREQUENT), step("submit", MAXIMAL)])
    result, asked = ask(tmp_path, database, script, ["Only the largest groups, please", True])
    assert result.state == "COMPLETED" and result.spec["output"] == "maximal" and len(asked) == 2
    assert any("The correction prevails: Only the largest groups" in text for text in script.asked)
    ledger = [json.loads(line) for line in result.experiment.path("ledger.jsonl").read_text().splitlines()]
    assert [entry["result"]["reply"] for entry in ledger if entry["action"] == "confirmation"] == [
        "Only the largest groups, please", True]


def test_after_two_corrections_the_agent_stops_and_does_not_guess(tmp_path, database):  # noqa: F811
    script = Script([FREQUENT], [step("submit", FREQUENT)] * 3)
    result, asked = ask(tmp_path, database, script, ["no"] * 3)
    assert result.state == "REQUIRES_USER_INPUT" and len(asked) == 3 and "after 2 corrections" in result.reason


def test_a_reading_that_the_user_has_corrected_is_not_accepted_again(tmp_path, database):  # noqa: F811
    # the model repeats the rejected reading once, is told what it means, and then changes it
    closed = spec("frequentPattern", "closed", minSup=3)
    script = Script([MAXIMAL, MAXIMAL, MAXIMAL, closed, closed], [step("submit", MAXIMAL), step("submit", MAXIMAL),
                                                                 step("submit", closed)])
    result, asked = ask(tmp_path, database, script, ["Leave out a group only if a larger one is in as many receipts", True])
    assert result.state == "COMPLETED" and result.spec["output"] == "closed" and len(asked) == 2
    told = [text for text in script.asked if "the user has read this specification" in text]
    assert told and all("exactly as many lines" in text for text in told)


def test_the_user_settles_what_the_model_cannot(tmp_path, database, monkeypatch):  # noqa: F811
    # the request has a number that no specification uses: the user is told so, and without a user the agent stops
    text = "Which articles are bought together in at least 3 receipts within 9 weeks?"
    one = spec("frequentPattern", minSup=3)
    script = lambda: Script([one] * 6, [step("submit", one)] * 6)
    result, asked = ask(tmp_path, database, script(), [True], request=text)
    assert result.state == "COMPLETED" and len(asked) == 1
    assert any(row["quote"] == "9" and row["status"] == "not expressed" for row in asked[0]["record"])
    monkeypatch.setattr("sys.stdin", None)              # the function for the terminal, but no terminal
    alone = PAMIAgent(provider=script(), policy=Policy(autonomy="semi"), confirm=_agent.terminalConfirm)
    assert not alone._confirms()
    assert not PAMIAgent(provider=script(), policy=Policy(autonomy="full"), confirm=lambda asked: True)._confirms()


@pytest.mark.parametrize("autonomy, policy", [("full", {}), ("semi", {"confirm": False})])
def test_nobody_is_asked_without_a_user(tmp_path, database, autonomy, policy):  # noqa: F811
    result, asked = ask(tmp_path, database, Script([FREQUENT], [step("submit", FREQUENT)]), [], autonomy, **policy)
    assert result.state == "COMPLETED" and asked == [] and result.extra["intent"]


def test_a_given_specification_needs_no_confirmation(tmp_path, database):  # noqa: F811
    asked = []
    result = PAMIAgent(approve=lambda gate: True, confirm=asked.append, folder=tmp_path / "e").run(
        database=str(database), spec={"family": "frequentPattern", "parameters": {"minSup": 3}})
    assert result.state == "COMPLETED" and asked == [] and "intent" not in result.extra


def test_no_item_of_the_database_is_shown_to_the_model(tmp_path, database):  # noqa: F811
    script = Script([FREQUENT], [step("submit", FREQUENT)])
    _, asked = ask(tmp_path, database, script, [True])
    assert asked[0]["examples"] and not any(name in text for text in script.asked for name in ("bread", "butter", "jam"))


def test_a_restriction_without_words_in_the_request_is_left_out(tmp_path, database):  # noqa: F811
    limited = dict(FREQUENT, conditions={"minLength": 2})
    trace = {"conditions": [{"quote": "at least 3 receipts", "place": "threshold minSup"}]}
    script = Script([limited, limited, FREQUENT], [step("submit", limited)],
                    [{"comparison": "", "choice": choice} for choice in ("2", "1")], [trace, trace])
    result, _ = ask(tmp_path, database, script, [], "full")
    assert not result.spec["conditions"]
    assert any("have no words in the request: condition minLength = 2" in text for text in script.asked)


def test_the_terminal_shows_the_reading(monkeypatch, capsys):
    from PAMI.agent import _agent
    asked = _intent.question(reading(minSup=3), [], [], 5)
    monkeypatch.setattr("sys.stdin", type("Terminal", (), {"isatty": lambda self: True})())
    for typed, expected in (("", True), ("yes", True), ("only the largest", "only the largest")):
        monkeypatch.setattr("builtins.input", lambda prompt, typed=typed: typed)
        assert _agent.terminalConfirm(asked) == expected
    assert "The answer has 5 groups." in capsys.readouterr().out
    monkeypatch.setattr("sys.stdin", None)
    assert _agent.terminalConfirm(asked) is True
