"""The intent step of the chat: what a message asks for, the facts for it, and the check of the answer."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from PAMI.chat import _conversation, _intent, _tools
from test_chat import add, chat, models, noModels, service, store  # noqa: F401 - fixtures

pytestmark = pytest.mark.pami_group("general")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def enabled(withoutIntent, monkeypatch):
    monkeypatch.setattr(_intent, "ENABLED", True)


def reading(kind, *parts, search=()):
    return json.dumps({"kind": kind, "parts": list(parts), "search": list(search)})


NONE = '{"faults": []}'


# ---- reading

@pytest.mark.parametrize("reply, kind", [
    (reading("explain", "a"), "explain"), ("Here it is:\n```json\n" + reading("lookup") + "\n```", "lookup"),
    ("no JSON", None), ('{"kind": "dance"}', None), ("{broken {", None)])
def test_a_reply_is_read_or_ignored(reply, kind):
    found = _intent.read(lambda prompt: reply, "What is a closed pattern?")
    assert (found and found["kind"]) == kind


def test_a_wish_for_code_without_a_dataset_is_about_code():
    reply = lambda prompt: reading("data", "a program")
    assert _intent.read(reply, "Write Python code that mines data.csv")["kind"] == "code"
    assert _intent.read(reply, "Write Python code that mines data.csv", ["D1 (data.csv)"])["kind"] == "data"
    code = lambda prompt: reading("code", "a run")
    assert _intent.read(code, "Now run it again with a minSup of 100.", ["D1 (data.csv)"])["kind"] == "data"
    assert _intent.read(code, "Give me the Python code for this run.", ["D1 (data.csv)"])["kind"] == "code"


def test_the_reader_knows_what_the_chat_has():
    asked = []
    _intent.read(lambda prompt: asked.append(prompt) or reading("data"), "Which are the strongest?", ["D1 (a.csv)"], "user: hello",
                 ["book.pdf"], ["R1 (FPGrowth on D1)"])
    assert all(word in asked[0] for word in ("D1 (a.csv)", "user: hello", "book.pdf", "Results of this chat: R1"))
    found = {"kind": "explain", "parts": ["a"]}
    assert "this note is mistaken" in _intent.note(found, "", True) and "mistaken" not in _intent.note(found, "")


@pytest.mark.parametrize("text, runs, kind", [
    ("Do these patterns hold in the whole period?", ["R1 (FPGrowth on D1)"], "data"), ("Do these patterns hold?", [], "explain"),
    ("What is a closed pattern?", ["R1 (FPGrowth on D1)"], "explain")])
def test_a_question_on_these_patterns_is_about_the_result(text, runs, kind):
    assert _intent.read(lambda prompt: reading("explain", "a"), text, ["D1 (a.csv)"], runs=runs)["kind"] == kind


def test_the_reading_is_short():
    found = _intent.read(lambda prompt: reading("explain", *["p" * 999] * 30, 5, "", search=["s"] * 9), "x")
    assert len(found["parts"]) == 8 and len(found["parts"][0]) == 300 and len(found["search"]) == 3


# ---- facts

@pytest.mark.parametrize("text, families, unknown", [
    ("Which module handles 'subgraphMining' tasks?", ["subgraphMining"], []),
    ("partial periodic pattern in multiple time series", ["partialPeriodicPatternInMultipleTimeSeries"], []),
    ("fuzzy georeferenced frequent patterns", ["fuzzyGeoreferencedFrequentPattern"], []),
    ("the 'quantumFrequentPattern' family", ["frequentPattern"], ["quantumFrequentPattern"]),
    ("Find patterns in my file.", [], [])])
def test_the_names_of_a_message(text, families, unknown):
    found = _intent.named(text)
    assert (found[0], found[2]) == (families, unknown)


@pytest.mark.parametrize("text, wanted", [
    ("What licence does PAMI have?", "AGPL-3.0-or-later"),
    ("Write code that generates a synthetic transactional database", "from PAMI.extras.syntheticDataGenerator.TransactionalDatabase import"),
    ("Which dbStats method prints the statistics?", ".printStats("),
    ("Convert a csv file to Parquet", "PAMI.extras.convert.CSV2Parquet"),
    ("What does the 'quantumFrequentPattern' family do?", "PAMI has no family, module or class with the name quantumFrequentPattern"),
    ("How do I run RPGrowth from the terminal?", "What python -m PAMI.recurringPattern.basic.RPGrowth prints")])
def test_the_facts_hold_what_is_asked(text, wanted):
    facts = _intent.lookup({"kind": "code", "parts": [], "search": [text]}, text)
    assert wanted in facts and len(facts) <= _intent._LOOKED_UP + 100


def test_every_family_has_a_card_with_modules_that_exist():
    from PAMI._families import FAMILIES
    for family in FAMILIES:
        card = _intent._card(family)
        assert f"PAMI.{family}." in card and not _intent.wrongNames(card), family


def test_the_guides_are_up_to_date():
    done = subprocess.run([sys.executable, str(ROOT / "tools" / "docs" / "assistant_guides.py"), "--check"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# ---- the answer

def test_names_that_do_not_exist_are_found():
    good = "PAMI.frequentPattern.basic.FPGrowth.FPGrowth, PAMI.extras.dbStats and PAMI.frequentPattern.basic."
    assert _intent.wrongNames(good) == []
    assert _intent.wrongNames("from PAMI.frequentPattern.FPGrowth import x") == [
        "PAMI.frequentPattern.FPGrowth does not exist; the module is PAMI.frequentPattern.basic.FPGrowth"]


def test_code_that_cannot_work_is_found():
    start = "```python\nfrom PAMI.frequentPattern.basic.FPGrowth import FPGrowth\nimport sys\n"
    good = start + "miner = FPGrowth('a.csv', minSup=2, sep=',')\nminer.mine()\nminer.save('b.txt')\nsys.exit()\n```"
    assert _intent.codeFaults(good) == [] and _intent.codeFaults("no code") == []
    module = "```python\nfrom PAMI.frequentPattern.basic import FPGrowth as alg\nobj = alg.FPGrowth('a', minSup=2)\nobj.mine()\n```"
    assert _intent.codeFaults(module) == []
    assert "no parameter minimum" in _intent.codeFaults(good.replace("minSup", "minimum"))[0]
    assert "no method run" in _intent.codeFaults(good.replace("miner.mine()", "miner.run()"))[0]
    assert "no method run" in _intent.codeFaults(module.replace("obj.mine()", "obj.run()"))[0]
    assert "syntax error" in _intent.codeFaults("```python\nfor x in\n```")[0]


def test_code_is_read_and_not_executed(tmp_path):
    target = tmp_path / "x"
    _intent.codeFaults(f"```python\nfrom PAMI.extras.dbStats.TransactionalDatabase import TransactionalDatabase\nopen({str(target)!r}, 'w')\n```")
    assert not target.exists()


@pytest.mark.parametrize("text, value", [("min(0.7, 0.5) + min(0.19, 0.54)", 0.69), ("2**3 - 1", 7), ("55 * 3 >= 100", True),
                                         ("sum([1, 2]) / 2", 1.5), ("0.1 + 0.2", 0.3)])
def test_calculate(text, value):
    assert _intent.calculate(text) == value


@pytest.mark.parametrize("text", ["__import__('os')", "9**9**9", "10**9999", "(1).real", "[1]*10**9", "'a'*3", "open('x')", "1/0", "", "(" * 500,
                                  "(-1)**0.5", "comb(10**6, 5)", "min()", "[i for i in [1]]", "1" * 3000])
def test_calculate_refuses_everything_else(text):
    with pytest.raises(ValueError):
        _intent.calculate(text)


def test_the_tool_calculate(chat):  # noqa: F811
    assert json.loads(_tools.call(chat, "calculate", {"expression": "1+1"})[0])["value"] == 2
    assert _tools.call(chat, "calculate", {"expression": "import os"})[1]


# ---- the turn

def test_a_turn_with_facts_and_without_faults(chat, models, service):  # noqa: F811
    service.replies += [reading("lookup", "the licence"), "AGPL-3.0-or-later.", NONE]
    events = list(_conversation.answer(chat, models, "What licence does PAMI have?"))
    user, reply = chat.data["messages"]
    assert events[-1]["type"] == "end" and reply["content"] == "AGPL-3.0-or-later." and user["shown"] == "What licence does PAMI have?"
    assert user["intent"]["kind"] == "lookup" and "AGPL" in user["content"] and not service.replies
    assert not service.requests[0][0].get("tools") and service.requests[1][0]["tools"]


def test_a_fault_is_corrected_once(chat, models, service):  # noqa: F811
    service.replies += [reading("lookup", "the module"), "Use PAMI.frequentPattern.FPGrowth.", NONE, "Use PAMI.frequentPattern.basic.FPGrowth."]
    events = list(_conversation.answer(chat, models, "Which module is FPGrowth in?"))
    last = chat.data["messages"][-1]
    assert last["content"] == "Use PAMI.frequentPattern.basic.FPGrowth." and "does not exist" in last["faults"][0]
    assert len(chat.data["messages"]) == 2
    kinds = [event["type"] for event in events]
    assert kinds.index("restart") == len(kinds) - 3


@pytest.mark.parametrize("bad", ["", [("get_dataset", {"dataset": "D1"})], 500, "Use PAMI.a.B and PAMI.c.D."])
def test_a_bad_correction_is_not_taken(chat, models, service, bad):  # noqa: F811
    service.replies += [reading("lookup"), "Use PAMI.frequentPattern.FPGrowth.", NONE, bad]
    events = list(_conversation.answer(chat, models, "Which module is FPGrowth in?"))
    assert events[-1]["type"] == "end" and chat.data["messages"][-1]["content"] == "Use PAMI.frequentPattern.FPGrowth."


@pytest.mark.parametrize("first", ["no JSON", 500, reading("talk")])
def test_the_turn_goes_on_without_the_step(chat, models, service, first):  # noqa: F811
    service.replies += [first, "Good."]
    list(_conversation.answer(chat, models, "Hello"))
    assert [message["content"] for message in chat.data["messages"]] == ["Hello", "Good."] and not service.replies


def test_work_without_a_dataset_is_told_what_is_missing(chat, models, service):  # noqa: F811
    service.replies += [reading("data", "patterns"), "Which file?"]
    list(_conversation.answer(chat, models, "Find patterns in my file."))
    first = chat.data["messages"][0]
    assert "no dataset, document or result yet" in first["note"] and first["content"].endswith("Find patterns in my file.")
    assert "Facts" not in first["note"] and not service.replies


def test_an_empty_reply_is_asked_for_once_more(chat, models, service):  # noqa: F811
    service.replies += [reading("talk"), "", "Good."]
    events = list(_conversation.answer(chat, models, "Hello"))
    assert events[-1]["type"] == "end" and [item["content"] for item in chat.data["messages"]] == ["Hello", "Good."]
    service.replies += [reading("talk"), "", ""]
    events = list(_conversation.answer(chat, models, "Hello"))
    assert events[-1]["type"] == "error" and "empty answer" in events[-1]["text"] and len(chat.data["messages"]) == 2


def test_the_family_that_the_reader_names_gives_the_facts():
    reply = json.dumps({"kind": "calculate", "parts": ["profit"], "search": [], "family": "highUtilityPattern"})
    text = "Did the bundle earn 100 dollars? T1=22, T2=57."
    facts = _intent.lookup(_intent.read(lambda prompt: reply, text), text)
    assert "PAMI.highUtilityPattern.basic.EFIM" in facts and "quantity there times its unit profit" in facts
    assert _intent.read(lambda prompt: reply.replace("highUtilityPattern", "wishPattern"), text)["family"] is None
    named = _intent.lookup(_intent.read(lambda prompt: reply, text), "What is a fuzzy frequent pattern?")
    assert "Family fuzzyFrequentPattern" in named and "Family highUtilityPattern" not in named


def test_a_check_that_never_ends_is_given_up(chat, models, service):  # noqa: F811
    service.replies += [reading("explain", "a"), "Good.", '{"faults": ["' + "Is it right? Yes. " * 400 + '"]}']
    events = list(_conversation.answer(chat, models, "What is a closed pattern?"))
    assert events[-1]["type"] == "end" and chat.data["messages"][-1]["content"] == "Good." and not service.replies


def test_what_is_right_is_no_fault():
    reply = json.dumps({"faults": ["The name is short, but this is acceptable.", "The threshold is missing.", "Thus no serious fault is found."]})
    found = {"kind": "explain", "parts": ["a"]}
    assert _intent.problems(lambda prompt: reply, found, "x", "", "A draft.") == ["The threshold is missing."]


def test_the_layout_of_the_website_is_no_fact():
    facts = _intent.lookup({"kind": "explain", "parts": [], "search": ["kinds of patterns in temporal databases"]}, "Which kinds are there?")
    assert "grid-item-card" not in facts and ":link-type:" not in facts


def test_the_numbers_of_the_facts_are_not_those_of_the_user(chat, models, service):  # noqa: F811
    message = {"role": "user", "content": "[PAMI note: 777]\n\nIs it 5?", "note": "[PAMI note: 777]\n\n"}
    from PAMI.agent import _explain
    from PAMI.chat import _mining
    assert "777" not in message["content"].replace(message["note"], "") and _explain.numbersIn("Is it 5?")
    assert 'message.get("note")' in Path(_mining.__file__).read_text(encoding="utf-8")
