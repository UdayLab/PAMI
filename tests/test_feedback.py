"""PAMI.feedback: when it asks, what it says to GitHub, and that it never disturbs anybody."""

import json
import os
import pty
import subprocess
import sys
from urllib.parse import parse_qs, urlsplit

import pytest

from PAMI import _feedbackHook, feedback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "cache"))
    for name in ("CI", "PAMI_FEEDBACK", "DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(feedback, "_open", lambda link: False)
    return tmp_path / "cache" / "feedback.json"


def _said(*answers):
    answers, written = list(answers), []
    return (lambda question="": answers.pop(0)), (lambda *text: written.append(" ".join(text))), written


def test_it_asks_after_three_runs_and_then_once_in_thirty_days(cache, monkeypatch):
    assert [feedback.due() for _ in range(8)] == [False, False, True] + [False] * 5
    state = json.loads(cache.read_text())
    cache.write_text(json.dumps(dict(state, asked=state["asked"] - 31 * 86400)))
    assert feedback.due()
    feedback.never()
    cache.write_text(json.dumps(dict(json.loads(cache.read_text()), asked=0, runs=9)))
    assert not feedback.due()


@pytest.mark.parametrize("name, value", [("PAMI_FEEDBACK", "off"), ("CI", "true")])
def test_it_can_be_switched_off(cache, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    assert not any(feedback.due() for _ in range(5)) and not cache.exists()


def test_without_a_memory_or_with_a_broken_one_it_does_not_fail(cache, monkeypatch, tmp_path):
    cache.parent.mkdir(parents=True)
    for text in ("no json", "[]", '{"runs": null}'):
        cache.write_text(text)
        assert not feedback.due()
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "file"))
    assert not any(feedback.due() for _ in range(5))


def test_the_page_holds_the_answer_and_nothing_of_the_user():
    link = urlsplit(feedback.address("good", "Fast & simple? Yes #1 \u00fc", "PAMI.gui"))
    found = {name: values[0] for name, values in parse_qs(link.query).items()}
    assert link.netloc == "github.com" and set(found) == {"template", "title", "rating", "comment", "system"}
    assert found["comment"] == "Fast & simple? Yes #1 \u00fc" and found["rating"] == "good"
    assert os.path.expanduser("~") not in str(found)
    assert len(feedback.address("bad", "x" * 99999)) < 8000
    with pytest.raises(ValueError):
        feedback.address("excellent")


def test_the_fields_are_those_of_the_form():
    form = open(os.path.join(ROOT, ".github", "ISSUE_TEMPLATE", feedback.TEMPLATE), encoding="utf-8").read()
    assert all(f"id: {name}\n" in form for name in ("rating", "comment", "system"))


def test_an_answer_can_be_skipped_or_refused_for_ever(cache):
    for answer in ("", "no", "7"):
        read, write, written = _said(answer)
        assert feedback.give(read=read, write=write) is None and written == []
    read, write, _ = _said("3", "more examples")
    assert "rating=good&comment=more+examples" in feedback.give(read=read, write=write)
    read, write, _ = _said("never")
    assert feedback.give(read=read, write=write) is None and json.loads(cache.read_text())["off"]

    def leave(question):
        raise EOFError
    assert feedback.give(read=leave, write=lambda *text: None) is None


def test_nobody_is_asked_without_a_terminal(cache):
    def refuse(*arguments):
        raise AssertionError("asked")
    for _ in range(5):
        feedback.afterRun(read=refuse, write=refuse)
    assert not cache.exists()


def test_only_algorithms_in_a_terminal_are_watched(monkeypatch):
    registered = []
    monkeypatch.setattr(_feedbackHook.atexit, "register", lambda *call: registered.append(call))
    for command in (["python", "script.py"], ["python", "-m", "pytest"], ["python", "-m", "PAMI.chat"], ["python", "-m"],
                    ["python", "-m", "PAMI.extras.dbStats.TransactionalDatabase", "a"]):
        monkeypatch.setattr(sys, "orig_argv", command)
        _feedbackHook.watch()
    assert registered == []
    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "PAMI.frequentPattern.basic.FPGrowth", "a", "b", "3"])
    _feedbackHook.watch()
    assert len(registered) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="needs a pseudo-terminal")
@pytest.mark.parametrize("module, values", [("frequentPattern.basic.FPGrowth", ["2"]),
                                            ("periodicFrequentPattern.basic.PFECLAT", ["2", "3"])])
def test_a_program_in_a_terminal_asks_at_its_end(tmp_path, module, values):
    data, output = tmp_path / "d.txt", tmp_path / "o.txt"
    data.write_text("1\ta\tb\n2\ta\tb\n3\ta\n")
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "feedback.json").write_text('{"runs": 5, "asked": 0}')
    here, there = pty.openpty()
    environment = dict(os.environ, PYTHONPATH=ROOT, PYTHONDONTWRITEBYTECODE="1")
    process = subprocess.Popen([sys.executable, "-m", f"PAMI.{module}", str(data), str(output), *values], stdin=there,
                               stdout=there, stderr=there, env=environment, cwd=tmp_path)
    os.write(here, b"\n")
    assert process.wait(60) == 0 and output.exists()
    os.close(there)
    assert b"How well does PAMI work" in os.read(here, 100000)
    os.close(here)


def test_the_window_asks_when_it_is_due_and_returns_the_page():
    from PAMI.gui._server import _Handler

    assert [_Handler._feedback({})["ask"] for _ in range(4)] == [False, False, True, False]
    found = _Handler._feedback({"rating": "fine"})
    assert "rating=fine" in found["address"] and "PAMI.gui" in found["address"].replace("%2E", ".") and "public" in found["note"]
    assert _Handler._feedback({"never": True}) == {}
