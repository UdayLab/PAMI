"""The questions of PAMI.agent: the terms of use, asked for once and never a condition of running it (AGPL-3.0), and
the permission to send data to a remote language model, without which nothing is sent."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

import PAMI
from PAMI.agent import ModelProvider, OpenAICompatibleProvider, PAMIAgent, Policy, _terms, acceptTerms, allowRemote
from PAMI.agent import registry, termsAccepted
from PAMI.agent.__main__ import main


@pytest.fixture
def database(tmp_path, monkeypatch):
    """The database of a user who has answered nothing, with an empty cache folder."""
    registry()                          # from the user's cache; an empty cache folder would make the test rebuild it
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "database.txt"
    path.write_text("a\tb\nc\n")
    return str(path)


class _Terminal:
    def __init__(self, interactive):
        self.isatty = lambda: interactive


@pytest.fixture
def terminal(monkeypatch):
    """terminal(answer) makes the input interactive with that answer, terminal(None) not interactive; returns the
    questions that were asked."""
    questions = []

    def use(answer):
        monkeypatch.setattr("sys.stdin", _Terminal(answer is not None))
        monkeypatch.setattr("builtins.input", lambda text: questions.append(text) or answer)
        return questions
    return use


class _Model(ModelProvider):
    """A provider that records what it is sent and answers with a family that does not exist."""

    def __init__(self, remote):
        self.remote, self.sent = remote, []

    def structured(self, messages, schema, system=None, maxTokens=4096):
        self.sent.append(messages)
        return {"family": "frequentPattern", "output": "all", "primary": "runtime", "parameters": [],
                "missing": ["minSup"]}


def _run(database, tmp_path, provider=None, **request):
    # an unknown family ends the run after the questions, when the specification is read
    agent = PAMIAgent(provider, Policy(autonomy="full", explore=False), lambda question: False, tmp_path / "experiments")
    return agent.run(database=database, **(request or {"spec": {"family": "none"}}))


@pytest.mark.parametrize("answer, accepted, asked", [("y", True, 1), ("YES", True, 1), ("", False, 1), ("n", False, 1),
                                                     (None, None, 0)])
def test_the_terms_are_asked_for_once_and_never_block(database, tmp_path, terminal, capsys, answer, accepted, asked):
    questions = terminal(answer)
    for _ in range(2):
        result = _run(database, tmp_path)
        assert "invalid specification" in result.reason             # the run went past the question
    assert len(questions) == asked and termsAccepted() is accepted
    assert (_terms.TERMS_VERSION in capsys.readouterr().out) is bool(asked)
    recorded = [e for e in result.experiment.ledger.entries if e["action"] == "terms"]
    assert recorded and recorded[0]["result"] == {"accepted": accepted}


def test_a_new_version_of_the_terms_is_asked_for_again(database, monkeypatch):
    assert json.loads(acceptTerms().read_text())["version"] == _terms.TERMS_VERSION and termsAccepted()
    acceptTerms(False)
    assert termsAccepted() is False
    monkeypatch.setattr(_terms, "TERMS_VERSION", "2999-01-01")
    assert termsAccepted() is None


@pytest.mark.parametrize("content", ["", "[]", "null", "{}", '{"version": "2026-12-27", "accepted": "yes"}'])
def test_a_damaged_record_is_no_answer(database, terminal, content):
    terminal(None)
    acceptTerms().write_text(content)
    allowRemote(_Model(True)).write_text(content)
    assert termsAccepted() is None and not _terms.mayUse(_Model(True))
    allowRemote(_Model(True))
    assert _terms.mayUse(_Model(True))


@pytest.mark.parametrize("answer", ["n", "", None])
def test_nothing_is_sent_to_a_remote_model_without_permission(database, tmp_path, terminal, answer):
    questions, model = terminal(answer), _Model(True)
    acceptTerms()                                                   # accepting the terms does not allow the sending
    result = _run(database, tmp_path, model, objective="find frequent patterns")
    assert result.state == "REQUIRES_USER_INPUT" and "nothing was sent" in result.reason
    assert "allowRemote('_Model')" in result.reason and "--family" in result.reason
    assert model.sent == [] and len(questions) == (answer is not None)


def test_a_remote_model_is_asked_for_once(database, tmp_path, terminal, capsys):
    questions, model = terminal("y"), _Model(True)
    acceptTerms()
    for _ in range(2):
        _run(database, tmp_path, model, objective="find frequent patterns")
    assert len(model.sent) == 4 and len(questions) == 1     # every request is read twice
    assert "not its rows" in " ".join(capsys.readouterr().out.split())
    assert termsAccepted()                                          # the answers do not overwrite each other


def test_a_local_model_needs_no_permission(database, tmp_path, terminal):
    questions, model = terminal(None), _Model(False)
    _run(database, tmp_path, model, objective="find frequent patterns")
    assert len(model.sent) == 2 and questions == []


@pytest.mark.parametrize("url, remote", [
    ("http://127.0.0.1:8080", False), ("http://localhost:11434/", False), ("http://[::1]:8080", False),
    ("localhost:8080", False), ("http://192.168.0.7:8080", True), ("https://models.example.org", True),
    ("http://localhost.example.org", True)])
def test_a_server_is_remote_unless_its_address_is_this_machine(url, remote):
    assert OpenAICompatibleProvider(url).remote is remote
    assert OpenAICompatibleProvider(url, remote=not remote).remote is not remote


def test_the_permission_is_for_one_server_and_holds_no_password(database, terminal):
    terminal(None)
    first = OpenAICompatibleProvider("http://user:secret@192.0.2.1:8080")
    record = allowRemote(first).read_text()
    assert "secret" not in record and "192.0.2.1:8080" in record
    assert _terms.mayUse(first) and not _terms.mayUse(OpenAICompatibleProvider("http://192.0.2.2:8080"))


def test_answers_recorded_at_the_same_time_are_all_kept(database, terminal):
    terminal(None)
    names = [f"Provider{number}" for number in range(24)]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda name: (allowRemote(name), acceptTerms()), names))
    allowed = {json.loads(path.read_text()).get("provider") for path in acceptTerms().parent.glob("remote-*.json")}
    assert allowed == set(names) and termsAccepted() and not list(acceptTerms().parent.glob("*.tmp"))


def test_a_request_to_this_machine_does_not_go_through_a_proxy(monkeypatch):
    received = {"server": [], "proxy": []}

    def serve(name):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received[name].append(self.rfile.read(int(self.headers["Content-Length"])))
                body = json.dumps({"choices": [{"message": {"content": name}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *arguments):
                pass
        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    server, proxy = serve("server"), serve("proxy")
    try:
        for name in ("http_proxy", "HTTP_PROXY", "all_proxy"):
            monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.server_port}")
        for name in ("no_proxy", "NO_PROXY", "REQUEST_METHOD"):
            monkeypatch.delenv(name, raising=False)
        provider = OpenAICompatibleProvider(f"http://127.0.0.1:{server.server_port}")
        assert not provider.remote and provider.chat([{"role": "user", "content": "x"}]) == "server"
        assert len(received["server"]) == 1 and received["proxy"] == []
    finally:
        server.shutdown()
        proxy.shutdown()


def test_options_of_the_terminal_program(database, tmp_path, terminal, monkeypatch, capsys):
    terminal(None)
    assert main(["--accept-terms"]) == 0 and termsAccepted()
    assert "AGPL-3.0" in capsys.readouterr().out
    command = ["--database", database, "find frequent patterns", "--url", "http://192.0.2.1:9", "--folder",
               str(tmp_path / "cli")]
    monkeypatch.setattr(OpenAICompatibleProvider, "structured", lambda self, *a, **k: 1 / 0)
    assert main(command + ["--yes"]) == 1 and "nothing was sent" in capsys.readouterr().out
    assert main(command + ["--allow-remote"]) == 1 and "ZeroDivisionError" not in capsys.readouterr().err
    assert _terms.mayUse(OpenAICompatibleProvider("http://192.0.2.1:9"))


def test_the_version_is_the_effective_date_of_the_documents():
    root = Path(PAMI.__file__).resolve().parents[1]
    year, month, day = _terms.TERMS_VERSION.split("-")
    months = "January February March April May June July August September October November December".split()
    date = f"Effective {int(day)} {months[int(month) - 1]} {year}"
    for name in ("CONSUMER_TERMS.md", "USAGE_POLICY.md", "DISCLAIMER.md", "PRIVACY.md", "ACCEPTANCE.md"):
        assert date in (root / name).read_text(encoding="utf-8"), name
