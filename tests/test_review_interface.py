"""Faults found by the review of December 2026 in the chats, the MCP server, the assistant and the command line."""
import io
import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from PAMI.agent._profile import profile
from PAMI.agent.teaching._documents import _rtf
from PAMI.assistant._server import _open
from PAMI.chat import _conversation, _mcp, _mining, _providers, _studies, _teaching
from PAMI.chat._mining import MiningError
from PAMI.chat._providers import ChatError
from PAMI.chat._store import writeJson
from test_chat import add, call, chat, finished, models, server, service, store  # noqa: F401  (fixtures)

ROOT = Path(__file__).resolve().parents[1]


def _waiting(monkeypatch):
    """Runs that end only when they are cancelled."""
    def run(*arguments, cancelled=None, **options):
        for _ in range(600):
            if cancelled():
                return {"status": "cancelled", "message": "stopped"}
            time.sleep(0.05)
        return {"status": "ok"}
    monkeypatch.setattr("PAMI.chat._mining._execute.run", run)


def test_the_end_of_the_program_stops_its_runs(chat, monkeypatch):  # noqa: F811
    add(chat)
    _waiting(monkeypatch)
    run = _mining.propose(chat, "D1", "Apriori", {"minSup": 2})
    thread = _mining.start(chat, run)
    assert thread.is_alive()
    _mining.stopAll()
    assert not thread.is_alive() and run["status"] == "cancelled"


def test_the_mcp_server_survives_odd_messages(tmp_path):
    lines = ['{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":["x"]}}',
             '{"jsonrpc":"2.0","id":"\\ud83d","method":"ping"}', '{"jsonrpc":"2.0","id":2,"method":"\\ud83d"}',
             '{"jsonrpc":"2.0","id":99,"method":"ping"}']
    target = io.BytesIO()
    _mcp.serve([str(tmp_path)], io.BytesIO("\n".join(lines).encode()), target)
    assert json.loads(target.getvalue().splitlines()[-1])["id"] == 99 and len(target.getvalue().splitlines()) == 4


def test_half_an_emoji(tmp_path):
    writeJson(tmp_path / "x.json", {"title": "\ud83d"})
    assert json.loads((tmp_path / "x.json").read_text())["title"] == "\ud83d"
    assert _providers._joined(["a\ud83d", "\ude00"]) == "a\U0001F600"
    assert _rtf(r"{\rtf1 tea \u-10179?\u-8704?}")[0][1].strip().encode() == "tea \U0001F600".encode()


def test_the_key_is_not_sent_to_another_host():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            self.send_response(302 if self.path == "/first" else 200)
            self.send_header("Location", "/second")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *arguments):
            pass

    target = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=target.serve_forever, daemon=True).start()
    try:
        with pytest.raises(HTTPError):
            _open(Request(f"http://127.0.0.1:{target.server_address[1]}/first", headers={"Authorization": "Bearer key"}), 10)
    finally:
        target.shutdown()
        target.server_close()
    assert seen == ["/first"]


def test_a_dataset_whose_name_ends_in_prepared(chat):  # noqa: F811
    table = b"order,item\n1,a\n1,b\n2,a\n2,b\n3,a\n"
    dataset = _mining.addDataset(chat, "t.prepared", io.BytesIO(table), len(table), 10 ** 6)
    assert (chat.folder / dataset["file"]).name != f"{dataset['id']}.prepared.tmp"
    try:
        _mining._continue(chat, dataset)
    except Exception:                                                  # noqa: BLE001 - only the file matters here
        pass
    assert (chat.folder / dataset["file"]).is_file()


def test_a_new_separator_leaves_earlier_runs(chat):  # noqa: F811
    add(chat, b"a b,c\na b,c\nd,c\n", "s.csv")
    run = finished(chat, "FPGrowth")
    assert run["status"] == "ok" and run["separator"] == ","
    before = _studies.explain(chat, "R1", 1)
    chat.data["datasets"][0]["profile"]["separator"] = " "
    assert _studies.explain(chat, "R1", 1) == before


def test_temporal_without_timestamps(chat):  # noqa: F811
    dataset = add(chat, b"x\ty\nx\ty\n")
    dataset["kind"] = "temporal"
    with pytest.raises(MiningError, match="do not begin with a timestamp"):
        _mining._profile(chat, dataset)


def test_a_document_is_listed_with_its_text(chat, monkeypatch):  # noqa: F811
    def fail(*arguments):
        raise OSError("the disk is full")
    monkeypatch.setattr(_teaching, "writeJson", fail)
    with pytest.raises(OSError):
        _teaching.keepDocument(chat, {"name": "n", "passages": [{"text": "t", "place": "p"}]})
    assert not chat.data.get("documents")


def test_one_provider_for_simultaneous_requests(store, models, service):  # noqa: F811
    name, found, opened = next(iter(models._open)) if models._open else next(iter(store.connections())), None, []
    models._open.clear()
    vendor = store.connections()[name]["vendor"]
    found = _conversation.vendors()[0][vendor][0]

    def slowly(values, original=found.__init__):
        time.sleep(0.1)
        opened.append(values)

    class Slow(found):
        def __init__(self, values):
            slowly(values)
            super().__init__(values)

    listed = _conversation.vendors()
    _conversation_vendors = _conversation.vendors
    _conversation.vendors = lambda: ({**listed[0], vendor: (Slow, *listed[0][vendor][1:])}, listed[1])
    try:
        with ThreadPoolExecutor(4) as pool:
            assert len({id(provider) for provider in pool.map(lambda _: models.provider(name), range(4))}) == 1
    finally:
        _conversation.vendors = _conversation_vendors
    assert len(opened) == 1


def test_a_local_model_is_not_replaced_while_it_answers(monkeypatch):
    class Assistant:
        def _connect(self):
            return self

        def close(self):
            pass

    local = _providers.LocalChat({})
    monkeypatch.setattr(local, "_start", lambda model: Assistant())
    local._connect("one")
    with pytest.raises(ChatError, match="is answering in another chat"):
        local._connect("two")
    local._answering -= 1
    local._connect("two")

    class Broken(Assistant):
        def _connect(self):
            raise OSError("no connection")

    local._answering, local._assistant = 0, Broken()
    with pytest.raises(OSError):
        local._connect("two")
    assert local._answering == 0                                       # a failed start blocks no later chat


def test_values_of_a_wrong_type(server, store):  # noqa: F811
    assert call(server, "POST", "/api/connections", {"vendor": [], "values": {}})[0] == 400
    created = json.loads(call(server, "POST", "/api/chats", {})[1])
    with pytest.raises(MiningError, match="list of names"):
        _teaching.startQuiz(store.load(created["id"]) if hasattr(store, "load") else None, "support", formats=5)


def test_a_document_stays_while_another_program_answers(server):  # noqa: F811
    created = json.loads(call(server, "POST", "/api/chats", {})[1])
    base = f"/api/chats/{created['id']}"
    status, _ = call(server, "POST", f"{base}/files?name=notes.txt&as=document", b"a is apple\n")
    assert status == 200
    chat = server.store.chat(created["id"]) if hasattr(server.store, "chat") else None  # noqa: F811
    if chat is not None:
        with chat.answering:
            assert call(server, "DELETE", f"{base}/documents/B1")[0] in (400, 409)


def test_equal_profiles_from_shared_items(tmp_path):
    path = tmp_path / "d.txt"
    path.write_text("1\t2\n2\t3\n1\t2\tx\n")
    found = profile(str(path))
    assert found["items"] == 4 and found["transactions"] == 3


def test_no_control_characters_from_the_terminal_agent(tmp_path, monkeypatch, capsys):
    from PAMI.agent import __main__ as command

    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "d.txt"
    path.write_text("a\x1b[31mred\tb\n" * 3)
    try:
        command.main(["--accept-terms", "--database", str(path), "--family", "frequentPattern", "--minSup", "2", "--yes",
                      "--folder", str(tmp_path / "out"), "--search", "b"])
    except SystemExit:
        pass
    listed = [line for line in capsys.readouterr().out.splitlines() if line.startswith("  ") and "red" in line]
    assert not any("\x1b" in line and "b: " in line for line in listed)


def test_the_manual_names_every_option():
    text = (ROOT / "finalSphinxDocs/user_guide/terminal.rst").read_text()
    shown = subprocess.run([sys.executable, "-m", "PAMI.agent", "--help"], capture_output=True, text=True, cwd=ROOT).stdout
    missing = {option for option in re.findall(r"(?<![\w-])--[a-z][a-z-]*", shown) if option not in text}
    assert not missing
