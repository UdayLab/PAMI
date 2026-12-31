"""PAMI.chat and PAMI.gui, with a stub of a service that speaks the OpenAI chat API and no network."""

import io
import json
import random
import re
import subprocess
import sys
import threading
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from types import SimpleNamespace

import psutil
import pytest

from PAMI.assistant import Discovery
from PAMI.chat import ChatError, ChatProvider, _conversation, _mining, _providers, _store, _tools
from PAMI.chat._store import Store
from PAMI.chat._terminal import Terminal, clean, shown
from PAMI.gui._server import Server

DATA = b"a\tb\tc\na\tb\na\tc\nb\tc\na\tb\tc\n"


class StubService:
    """Answers with the next reply of a script: a text, or a list of (tool, arguments)."""

    def __init__(self):
        stub = self
        self.replies, self.requests = [], []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *arguments):
                pass

            def do_GET(self):
                self._reply(json.dumps({"data": [{"id": "stub-1"}]}))

            def _reply(self, text, status=200):
                self.send_response(status)
                self.send_header("Content-Length", str(len(text.encode())))
                self.end_headers()
                self.wfile.write(text.encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append((body, self.headers.get("Authorization")))
                reply = stub.replies.pop(0)
                if isinstance(reply, int):
                    return self._reply('{"error": {"message": "stub error"}}', reply)
                if isinstance(reply, str):
                    deltas = [{"content": reply[i:i + 7]} for i in range(0, len(reply), 7)]
                else:
                    deltas = []
                    for index, (name, arguments) in enumerate(reply):
                        text = json.dumps(arguments)
                        deltas += [{"tool_calls": [{"index": index, "id": f"c{index}",
                                                    "function": {"name": name, "arguments": text[:5]}}]},
                                   {"tool_calls": [{"index": index, "function": {"arguments": text[5:]}}]}]
                events = [{"choices": [{"delta": delta}]} for delta in deltas]
                events.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
                self._reply("".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def service():
    stub = StubService()
    yield stub
    stub.server.shutdown()
    stub.server.server_close()


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "cache"))
    return Store()


@pytest.fixture(autouse=True)
def noModels(monkeypatch):
    """The tests do not depend on the language models of the machine."""
    monkeypatch.setattr("PAMI.chat._choose.findModels", lambda: Discovery(None, (), ()))


@pytest.fixture
def chat(store):
    return store.create(_tools.SYSTEM_PROMPT, _tools.TOOLS)


@pytest.fixture
def models(store, chat, service):
    models = _conversation.Models(store)
    added = models.add("openai", None, {"service": "other", "url": service.url, "apiKey": "secret-key"}, False)
    chat.data["model"] = {"connection": added["id"], "model": "stub-1"}
    return models


def add(chat, data=DATA, name="shop.txt"):
    return _mining.addDataset(chat, name, io.BytesIO(data), len(data), 10 ** 6)


def finished(chat, algorithm="Apriori", parameters=None, dataset="D1"):
    run = _mining.propose(chat, dataset, algorithm, parameters or {"minSup": 2})
    _mining.start(chat, run).join(60)
    return run


# ---- datasets and runs

def test_run_patterns_and_export(chat):
    dataset = add(chat)
    assert dataset["profile"]["kind"] == "transactional" and dataset["profile"]["transactions"] == 5
    run = finished(chat, parameters={"minSup": "2"})
    assert (run["status"], run["patterns"], run["check"]["status"]) == ("ok", 7, "validated")
    names, rows = _mining.patterns(chat, run, sort="Support")
    assert names == ["Support"] and rows[0][2] == [4] and len(rows) == 7
    assert {frozenset(row[1]) for row in _mining.patterns(chat, run, "a b")[1]} == {frozenset("ab"), frozenset("abc")}
    names, rows = _mining.patterns(chat, run, minLength=3)
    assert _mining.export(names, rows, "csv").decode("utf-8-sig").splitlines()[0] == "Pattern,Length,Support"
    assert json.loads(_mining.export(names, rows, "json"))[0]["Support"] == 2
    with pytest.raises(_mining.MiningError):
        _mining.export(names, rows, "exe")


def test_integer_and_real_thresholds_differ(chat):
    add(chat)
    assert finished(chat, parameters={"minSup": "1"})["patterns"] == 7
    assert finished(chat, parameters={"minSup": "1.0"})["patterns"] == 0


def _associated(chat):
    """A dataset in which only x and y belong together, and its run."""
    draw = random.Random(1)
    rows = [[i for i in "abcd" if draw.random() < 0.4] + (["x", "y"] if draw.random() < 0.3 else []) or ["a"]
            for _ in range(300)]
    add(chat, "".join("\t".join(row) + "\n" for row in rows).encode())
    return finished(chat, parameters={"minSup": 10})


def test_significance_adds_a_measure(chat):
    run = _associated(chat)
    assert run["testable"]
    with pytest.raises(_mining.MiningError, match="not tested yet"):
        _mining.patterns(chat, run, significant=True)
    before = _mining.patterns(chat, run)[1]
    outcome = _mining.significance(chat, run)
    assert outcome["significant"] == 1 and outcome["untested"] == 0
    names, rows = _mining.patterns(chat, run, significant=True)
    assert names == ["Support", _mining.P_VALUE] and [set(row[1]) for row in rows] == [{"x", "y"}]
    names, rows = _mining.patterns(chat, run)
    assert [row[2][:1] for row in rows] == [row[2] for row in before]
    assert all((row[2][1] is None) == (len(row[1]) == 1) for row in rows)
    forms = ("csv", "tsv", "json") + (("xlsx",) if find_spec("openpyxl") else ())
    for form in forms:                                                 # a single item has no p-value
        assert _mining.export(names, rows, form)
    ordered = [row[2][1] for row in _mining.patterns(chat, run, sort=_mining.P_VALUE, descending=False)[1]]
    known = [value for value in ordered if value is not None]          # those without a value come last
    assert ordered == sorted(known) + [None] * (len(ordered) - len(known)) and len(ordered) == len(before)
    result, failed = _tools.call(chat, "test_significance", {"run": "R1"})
    assert not failed and json.loads(result)["mostSignificant"][0]["values"][1] < 1e-6
    with pytest.raises(_mining.MiningError, match="between 0 and 1"):
        _mining.significance(chat, run, 5)


def test_significance_is_refused_for_sequences(chat):
    add(chat, b"a -1 b -1 -2\na -1 b -1 -2\n")
    _mining.changeDataset(chat, chat.data["datasets"][0], kind="sequence", sep=None)
    run = finished(chat, "PrefixSpan", {"minSup": 2})
    assert run["status"] == "ok" and not run["testable"]
    result, failed = _tools.call(chat, "test_significance", {"run": "R1"})
    assert failed and "not sets of items" in result


def test_spreadsheet_formula_is_text(chat):
    openpyxl = pytest.importorskip("openpyxl")
    data = _mining.export(["Support"], [(1, ["=1+1"], [3])], "xlsx")
    sheet = openpyxl.load_workbook(io.BytesIO(data)).active
    assert (sheet["A2"].value, sheet["A2"].data_type, sheet["C2"].value) == ("=1+1", "s", 3)


@pytest.mark.parametrize("algorithm, parameters, message", [
    ("Apriori", {}, "minSup"), ("Apriori", {"minSup": 2, "iFile": "/etc/passwd"}, "cannot be set"),
    ("NoSuchMiner", {}, "no algorithm"), ("Apriori", {"minSup": 2, "nonsense": 1}, "nonsense"),
    ("PFPGrowth", {"minSup": 2, "nFile": "/etc/passwd"}, "nFile")])
def test_invalid_proposals(chat, algorithm, parameters, message):
    add(chat)
    with pytest.raises(_mining.MiningError, match=message):
        _mining.propose(chat, "D1", algorithm, parameters)
    assert not chat.data["runs"]


def test_file_parameter_names_a_dataset(chat):
    add(chat, b"a\tb\nb\tc\na\tb\tc\n")
    add(chat, b"a\tb\nb\ta\tc\nc\tb\n", "neighbours.txt")
    with pytest.raises(_mining.MiningError, match="dataset of this chat"):
        _mining.propose(chat, "D1", "SpatialECLAT", {"minSup": 1, "nFile": "/etc/passwd"})
    run = finished(chat, "SpatialECLAT", {"minSup": 1, "nFile": "D2"})
    assert run["status"] == "ok", run
    assert run["parameters"]["nFile"] == "D2"


def test_minimum_supports_are_a_dataset_of_the_chat(chat):
    add(chat, b"a\tb\na\tb\na\tc\n")
    add(chat, b"a\t2\nb\t2\nc\t1\n", "supports.txt")
    run = finished(chat, "CFPGrowth", {"MIS": "D2"})
    assert run["status"] == "ok" and run["parameters"]["MIS"] == "D2", run
    with pytest.raises(_mining.MiningError, match="dataset of this chat"):
        _mining.propose(chat, "D1", "CFPGrowth", {"MIS": "/etc/passwd"})


@pytest.mark.parametrize("algorithm", ["HUPMS", "SHUGrowth"])
def test_miner_with_an_output_file(chat, tmp_path, algorithm):
    """The user need not name the output file, which only save() writes, and cannot choose where it is."""
    add(chat, b"a\tb:5:2\t3\nb\tc:7:3\t4\na\tb:5:2\t3\n")
    values = {"minUtil": 4, "windowSize": 2, "paneSize": 1}
    run = finished(chat, algorithm, values)
    assert run["status"] == "ok" and run["patterns"] and "outFile" not in run["parameters"], run
    with pytest.raises(_mining.MiningError, match="cannot be set"):
        _mining.propose(chat, "D1", algorithm, dict(values, outFile="/tmp/x"))
    from PAMI.chat import _studies
    assert "outFile='patterns.txt'" in _studies._code(chat, run)


def test_neighbours_with_another_separator(chat):
    """The items of a sequence are separated by spaces, those of the neighbours by tabs: no pattern may be missed."""
    from PAMI.chat import _studies
    add(chat, b"a -1 b c -1 d -1 -2\na b -1 c -1 -2\na -1 c -1 d -1 -2\nb -1 a c -1 d -1 -2\n")
    add(chat, b"a\tb\tc\td\nb\ta\tc\nc\ta\tb\td\nd\ta\tc\n", "neighbours.txt")
    for algorithm in ("GFSP_Miner", "GFSPminer", "spatialPrefixSpan"):
        run = finished(chat, algorithm, {"minSup": 2, "nFile": "D2"})
        assert run["status"] == "ok" and run["patterns"] == 9, run
        assert "sep='\\t'" in _studies._code(chat, run)


def test_files_with_different_separators_are_refused(chat):
    add(chat, b"a,b\nb,c\na,b,c\n")
    add(chat, b"a\tb\nb\ta\tc\nc\tb\n", "neighbours.txt")
    with pytest.raises(_mining.MiningError, match="same separator"):
        _mining.propose(chat, "D1", "SpatialECLAT", {"minSup": 1, "nFile": "D2"})


def test_cancel_and_time_limit(chat, monkeypatch):
    real = _mining._execute.run
    monkeypatch.setattr(_mining._execute, "run", lambda *a, **k: real(*a, **dict(k, cancelled=lambda: True)))
    add(chat)
    run = finished(chat)
    assert run["status"] == "cancelled" and "R1" in chat.data["notes"][-1]


def test_dataset_without_folder_and_too_large(chat):
    assert add(chat, name="../../evil\n.txt")["name"] == "evil.txt"
    with pytest.raises(_mining.MiningError, match="larger"):
        _mining.addDataset(chat, "a.txt", io.BytesIO(DATA), len(DATA), 3)
    with pytest.raises(_mining.MiningError, match="interrupted"):
        _mining.addDataset(chat, "a.txt", io.BytesIO(DATA), len(DATA) + 1, 10 ** 6)
    assert len(chat.data["datasets"]) == 1


# ---- the conversation

def test_conversation_proposes_but_never_starts(chat, models, service):
    add(chat)
    service.replies += [[("get_dataset", {"dataset": "D1"}), ("propose_run", {
        "dataset": "D1", "algorithm": "FPGrowth", "parameters": {"minSup": 2}, "reason": "frequent sets"})],
        "I propose FPGrowth."]
    events = list(_conversation.answer(chat, models, "Find frequent patterns"))
    assert [event["type"] for event in events if event["type"] != "text"] == ["tool", "tool", "run", "end"]
    assert chat.data["runs"][0]["status"] == "proposed"
    first, second = service.requests
    assert first[1] == "Bearer secret-key"
    assert "PAMI note" in first[0]["messages"][1]["content"] and "a\\tb" not in json.dumps(first[0])
    assert [m["role"] for m in second[0]["messages"]] == ["system", "user", "assistant", "tool", "tool"]
    assert second[0]["messages"][:2] == first[0]["messages"]
    assert chat.data["title"] == "Find frequent patterns"


def test_numbers_of_an_answer_are_checked(chat, models, service):
    add(chat)
    finished(chat)                                                     # a: 4, b: 3 or 4, ...
    support = {frozenset(row[1]): row[2][0] for row in _mining.patterns(chat, chat.data["runs"][0])[1]}
    pair = support[frozenset("ab")]
    service.replies += [[("get_patterns", {"run": "R1"})], f"The items `a` and `b` occur together {pair} times.",
                        f"The items `a` and `b` occur together {pair + 7} times.", "I was wrong.", "It is 99."]
    events = list(_conversation.answer(chat, models, "Explain"))
    assert events[-2]["status"] == "supported" and events[-1] == {"type": "end"}
    events = list(_conversation.answer(chat, models, "Again"))
    assert events[-2]["status"] == "unsupported" and str(pair + 7) in events[-2]["text"]
    assert chat.data["messages"][-1]["check"]["status"] == "unsupported"
    events = list(_conversation.answer(chat, models, "Sure?"))          # the model is told, and says no number
    assert "A check of your last answer" in service.requests[-1][0]["messages"][-1]["content"]
    assert "check" not in [event["type"] for event in events]
    assert all("check" not in message for request in service.requests for message in request[0]["messages"])
    events = list(_conversation.answer(chat, models, "Is it 99?"))      # the number of the user is not PAMI's error
    assert events[-2]["status"] == "supported"


TABLE = b"receipt,product,price\n" + b"".join(
    b"%d,%s,2\n" % (number, item) for number, items in enumerate((b"abc", b"ab", b"ac", b"bc", b"abc"), 101)
    for item in (bytes([letter]) for letter in items)) + b"101,a,2\n"


def test_table_is_prepared_step_by_step(chat, models, service):
    table = add(chat, TABLE, "sales.csv")
    assert table["profile"] == {"kind": "table", "separator": ",", "rows": 13, "columns": [
        "receipt", "product", "price"], "header": True, "repeatedRows": 1}
    assert "receipt" not in _mining.describe(table)                    # the first line may be a row of the data
    with pytest.raises(_mining.MiningError, match="must first be prepared"):
        _mining.propose(chat, "D1", "Apriori", {"minSup": 2})
    service.replies += [[("propose_preparation", {"dataset": "D1", "target": "transactional"})], "Decide.", "Good."]
    events = list(_conversation.answer(chat, models, "What is bought together?"))
    assert {"type": "preparation", "dataset": "D1"} in events and len(chat.data["datasets"]) == 1
    assert _mining.answerStep(chat, table, "first line", True) is None and '"receipt"' in _mining.describe(table)
    assert table["preparation"]["next"]["name"] == "repeated items" and table["preparation"]["next"]["required"]
    assert _mining.answerStep(chat, table, "repeated items", True) is None
    with pytest.raises(_mining.MiningError, match="does not wait"):    # a second click
        _mining.answerStep(chat, table, "repeated items", True)
    prepared = _mining.answerStep(chat, table, "transactions", True)
    assert prepared["profile"]["transactions"] == 5 and prepared["name"] == "sales (transactional)"
    assert (chat.folder / "D1.csv").read_bytes() == TABLE and not table["preparation"]
    assert finished(chat, dataset="D2")["patterns"] == 7
    list(_conversation.answer(chat, models, "Continue"))
    sent = service.requests[-1][0]["messages"]
    assert "approved the preparation of D1" in sent[-1]["content"] and "D2 (sales (transactional))" in json.dumps(sent)
    # no cell of the table; the runtime, such as 0.008101 s, may contain the same digits
    assert not re.search(r"(?<![\d.])10[1-5](?!\d)", json.dumps(sent))


def test_preparation_can_be_refused_stopped_or_corrected(chat):
    table = add(chat, TABLE, "sales.csv")
    _mining.prepareDataset(chat, table, "utility", {"price": "price"})
    _mining.answerStep(chat, table, "first line", True)
    with pytest.raises(_mining.MiningError, match="preparation has ended.*'utility' was not approved"):
        _mining.answerStep(chat, table, "utility", False)
    assert table["preparation"] is None and "required step was refused" in chat.data["notes"][-1]
    _mining.prepareDataset(chat, table, "transactional")
    _mining.cancelPreparation(chat, table)
    assert table["preparation"] is None and len(chat.data["datasets"]) == 1
    with pytest.raises(_mining.MiningError, match="no column 'x'"):
        _mining.prepareDataset(chat, table, "transactional", {"item": "x"})
    _mining.changeDataset(chat, table, kind="transactional")           # the user knows better
    assert table["profile"]["transactions"] == 14
    with pytest.raises(_mining.MiningError, match="is not a raw table"):
        _mining.prepareDataset(chat, table, "transactional")
    _mining.changeDataset(chat, table, kind="table")
    assert table["profile"]["rows"] == 13


def test_excel_table(chat, tmp_path):
    pandas = pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")
    pandas.DataFrame({"order": [1, 1, 2, 2], "item": ["a", "b", "a", None]}).to_excel(tmp_path / "t.xlsx", index=False)
    table = add(chat, (tmp_path / "t.xlsx").read_bytes(), "t.xlsx")
    assert table["profile"]["kind"] == "table" and _mining.preview(chat, table)[:2] == ["order\titem", "1\ta"]


def test_notes_are_kept_for_later_chats(store, chat, models, service):
    service.replies += [[("remember", {"text": "The items are  sensors."})], "Kept.", "Hello.", "Hello.", "Hello."]
    list(_conversation.answer(chat, models, "Remember that the items are sensors."))
    assert [note["text"] for note in _store.notes()] == ["The items are sensors."]
    assert _store.addNote("The items are sensors.") == _store.notes()[0] and len(_store.notes()) == 1
    later = store.create(_tools.SYSTEM_PROMPT, _tools.TOOLS)
    later.data["model"] = chat.data["model"]
    for text in ("Hi", "Again"):                                       # only at the start of the chat
        list(_conversation.answer(later, models, text))
    first, second = (request[0]["messages"][-1]["content"] for request in service.requests[-2:])
    assert "asked to remember in earlier chats: The items are sensors." in first and "remember" not in second
    _store.deleteNote(_store.notes()[0]["id"])
    after = store.create(_tools.SYSTEM_PROMPT, _tools.TOOLS)
    after.data["model"] = chat.data["model"]
    list(_conversation.answer(after, models, "Hi"))
    assert "sensors" not in json.dumps(service.requests[-1][0]) and _store.notes() == []
    with pytest.raises(KeyError):
        _store.deleteNote("x")
    with pytest.raises(ValueError, match="empty"):
        _store.addNote("  ")


def test_tool_errors_go_back_to_the_model(chat, models, service):
    service.replies += [[("propose_run", {"dataset": "D9"}), ("nothing", {}), ("get_patterns", {"run": "R7"})],
                        "Sorry."]
    list(_conversation.answer(chat, models, "Go"))
    assert all(m["error"] for m in chat.data["messages"] if m["role"] == "tool")


def test_failed_turn_is_taken_back(chat, models, service):
    add(chat)
    notes = list(chat.data["notes"])
    service.replies += [[("propose_run", {"dataset": "D1", "algorithm": "Apriori", "parameters": {"minSup": 2},
                                           "reason": "x"})], 429]
    events = list(_conversation.answer(chat, models, "Go"))
    assert events[-1]["type"] == "error" and "429" in events[-1]["text"]
    assert not chat.data["messages"] and not chat.data["runs"] and chat.data["notes"] == notes


def test_remote_model_needs_permission(chat, store, monkeypatch):
    models = _conversation.Models(store)
    with pytest.raises(ChatError, match="without a user name"):
        models.add("openai", None, {"service": "other", "url": "https://user:pw@example.org/v1"}, False)
    added = models.add("openai", None, {"service": "other", "url": "https://example.org/v1"}, False)
    chat.data["model"] = {"connection": added["id"], "model": "m"}
    monkeypatch.setattr(_providers, "_open", lambda *a: pytest.fail("a request was sent"))
    with pytest.raises(_conversation.PermissionNeeded) as error:
        _conversation.answer(chat, models, "Hello")
    assert error.value.address == "https://example.org/v1" and not chat.data["messages"]
    models.allow(added["id"])
    assert models.allowed(added["id"])
    models.remove(added["id"])
    again = models.add("openai", None, {"service": "other", "url": "https://example.org/v1"}, False)
    assert not models.allowed(again["id"])


def test_keys_are_stored_only_on_request(store, tmp_path):
    models = _conversation.Models(store)
    values = {"service": "other", "url": "http://127.0.0.1:1/v1", "apiKey": "secret-key"}
    first = models.add("openai", None, values, False)
    files = [path for path in (tmp_path / "cache").rglob("*") if path.is_file()]
    assert not any("secret-key" in path.read_text() for path in files)
    second = models.add("openai", None, values, True)
    path = tmp_path / "cache" / "chat" / "secrets.json"
    assert json.loads(path.read_text()) == {second["id"]: {"apiKey": "secret-key"}}
    assert path.stat().st_mode & 0o077 == 0
    assert "secret-key" not in json.dumps(models.listed())
    assert Store().secrets(first["id"]) == {} and Store().secrets(second["id"]) == {"apiKey": "secret-key"}


def test_key_of_the_environment_stays_with_its_service(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "from-environment")
    assert _providers.OpenAIChat({"service": "openai"}).apiKey == "from-environment"
    assert _providers.OpenAIChat({"service": "openai", "url": "https://example.org/v1"}).apiKey == ""


def test_old_turns_are_left_out():
    messages = [{"role": role, "content": "x" * 100} for _ in range(5) for role in ("user", "assistant")]
    kept, shortened = _conversation._fit(messages, 450)
    assert len(kept) == 4 and kept[0]["role"] == "user" and shortened
    assert _conversation._fit(messages, 10 ** 6) == (messages, False)


# ---- vendors

def test_plugins(monkeypatch, chat, store):
    class Echo(ChatProvider):
        vendor, displayName, remote = "echo", "Echo", False

        def models(self):
            return [{"id": "e", "name": "e"}]

        def stream(self, model, system, messages, tools, cancelled):
            yield {"type": "done", "message": {"role": "assistant", "content": messages[-1]["content"]}}

    def broken():
        raise RuntimeError("no such library")

    entries = [SimpleNamespace(name="echo", dist=SimpleNamespace(name="pami-echo"), load=lambda: Echo),
               SimpleNamespace(name="bad", dist=None, load=broken),
               SimpleNamespace(name="x", dist=None, load=lambda: int)]
    monkeypatch.setattr(_providers.metadata, "entry_points", lambda group: entries)
    found, failures = _providers.vendors()
    assert found["echo"] == (Echo, "pami-echo") and [f["plugin"] for f in failures] == ["bad", "x"]
    models = _conversation.Models(store)
    chat.data["model"] = {"connection": models.add("echo", None, {}, False)["id"], "model": "e"}
    assert list(_conversation.answer(chat, models, "Hi")) == [{"type": "end"}]
    assert chat.data["messages"][-1]["content"] == "Hi"
    with pytest.raises(TypeError):
        _providers.registerProvider(int)


def test_claude_history_and_request():
    blocks = [{"type": "thinking", "thinking": "", "signature": "s"},
              {"type": "tool_use", "id": "t1", "name": "get_dataset", "input": {"dataset": "D1"}}]
    final = SimpleNamespace(stop_reason="end_turn", model="claude-opus-5-6",
                            content=[SimpleNamespace(to_dict=lambda: {"type": "text", "text": "Hello"})])
    seen = {}

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *arguments):
            return False

        def __iter__(self):
            return iter([SimpleNamespace(type="text", text="Hello")])

        def get_final_message(self):
            return final

    endpoint = SimpleNamespace(stream=lambda **request: seen.update(request) or Stream())
    client = SimpleNamespace(beta=SimpleNamespace(messages=endpoint), messages=None)
    history = [{"role": "user", "content": "q"},
               {"role": "assistant", "content": "", "toolCalls": [{"id": "t1", "name": "get_dataset", "arguments": {}}],
                "native": {"vendor": "anthropic", "blocks": blocks}},
               {"role": "tool", "id": "t1", "name": "get_dataset", "content": "{}", "error": True}]
    events = list(_providers.AnthropicChat({}, client).stream("claude-opus-5-6", "s", history, _tools.TOOLS,
                                                              lambda: False))
    assert events[-1]["message"]["content"] == "Hello"
    assert seen["messages"][1]["content"] == blocks
    assert seen["messages"][2] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "{}", "is_error": True}]}
    assert "temperature" not in seen and "tool_choice" not in seen and seen["fallbacks"] == "default"
    final.stop_reason = "refusal"
    with pytest.raises(ChatError, match="declined"):
        list(_providers.AnthropicChat({}, client).stream("claude-opus-5-6", "s", history, [], lambda: False))


# ---- the terminal

def test_terminal(store, service, tmp_path):
    (tmp_path / "shop.txt").write_bytes(DATA)
    output = tmp_path / "patterns.csv"
    service.replies += [[("propose_run", {"dataset": "D1", "algorithm": "Apriori", "parameters": {"minSup": 3},
                                           "reason": "a \x1b[2Jreason"})], "Approve it.", "Bread and milk."]
    significant = tmp_path / "significant.csv"
    typed = iter(["n", "Find patterns", "2", "3", "9", service.url, "", "y\n", "minSup=2", "y", f"/save R1 {output}",
                  "/significant R1", f"/significant R1 {significant}",
                  "/wrong", "/quit"])
    written = []
    terminal = Terminal(lambda prompt: next(typed), lambda *a, **k: written.append(" ".join(map(str, a))),
                        lambda p: "k")
    assert terminal.run([str(tmp_path / "shop.txt")]) == 0
    text = "\n".join(written)
    assert "R1: 7 patterns" in text and "unknown command" in text and "\x1b" not in text
    assert re.search(r"^ +1  \S.* \d+$", text, re.M) and "Error" not in text                  # the table of patterns
    assert [shown(value) for value in (None, 1234567, 3.0, 0.123456789)] == ["", "1234567", "3", "0.123457"]
    assert len(output.read_text(encoding="utf-8-sig").splitlines()) == 8
    assert "0 of 4 tested patterns are significant at 0.05" in text
    assert significant.read_text(encoding="utf-8-sig") == "Pattern,Length,Support,Corrected p-value\n"


def test_terminal_prepares_a_table(store, tmp_path):
    (tmp_path / "sales.csv").write_bytes(TABLE)
    typed = iter(["n", "/prepare D1 transactional item=product", "y", "y", "y", "/run D2 Apriori minSup=2", "y",
                  "/quit"])
    written = []
    terminal = Terminal(lambda prompt: next(typed), lambda *a, **k: written.append(" ".join(map(str, a))))
    assert terminal.run([str(tmp_path / "sales.csv")]) == 0
    text = "\n".join(written)
    assert "a table with 13 rows and the columns receipt, product, price" in text
    assert "2. repeated items: 1 rows repeat an item of the same receipt" in text and "R1: 7 patterns" in text


def test_terminal_shows_and_deletes_notes(store):
    typed = iter(["n", "/remember Items are \x1b[2Jsensors", "/memory", "/forget 2", "/forget 1", "/memory", "/quit"])
    written = []
    terminal = Terminal(lambda prompt: next(typed), lambda *a, **k: written.append(" ".join(map(str, a))))
    assert terminal.run([]) == 0
    text = "\n".join(written)
    assert "  1  Items are [2Jsensors" in text and "/memory lists the numbers" in text and "No notes." in text


def test_clean():
    assert clean("a\x1b]0;x\x07\u202eb\n日本\tc") == "a]0;xb\n日本\tc"


# ---- the web server

@pytest.fixture
def server(store):
    server = Server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def call(server, method, path, body=None, token=None, host=None):
    connection = HTTPConnection("127.0.0.1", server.server_address[1], timeout=60)
    headers = {"X-PAMI-Token": server.token if token is None else token}
    if host:
        headers["Host"] = host
    connection.request(method, path, body if isinstance(body, bytes) or body is None else json.dumps(body), headers)
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response.status, data


def test_server_refuses_strangers(server):
    assert call(server, "GET", "/api/state", token="")[0] == 401
    assert call(server, "GET", "/api/state", token="wrong")[0] == 401
    assert call(server, "GET", "/", host="evil.example")[0] == 403
    assert call(server, "GET", "/../_server.py")[0] == 404
    assert call(server, "GET", "/api/chats/..%2f..%2fetc")[0] == 404
    status, page = call(server, "GET", "/", token="")
    assert status == 200 and server.token.encode() not in page
    assert server.server_address[0] == "127.0.0.1"


def test_server_session(server, service):
    chat = json.loads(call(server, "POST", "/api/chats", {})[1])
    base = f"/api/chats/{chat['id']}"
    assert call(server, "POST", f"{base}/datasets?name=shop.txt", DATA)[0] == 200
    run = {"dataset": "D1", "algorithm": "Apriori", "parameters": {"minSup": "2"}}
    assert json.loads(call(server, "POST", f"{base}/runs", run)[1])["runs"][0]["status"] == "proposed"
    assert call(server, "POST", f"{base}/runs/R1/start", {})[0] == 200
    for _ in range(300):
        view = json.loads(call(server, "GET", base)[1])
        if view["runs"][0]["status"] not in ("running", "checking"):
            break
        time.sleep(0.1)
    assert view["runs"][0]["status"] == "ok"
    page = json.loads(call(server, "GET", f"{base}/runs/R1/patterns?search=a&sort=length&descending=true")[1])
    assert page["matching"] == 4 and page["rows"][0][1] == ["a", "b", "c"]
    assert call(server, "GET", f"{base}/runs/R1/export?format=csv&search=a")[1].count(b"\r\n") == 5
    view = json.loads(call(server, "POST", f"{base}/runs/R1/significance", {})[1])
    assert view["runs"][0]["significance"] == {"alpha": 0.05, "tested": 4, "significant": 0, "untested": 0}
    page = json.loads(call(server, "GET", f"{base}/runs/R1/patterns?significant=true")[1])
    assert page["matching"] == 0 and page["measures"][-1] == "Corrected p-value"
    added = json.loads(call(server, "POST", "/api/connections", {
        "vendor": "openai", "values": {"service": "other", "url": service.url, "apiKey": "secret-key"}})[1])
    assert b"secret-key" not in call(server, "GET", "/api/state")[1]
    call(server, "PATCH", base, {"model": {"connection": added["id"], "model": "stub-1"}})
    service.replies.append("Hello")
    events = [json.loads(line) for line in call(server, "POST", f"{base}/messages", {"text": "Hi"})[1].splitlines()]
    assert events[-1] == {"type": "end"}
    view = json.loads(call(server, "GET", base)[1])
    assert view["messages"][-1]["text"] == "Hello" and "system" not in view
    assert call(server, "DELETE", base)[0] == 200 and call(server, "GET", base)[0] == 404


def test_server_prepares_a_table(server):
    chat = json.loads(call(server, "POST", "/api/chats", {})[1])
    base = f"/api/chats/{chat['id']}/datasets"
    assert call(server, "POST", f"{base}?name=sales.csv", TABLE)[0] == 200
    path = f"{base}/D1/preparation"
    status, answer = call(server, "POST", path, {"target": "temporal"})
    assert status == 400 and b"needs a column with the time" in answer
    view = json.loads(call(server, "POST", path, {"target": "transactional", "options": {"item": ""}})[1])
    assert view["datasets"][0]["preparation"]["next"]["name"] == "first line"
    for step in ("first line", "repeated items", "transactions"):
        view = json.loads(call(server, "PATCH", path, {"step": step, "approve": True})[1])
    assert [item["id"] for item in view["datasets"]] == ["D1", "D2"]
    assert call(server, "DELETE", path)[0] == 200


def test_server_notes(server):
    assert json.loads(call(server, "GET", "/api/notes")[1]) == []
    note, = json.loads(call(server, "POST", "/api/notes", {"text": "Prices are in yen."})[1])
    assert call(server, "POST", "/api/notes", {})[0] == 400
    assert call(server, "GET", "/api/notes", token="wrong")[0] == 401
    assert json.loads(call(server, "DELETE", f"/api/notes/{note['id']}")[1]) == []
    assert call(server, "DELETE", f"/api/notes/{note['id']}")[0] == 404


def test_two_programs_share_a_chat(chat):
    other = Store().chat(chat.id)
    add(chat)
    other.refresh()
    assert other.data["datasets"][0]["name"] == "shop.txt"


# ---- defects that an independent review has found

@pytest.mark.parametrize("text, target, options", [
    ("receipt,product,price\n" + "r1,a,2\nr2,b,SECRET\n" * 6, "utility", {"price": "price"}),
    ("receipt,product,date\n" + "r1,a,2026-01-02\nr2,b,SECRET\n" * 6, "temporal", {"time": "date"}),
    ("receipt,product,date\n" + "r1,a,2026-01-02\nr2,b,SECRET\n" * 6, "transactional", {"item": "x"}),
    ("SECRET,product,date\n" + "r1,a,2026-01-02\nr2,b,2026-01-03\n" * 6, "transactional", {"item": "x"}),
    ("receipt,product\n" + "r1,SECRET x\nr2,SECRET_x\n" * 6, "sequence", {}),
    ("receipt,product,date\n" + "r1,a,20/01/2026\nr2,SECRET,01/20/2026\n" * 6, "temporal", {})])
def test_no_cell_of_a_table_reaches_the_model(chat, text, target, options):
    add(chat, text.encode(), "t.csv")
    result, failed = _tools.call(chat, "propose_preparation", {"dataset": "D1", "target": target, "options": options})
    assert failed and "SECRET" not in result and "20/01" not in result
    assert "SECRET" not in _mining.describe(chat.data["datasets"][0]) + " ".join(chat.data["notes"])


def test_an_unexpected_error_of_a_tool_is_not_quoted(chat, monkeypatch):
    def broken(chat, query):
        raise RuntimeError("SECRET")

    monkeypatch.setitem(_tools._FUNCTIONS, "search_documentation", broken)
    result, failed = _tools.call(chat, "search_documentation", {"query": "x"})
    assert failed and "RuntimeError" in result and "SECRET" not in result


def test_a_table_without_a_header_is_prepared(chat):
    table = add(chat, TABLE, "sales.csv")
    _mining.prepareDataset(chat, table, "transactional", {"header": "no", "transaction": "column 1", "item": "column 2"})
    assert table["preparation"]["next"]["name"] != "first line"
    while table["preparation"]:
        prepared = _mining.answerStep(chat, table, table["preparation"]["next"]["name"], True)
    assert prepared["profile"]["transactions"] == 6                    # the first line is a transaction, too


def test_another_program_works_on_the_chat(chat):
    other = Store().chat(chat.id)
    process = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    try:
        started = psutil.Process(process.pid).create_time()
        (chat.folder / "busy.json").write_text(json.dumps([process.pid, started]))
        with pytest.raises(_store.ChatBusy):
            other.requireFree()
        (chat.folder / "busy.json").write_text(json.dumps([process.pid, started - 100]))
        other.requireFree()                                            # the pid now belongs to another program
    finally:
        process.communicate()


def test_stop_reaches_the_program_that_answers(chat):
    other = Store().chat(chat.id)
    chat.beginAnswer()
    assert not chat.stopped()
    other.requestStop()
    assert chat.stopped()
    chat.endAnswer()
    chat.beginAnswer()
    assert not chat.stopped()                                          # an old request does not stop the next answer
    chat.endAnswer()


def test_formulas_and_control_characters_in_exports():
    data = _mining.export(["Support"], [(1, ["=cmd()", "a\x01b"], [3]), (2, ["-1"], [2])], "csv").decode("utf-8-sig")
    assert "'=cmd()" in data and "\x01" not in data and "'-1" not in data


@pytest.mark.parametrize("answer, status", [
    ("\u725b\u4e73\u3068\u30d1\u30f3\u306f3\u56de\u4e00\u7dd2\u306b\u8cb7\u308f\u308c\u307e\u3057\u305f\u3002", "supported"),
    ("\u725b\u4e73\u3068\u30d1\u30f3\u306f9\u56de\u4e00\u7dd2\u306b\u8cb7\u308f\u308c\u307e\u3057\u305f\u3002", "unsupported")])
def test_numbers_in_japanese_are_checked(chat, answer, status):
    add(chat, "\u725b\u4e73\t\u30d1\u30f3\n\u725b\u4e73\t\u30d1\u30f3\n\u725b\u4e73\t\u30d1\u30f3\n\u725b\u4e73\n".encode())
    finished(chat, "Apriori", {"minSup": 1})
    chat.data["messages"] = [{"role": "user", "content": "?"}, {"role": "assistant", "content": answer}]
    assert _mining.checkAnswer(chat, 0)["status"] == status
