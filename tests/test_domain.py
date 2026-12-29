"""The search of patterns by items, and the knowledge of the user with which patterns are explained."""

import io
import json
import random
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations

import pytest

from PAMI.agent import PAMIAgent, _domain, _interpret, _search
from PAMI.agent._profile import detectSeparator
from PAMI.agent._providers import ModelProvider
from PAMI.chat import _conversation, _knowledge, _mining, _studies, _teaching, _tools
from test_chat import chat, models, service, store  # noqa: F401  (fixtures)
from test_teaching import _terminal, page  # noqa: F401

ROWS = [["P1", "P2"], ["P1", "P2", "P3"], ["P1"], ["P2", "P3"], ["P1", "P2"], ["P4", "P12"], ["P4"]]
CODES = "code,name,group\nP1,Rye bread,bakery\nP2,Butter,dairy\nP3,Milk,dairy\nP4,Red wine,drinks\nP9,Caviar,luxury\n"
NOTES = "# Offers\n\nRye bread and butter stand next to each other, since customers asked for it in 2025.\n"


@pytest.fixture(autouse=True)
def ownFolder(tmp_path, monkeypatch):
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "cache"))


def _add(chat, rows=ROWS, name="shop.txt"):  # noqa: F811
    data = "".join("\t".join(row) + "\n" for row in rows).encode()
    return _mining.addDataset(chat, name, io.BytesIO(data), len(data), 10 ** 6)


def _run(chat, algorithm="FPGrowth", dataset="D1", **parameters):  # noqa: F811
    run = _mining.propose(chat, dataset, algorithm, parameters or {"minSup": 2})
    _mining.start(chat, run).join()
    assert run["status"] == "ok", run
    return run


def _upload(chat, name, data, document=None):  # noqa: F811
    data = data.encode() if isinstance(data, str) else data
    return _teaching.addFile(chat, name, io.BytesIO(data), len(data), 10 ** 8, document)


def _call(chat, name, **arguments):  # noqa: F811
    text, failed = _tools.call(chat, name, arguments)
    return json.loads(text), failed


# ---- search

def test_a_search_agrees_with_its_definition():
    items = ["a", "b", "c", "d", "ab", "b c"]
    patterns = [list(found) for size in range(1, 5) for found in combinations(items, size)]
    held, chance = _search.Patterns(patterns), random.Random(3)
    for _ in range(300):
        query = {name: chance.sample(items, chance.randint(0, 2)) for name in ("all", "any", "without", "only", "exactly")}
        expected = [position for position, pattern in enumerate(map(set, patterns))
                    if set(query["all"]) <= pattern and (not query["any"] or set(query["any"]) & pattern)
                    and not set(query["without"]) & pattern
                    and (not query["only"] and not query["exactly"] or pattern <= set(query["only"]) | set(query["exactly"]))
                    and (not query["exactly"] or pattern == set(query["exactly"]))]
        assert held.search(query)[0] == expected, query


@pytest.mark.parametrize("text, expected", [
    ("1", ["1", "1 2", "1 2 3"]), ("1, 2", ["1 2", "1 2 3"]), ("1 2", ["1 2", "1 2 3"]), ("3 | 12", ["1 2 3", "12"]),
    ("2, -3", ["1 2"]), ("2, not 3", ["1 2"]), ("only: 1, 2", ["1", "1 2"]), ("=1, 2", ["1 2"]), ("exactly: 12", ["12"]),
    ("1*", ["1", "1 2", "1 2 3", "12"]), ("7", []), ("", ["1", "1 2", "1 2 3", "12"])])
def test_the_text_of_a_search(text, expected):
    patterns = [["1"], ["1", "2"], ["1", "2", "3"], ["12"]]                   # the item 1 is not a part of 12
    found, notes = _search.Patterns(patterns).search(text)
    assert [" ".join(patterns[position]) for position in found] == expected
    assert bool(expected) or notes[0]["readAs"] == "nothing"


def test_names_with_signs_and_similar_names():
    held = _search.Patterns([["salt, fine", "Whole-Milk"], ["red wine"], ["bread"]])
    assert held.search('"salt, fine", whole milk')[0] == [0] and held.search("wine")[0] == [1]
    assert held.search("bred")[1][0]["similar"] == ["bread"]
    assert "similar: bread" in _search.describe(held.search("bred")[1])[0]
    with pytest.raises(ValueError, match="only in rules"):
        held.search("bread => wine")


def test_rules_sequences_and_fuzzy_items():
    rules = _search.Patterns([["a", "=>", "b"], ["b", "=>", "a"], ["a", "c", "=>", "b"]], "rules")
    assert rules.search("a => b")[0] == [0, 2] and rules.search("=> a")[0] == [1] and rules.search("=a, b")[0] == [0, 1]
    sequences = _search.Patterns([["a", "b"], ["b", "a"], ["a b"], ["a", "c", "b d"]], "sequence")
    assert sequences.search("a => b")[0] == [0, 3] and sequences.search("a, b")[0] == [0, 1, 2, 3]
    fuzzy = _search.Patterns([["milk.low"], ["milk.high", "tea.low"]], fuzzy=True)
    assert fuzzy.search("milk")[0] == [0, 1] and fuzzy.search("milk.high")[0] == [1]


def test_a_space_in_a_name_is_no_separator():
    assert detectSeparator(["whole milk\tbread", "whole milk", "red wine", "tea\tbread"]) == "\t"
    assert detectSeparator(["whole milk,bread", "whole milk", "red wine,tea"]) == ","
    assert detectSeparator(["1 2 3", "4", "5 6"]) == " "


# ---- sources

def test_every_kind_of_source(tmp_path):
    folder = tmp_path / "about"
    (folder / "sub").mkdir(parents=True)
    (folder / "codes.csv").write_text(CODES)
    (folder / "sub" / "notes.md").write_text(NOTES)
    (folder / "meaning.json").write_text(json.dumps({"P1": "bread", "P2": {"name": "butter"}}))
    (folder / "talk.srt").write_text("1\n00:00:01,000 --> 00:00:03,000\nRye bread is <i>fresh</i>.\n\n2\n00:00:04,000 --> "
                                     "00:00:05,000\nButter too.\n")
    (folder / "data.xyz").write_text("x")
    (folder / ".hidden.md").write_text("secret")
    (tmp_path / "outside.md").write_text("outside")
    (folder / "link.md").symlink_to(tmp_path / "outside.md")
    documents, skipped = _domain.readSource(folder)
    assert sorted(document["name"].replace("\\", "/") for document in documents) == [
        "codes.csv", "meaning.json", "sub/notes.md", "talk.srt"]
    assert [name for name, _ in skipped] == ["data.xyz"]
    spoken = next(document for document in documents if document["name"] == "talk.srt")["passages"]
    assert spoken == [{"place": "time 00:00:01", "text": "Rye bread is fresh. Butter too."}]
    with zipfile.ZipFile(tmp_path / "all.zip", "w") as archive:
        archive.write(folder / "codes.csv", "data/codes.csv")
        archive.writestr("../../codes.csv", CODES)                             # a name that would leave the folder
        archive.writestr("__MACOSX/x.md", "system")
        archive.writestr("broken.docx", "no document")
    documents, skipped = _domain.readSource(tmp_path / "all.zip")
    assert len(documents) == 1 and [name for name, _ in skipped] == ["broken.docx"]
    assert not (tmp_path.parent / "codes.csv").exists()
    (tmp_path / "bad.zip").write_bytes(b"PK no archive")
    for wrong in ("bad.zip", "missing", "about/data.xyz"):
        with pytest.raises(_domain.DomainError if wrong != "about/data.xyz" else ValueError):
            _domain.readSource(tmp_path / wrong)


def test_the_content_of_a_zip_file_is_limited(tmp_path, monkeypatch):
    monkeypatch.setattr(_domain, "MAX_BYTES", 1000)
    with zipfile.ZipFile(tmp_path / "bomb.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("a.txt", "a" * 10 ** 6)
    with pytest.raises(_domain.DomainError, match="too large"):
        _domain.readSource(tmp_path / "bomb.zip")


@pytest.fixture
def web():
    answers = {"/shop": ("text/html; charset=utf-8", "<html><title>Our shop</title><body><p>Rye bread is baked at night.</p>"),
               "/codes.csv": ("text/csv", CODES), "/away": (302, "file:///etc/passwd"),
               "/router": (302, "http://localhost:PORT/shop"), "/video": ("video/mp4", "x")}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *arguments):
            pass

        def do_GET(self):
            kind, body = answers.get(self.path, (404, ""))
            body = body.replace("PORT", str(self.server.server_address[1]))
            self.send_response(kind if isinstance(kind, int) else 200)
            self.send_header("Location" if kind == 302 else "Content-Type", body if kind == 302 else str(kind))
            self.end_headers()
            self.wfile.write(b"" if isinstance(kind, int) else body.encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_a_page_of_the_internet_does_not_lead_into_the_local_network(web, monkeypatch):
    assert _domain._inside("127.0.0.1") and _domain._inside("192.168.0.1") and not _domain._inside("8.8.8.8")
    assert _domain.readAddress(web + "/router")[0][0]["name"] == "Our shop"     # the user named a local address
    monkeypatch.setattr(_domain, "_inside", lambda host: host == "localhost")   # 127.0.0.1 stands for the Internet
    with pytest.raises(_domain.DomainError, match="local network"):
        _domain.readAddress(web + "/router")


def test_a_path_is_no_address(tmp_path):
    (tmp_path / "a.txt").write_text("Rye bread is baked at night.")
    for path in (tmp_path / "a.txt", "file:///etc/passwd", "a.txt"):
        with pytest.raises(_domain.DomainError, match="must begin with http"):
            _domain.readAddress(str(path))


def test_links(web):
    documents, _ = _domain.readSource(web + "/shop")
    assert documents[0]["name"] == "Our shop" and "baked at night" in documents[0]["passages"][0]["text"]
    assert _domain.readSource(web + "/codes.csv")[0][0]["table"]["columns"] == ["code", "name", "group"]
    for wrong in ("/away", "/missing", "/video"):                              # a redirection opens no local file
        with pytest.raises(_domain.DomainError):
            _domain.readSource(web + wrong)
    with pytest.raises(_domain.DomainError):
        _domain.readSource("file:///etc/passwd")


def test_a_picture_needs_a_program(tmp_path, monkeypatch):
    (tmp_path / "shelf.png").write_bytes(b"\x89PNG")
    monkeypatch.setattr(_domain.shutil, "which", lambda name: None)
    with pytest.raises(_domain.DomainError, match="tesseract"):
        _domain.readSource(tmp_path / "shelf.png")


# ---- knowledge

def _known(items=("P1", "P2", "P3", "P12")):
    rows = [line.split(",") for line in CODES.splitlines()]
    codes = {"name": "codes.csv", "table": {"columns": rows[0], "rows": rows[1:]},
             "passages": [{"place": f"row {n}", "text": "; ".join(row)} for n, row in enumerate(rows[1:], 1)]}
    notes = {"name": "notes.md", "passages": [{"place": "section Offers", "text": NOTES}]}
    return _domain.Knowledge({"B1": codes, "B2": notes}, items)


def test_items_are_connected_with_their_meaning():
    held = _known()
    assert held.tables == {"B1": "code"} and held.meanings["P1"]["name"] == "Rye bread" and "P12" not in held.meanings
    found = held.about(["P1", "P2", "P12"])
    assert found["items"]["P1"] == {"meaning": "name: Rye bread; group: bakery", "document": "codes.csv", "place": "row 1"}
    assert found["passages"][0]["about"] == ["P1", "P2"] and found["unknown"] == ["P12"]
    assert held.aliases()["P3"] == "Milk"
    # a code book without names of the columns
    plain = {"name": "c", "table": {"columns": ["7", "Seven dwarfs"], "rows": [["8", "Eight"], ["9", "Nine"]]}, "passages": [
        {"place": "row 1", "text": "x"}]}
    held = _domain.Knowledge({"B1": plain}, ["7", "8"])
    assert held.meanings["7"]["name"] == "Seven dwarfs" and held.meanings["8"]["name"] == "Eight"


def test_a_number_is_not_found_in_every_text():
    text = {"name": "n", "passages": [{"place": "page 1", "text": "In 12 shops."}, {"place": "page 2", "text": "Item 12 is tea."}]}
    assert [one["place"] for one in _domain.Knowledge({"B1": text}, ["12"]).passages(["12"])] == ["page 2"]


@pytest.mark.parametrize("text, problems", [
    ("Rye bread (codes.csv, row 1).", 0), ("See (B1, row 1) and (notes.md, section Offers).", 0), ("(codes.csv, row 77)", 1),
    ("They \u201cstand next to each other, since customers\u201d buy (notes.md, section Offers).", 0),
    ("They \u201cwere moved by the new manager\u201d (notes.md, section Offers).", 1)])
def test_citations_are_checked(text, problems):
    count, found = _known().checkCitations(text)
    assert count and len(found) == problems, found


@pytest.mark.parametrize("item, term", [("whole_milk", "whole milk"), ("wholeMilk", "whole Milk"), ("D1024", None), ("17", None),
                                        ("abcd1234", None), ("\u725b\u4e73", "\u725b\u4e73")])
def test_codes_are_not_searched_on_the_web(item, term):
    assert _domain.searchTerm(item) == term


def _wikipedia(address):
    assert address.startswith("https://en.wikipedia.org/w/api.php?") and "gsrsearch=" in address
    pages = [{"title": "Milk (film)", "index": 1, "extract": "A film.", "canonicalurl": "https://en.wikipedia.org/wiki/F"},
             {"title": "Milk", "index": 2, "extract": "Milk is a white liquid.", "canonicalurl": "https://en.wikipedia.org/wiki/Milk"},
             {"title": "Milk?", "index": 0, "extract": "may refer to", "pageprops": {"disambiguation": ""}}]
    return json.dumps({"query": {"pages": pages}} if "=milk" in address else {"batchcomplete": True}).encode()


def test_a_lookup_takes_the_article_of_the_name():
    document, missing = _domain.lookUp({"x1": "milk", "x2": "grommet"}, get=_wikipedia, pause=0)
    assert missing == ["x2"] and document["passages"][0]["place"] == "article Milk" and document["passages"][0]["item"] == "x1"
    assert _domain.Knowledge({"B1": document}, ["x1"]).about(["x1"])["passages"][0]["fromTheWeb"]


# ---- the chat

def test_a_code_book_is_recognised_and_used(chat):  # noqa: F811
    assert _upload(chat, "shop.txt", "".join("\t".join(row) + "\n" for row in ROWS))[0] == "datasets"
    run = _run(chat)
    without = _call(chat, "get_domain_knowledge", run="R1")[0]
    assert "ask the user once" in without["note"] and without["unknown"]
    assert _upload(chat, "codes.csv", CODES)[0] == "documents"                      # it describes the items of D1
    assert _upload(chat, "sales.csv", "receipt,item\n1,P1\n1,P2\n2,P1\n2,P3\n3,P1\n")[0] == "datasets"
    _upload(chat, "notes.md", NOTES)
    found = _call(chat, "get_domain_knowledge", run="R1", items=["Rye bread", "P2"])[0]
    assert list(found["items"]) == ["P1", "P2"] and found["passages"][0]["place"].startswith("section")
    found = _call(chat, "get_patterns", run="R1", items={"all": ["bakery", "Butter"]})[0]
    assert [pattern["items"] for pattern in found["patterns"]] in ([["P1", "P2"]], [["P2", "P1"]])
    assert found["meanings"] == {"P1": "Rye bread", "P2": "Butter"} and found["terms"][0]["readAs"] == "meaning"
    names, rows = _mining.patterns(chat, run, "dairy")
    assert {frozenset(items) for _, items, _ in rows} == {frozenset(p) for p in (["P2"], ["P3"], ["P1", "P2"], ["P2", "P3"])}
    assert _call(chat, "get_patterns", run="R1", items={"nonsense": ["P1"]})[1]
    assert _call(chat, "get_patterns", run="R1", search="P1 P2")[0]["matching"] == 1   # a chat of an earlier version
    assert _teaching.documentNames(chat) == ["codes.csv", "notes.md"]


def test_why_a_combination_was_not_found(chat):  # noqa: F811
    _add(chat)
    _run(chat), _run(chat, "MaxFPGrowth")
    _upload(chat, "codes.csv", CODES)
    found, failed = _call(chat, "explain_pattern", run="R1", items=["bread", "Milk"])
    assert not failed and found["items"] == ["P1", "P3"] and found["inTheResult"] is False
    assert found["transactionsWithPattern"] == 1 and not found["satisfiesTheDefinition"]
    text = _studies.explanationText(_studies.explain(chat, "R1", items=["P1", "P4"]))
    assert "never occur together" in text and "Red wine" in text
    text = _studies.explanationText(_studies.explain(chat, "R2", items=["P1"]))
    assert "It satisfies the thresholds, but the result keeps only larger patterns" in text and "P1, P2" in text
    assert _studies.explain(chat, "R1", items=["P2", "P1"])["number"]                  # it is in the result after all
    for wrong in ({"items": ["nothing"]}, {"items": ["dairy"]}, {}, {"number": 1, "items": ["P1"]}):
        assert _call(chat, "explain_pattern", run="R1", **wrong)[1]


def test_nothing_is_sent_before_the_approval(chat, models, service, monkeypatch):  # noqa: F811
    _add(chat, [["milk", "bread"], ["milk", "bread"], ["milk", "D77"], ["D77"]])
    _run(chat)
    sent = []
    monkeypatch.setattr(_domain, "_open", lambda address, timeout=20: sent.append(address) or io.BytesIO(_wikipedia(address)))
    service.replies += [[("propose_lookup", {"run": "R1"})], "Please approve the terms."]
    events = list(_conversation.answer(chat, models, "What do they mean? I have no files."))
    assert {"type": "lookup", "lookup": "W1"} in events and not sent
    lookup = _knowledge.findLookup(chat, "W1")
    assert set(lookup["terms"]) == {"milk", "bread"}                                     # the code D77 is no word
    _knowledge.startLookup(chat, lookup, {"milk": "milk", "bread": " ", "other": "secret"})
    assert len(sent) == 1 and "gsrsearch=milk" in sent[0] and lookup["status"] == "done"
    found = _call(chat, "get_domain_knowledge", run="R1", items=["milk"])[0]
    assert found["passages"][0]["address"].endswith("/Milk") and "another meaning" in found["note"]
    assert _teaching.documentNames(chat) == []                                           # a public article is not private
    service.replies += [[("propose_lookup", {"run": "R1", "terms": [{"item": "secret plan", "words": "x"}]})], "No."]
    list(_conversation.answer(chat, models, "Search for the secret plan."))
    assert len(sent) == 1 and len(chat.data["lookups"]) == 1
    _knowledge.declineLookup(chat, _knowledge.proposeLookup(chat, "R1"))
    assert len(sent) == 1 and "declined" in chat.data["notes"][-1]


def test_a_failed_answer_takes_its_lookup_back(chat, models, service):  # noqa: F811
    _add(chat, [["milk", "bread"], ["milk", "bread"]])
    _run(chat)
    service.replies += [[("propose_lookup", {"run": "R1"})], 500, 500, 500]
    list(_conversation.answer(chat, models, "Look them up."))
    assert chat.data["lookups"] == []


def test_an_answer_may_use_the_names_and_must_cite_what_exists(chat, models, service):  # noqa: F811
    _add(chat)
    _run(chat)
    _upload(chat, "codes.csv", CODES)
    for answer, status in (("Rye bread and butter occur together 3 times (codes.csv, row 1).", "supported"),
                           ("Rye bread and butter occur together 5 times (codes.csv, row 1).", "unsupported"),
                           ("Rye bread and butter occur together 3 times (codes.csv, row 55).", "unsupported")):
        service.replies += [[("get_patterns", {"run": "R1"})], answer]
        events = list(_conversation.answer(chat, models, "Explain"))
        assert next(event for event in events if event["type"] == "check")["status"] == status, answer


def test_knowledge_and_search_in_the_terminal(store, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr("PAMI.chat._terminal.termsAccepted", lambda: True)
    monkeypatch.setattr(_domain, "_open", lambda address, timeout=20: io.BytesIO(_wikipedia(address)))
    (tmp_path / "shop.txt").write_text("".join("\t".join(row) + "\n" for row in [["milk", "bread"], ["milk", "bread"], ["tea"]]))
    (tmp_path / "k").mkdir()
    (tmp_path / "k" / "codes.csv").write_text("item,meaning\nmilk,Cow milk\nbread,Rye loaf\ntea,Green tea\n")
    shown = _terminal([f"/add {tmp_path / 'shop.txt'}", "/run D1 FPGrowth minSup=2", "y", "/patterns R1 milk, bread",
                       "/patterns R1 tea", "/why R1 milk, tea", "/lookup R1", "bread", "/lookup R1", "wrong", "/lookup R1", "n",
                       f"/knowledge {tmp_path / 'k'}", "/patterns R1 rye loaf", "/knowledge nowhere"])
    assert "No pattern of this result has an item like 'tea'" in shown and "The items never occur together." in shown
    assert "milk: article Milk" in shown and "nothing was sent: wrong is not in the list" in shown and "Nothing was sent." in shown
    assert "describe 2 of the 2 items" in shown and "'rye loaf' was read as bread (Rye loaf)" in shown
    assert "there is no file or folder nowhere" in shown


def test_knowledge_and_search_in_the_browser(page, web, monkeypatch):  # noqa: F811
    path = "chats/" + page("POST", "chats")[1]["id"]
    page("POST", path + "/datasets?name=shop.txt", "".join("\t".join(row) + "\n" for row in ROWS).encode(), True)
    page("POST", path + "/runs", {"dataset": "D1", "algorithm": "FPGrowth", "parameters": {"minSup": 2}})
    page("POST", f"{path}/runs/R1/start", {})
    while page("GET", path)[1]["runs"][-1]["status"] in ("running", "checking"):
        pass
    assert page("POST", path + "/runs/R1/lookup", {})[0] == 400                            # only codes
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr("codes.csv", CODES)
        file.writestr("notes.md", NOTES)
    view = page("POST", path + "/files?name=all.zip&as=knowledge", archive.getvalue(), True)[1]
    assert [item["name"] for item in view["documents"]] == ["codes.csv", "notes.md"] and view["documents"][0]["columns"]
    assert page("POST", path + "/knowledge", {"source": web + "/shop"})[1]["documents"][-1]["name"] == "Our shop"
    assert page("POST", path + "/knowledge", {"source": "/etc/passwd"})[0] == 400
    found = page("GET", path + "/runs/R1/patterns?search=bakery%2C%20P2")[1]
    assert found["matching"] == 1 and found["meanings"]["P1"] == "Rye bread, bakery" and "'bakery' was read as" in found["notes"][0]
    assert ["P1", "Rye bread"] in page("GET", path + "/runs/R1/items")[1]["items"]
    assert "never occur together" in page("GET", path + "/runs/R1/why?items=P1%2C%20wine")[1]["text"]


# ---- PAMI.agent

class Writer(ModelProvider):
    """Gives the next answer of a script."""

    name, remote = "writer", False

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def chat(self, messages, system=None, maxTokens=4096):
        self.asked.append(messages)
        return json.dumps(self.answers.pop(0))


def _explained(text, basis="sources", document="B1", place="row 1", quotation="Rye bread"):
    citations = [{"document": document, "place": place, "quotation": quotation}] if document else []
    return {"patterns": [{"number": 1, "explanation": text, "basis": basis, "citations": citations}]}


@pytest.fixture
def result(tmp_path):
    (tmp_path / "shop.txt").write_text("".join("\t".join(row) + "\n" for row in ROWS))
    (tmp_path / "codes.csv").write_text(CODES)
    return PAMIAgent(approve=lambda request: True, folder=tmp_path / "x").run(database=tmp_path / "shop.txt", spec={
        "family": "frequentPattern", "parameters": {"minSup": 2}})


def test_a_result_is_searched_and_explained(result, tmp_path):
    agent = PAMIAgent(folder=tmp_path / "x")
    assert set(map(frozenset, result.search("P1, -P2"))) == {frozenset(["P1"])}
    assert "No source says what the items mean" in agent.explain(result, top=1)
    text = agent.explain(result, knowledge=tmp_path / "codes.csv", top=1)
    assert "P1: name: Rye bread; group: bakery (codes.csv, row 1)" in text and "Support 3" in text
    assert set(map(frozenset, result.search("bakery, dairy"))) == {frozenset(["P1", "P2"])}   # the knowledge is kept
    assert (result.folder / "explanation.md").read_text(encoding="utf-8").endswith(text)
    with pytest.raises(ValueError, match="not in the result"):
        agent.explain(result, [("P1", "P4")])


@pytest.mark.parametrize("wrong", [
    _explained("Rye bread and butter occur together 4 times."), _explained("They go together.", document=None),
    _explained("They go together.", place="row 9"), _explained("They go together.", quotation="White bread"),
    _explained("They go together.", document="B7"), _explained("")])
def test_a_wrong_explanation_is_corrected_or_left_out(result, tmp_path, wrong):
    right = _explained("Rye bread and butter occur together 3 times, possibly for breakfast.")
    writer = Writer(wrong, right)
    text = PAMIAgent(writer, folder=tmp_path / "x").explain(result, knowledge=tmp_path / "codes.csv", top=1)
    assert "possibly for breakfast" in text and "from the given sources" in text and "\u201cRye bread\u201d" in text
    assert "were rejected" in writer.asked[1][-1]["content"]
    text = PAMIAgent(Writer(wrong, wrong), folder=tmp_path / "x").explain(result, top=1)
    assert "was rejected" in text and "What the sources say" in text and "Written by a language model" not in text


def test_the_model_sees_no_rows_and_a_remote_one_needs_permission(result, tmp_path):
    writer = Writer(_explained("Rye bread and butter go together."))
    PAMIAgent(writer, folder=tmp_path / "x").explain(result, knowledge=tmp_path / "codes.csv", top=1)
    sent = json.dumps(writer.asked)
    assert "Caviar" not in sent and "P4" not in sent                                      # only what the pattern needs
    writer = Writer()
    writer.remote = True
    assert "What the sources say" in PAMIAgent(writer, folder=tmp_path / "x").explain(result, top=1) and not writer.asked


def test_a_lookup_of_the_agent_needs_the_approval(tmp_path, monkeypatch):
    sent, asked = [], []
    monkeypatch.setattr(_domain, "_open", lambda address, timeout=20: sent.append(address) or io.BytesIO(_wikipedia(address)))
    (tmp_path / "shop.txt").write_text("milk\tbread\nmilk\tbread\ntea\n")
    agent = PAMIAgent(approve=lambda request: True, folder=tmp_path / "x")
    result = agent.run(database=tmp_path / "shop.txt", spec={"family": "frequentPattern", "parameters": {"minSup": 2}})
    agent.approve = lambda request: asked.append(request["summary"])
    assert "No source says" in agent.explain(result, web=True) and not sent and "milk" in asked[0]
    agent.approve = lambda request: True
    text = agent.explain(result, web=True)
    assert len(sent) == 2 and "Milk is a white liquid. (Wikipedia (en), article Milk, https://" in text
    assert _interpret.BASES and result.experiment.ledger.verify()


def test_a_number_beside_the_same_word_in_the_named_document_is_no_claim_about_the_result():
    documents = {"B1": {"name": "notes.md", "passages": [{"place": "section Shop", "text": "The bakery opens at 6 in the morning."}]}}
    text = "According to *notes.md*, bread is ready because the bakery opens at 6 in the morning."
    assert "6" not in _domain.withoutCitations(text, documents)
    # the same digit as a support, or without the name of the document, is still checked
    assert "6 transactions" in _domain.withoutCitations("notes.md says that bread occurs in 6 transactions.", documents)
    assert "6 in" in _domain.withoutCitations("The bakery opens at 6 in the morning.", documents)
