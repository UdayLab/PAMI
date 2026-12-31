"""Sections of chats, searching and moving chats, documents of a section, and messages that are sent again."""

import io
import json
import zipfile

import pytest

from PAMI.agent._search import Patterns
from PAMI.chat import _knowledge, _mining, _sections, _teaching, _terminal, _tools
from PAMI.chat._conversation import answer, rewind
from test_chat import DATA, add, call, chat, finished, models, server, service, store  # noqa: F401 - fixtures

PRODUCTS = b"item,meaning\na,apple bread\nb,butter\nc,cheese\nd,dark beer\n"


def new(store, title, section=None):                                   # noqa: F811
    made = store.create(_tools.SYSTEM_PROMPT, _tools.TOOLS, section)
    made.data["title"] = title
    made.save()
    return made


def upload(section, name, data):
    return _knowledge.addUpload(section, name, io.BytesIO(data), len(data), 2 ** 30)


def test_a_section_is_made_changed_and_deleted(store):                 # noqa: F811
    shop = _sections.create("  Shop   data ", "Receipts of a bakery")
    assert [item["name"] for item in _sections.listed()] == ["Shop data"]
    with pytest.raises(ValueError, match="already"):
        _sections.create("shop DATA")
    with pytest.raises(ValueError, match="name"):
        _sections.create(" ")
    other = _sections.create("Air")
    with pytest.raises(ValueError, match="already"):
        _sections.change(other, "Shop data")
    _sections.change(shop, "Shop data")                                # its own name is allowed
    _sections.change(shop, "Bakery", "Prices in yen")
    assert _sections.view(_sections.find(shop.id)) == {"id": shop.id, "name": "Bakery", "about": "Prices in yen", "documents": []}
    kept, gone = new(store, "kept", shop.id), new(store, "gone", other.id)
    _sections.delete(store, _sections.find(shop.id))
    assert store.chat(kept.id).data["section"] is None
    _sections.delete(store, _sections.find(other.id), chats=True)
    assert [item["id"] for item in store.chats()] == [kept.id] and _sections.listed() == []
    for wrong in (gone.id, shop.id, "../..", None, 5):
        with pytest.raises(KeyError):
            _sections.find(wrong)


def test_the_documents_of_a_section_reach_its_chats_and_leave_with_it(store):  # noqa: F811
    shop = _sections.create("Shop", "The items are products of a bakery.")
    first = new(store, "first", shop.id)
    pack = io.BytesIO()
    with zipfile.ZipFile(pack, "w") as file:
        file.writestr("products.csv", PRODUCTS)
        file.writestr("about.txt", "The shop is closed on Mondays. Butter is sold in the morning.")
    upload(shop, "knowledge.zip", pack.getvalue())
    second = new(store, "second", shop.id)
    _sections.sync(first)
    for made in (first, second):
        assert sorted(item["name"].rsplit("/", 1)[-1] for item in made.data["documents"]) == ["about.txt", "products.csv"]
        assert sum(note.startswith("About the data of this section: The items are products") for note in made.data["notes"]) == 1
        assert _teaching.searchDocuments(made, "Mondays")["passages"]
    before = list(first.data["notes"])
    _sections.sync(first)                                              # nothing has changed
    assert first.data["notes"] == before
    with pytest.raises(ValueError, match="section"):
        _teaching.removeDocument(first, first.data["documents"][0]["id"])
    own = _knowledge.addUpload(first, "own.txt", io.BytesIO(b"Only for this chat."), 19, 2 ** 30)[0][0]
    _teaching.removeDocument(shop, shop.data["documents"][0]["id"])
    _sections.sync(first)
    assert len(first.data["documents"]) == 2 and own["id"] in [item["id"] for item in first.data["documents"]]
    _sections.move(first, None)
    assert [item["id"] for item in first.data["documents"]] == [own["id"]]
    assert first.data["notes"][-1].endswith("no longer holds.")
    assert len(list(first.folder.glob("B*.json"))) == 1                # the copies are deleted


def test_moving_and_pinning_keep_the_time_of_a_chat(store):            # noqa: F811
    shop, made = _sections.create("Shop"), new(store, "x")
    made.data["updated"] = "2020-01-01T00:00:00+00:00"
    made.save(touch=False)
    _sections.move(made, shop.id)
    assert store.chats()[0]["updated"].startswith("2020") and store.chats()[0]["section"] == shop.id


def test_a_chat_of_a_section_that_another_program_deleted(store):      # noqa: F811
    shop = _sections.create("Shop", "text")
    made = new(store, "x", shop.id)
    __import__("shutil").rmtree(shop.folder)
    _sections.sync(made)
    assert made.data["section"] is None


def test_search_of_chats(store):                                       # noqa: F811
    shop = _sections.create("Bakery")
    one, two = new(store, "Bread in winter", shop.id), new(store, "Sensors")
    two.data["messages"] = [{"role": "user", "content": "[PAMI note: hidden words]\n\nWhich sensors fail?", "shown": "Which sensors fail?"},
                            {"role": "tool", "name": "x", "content": "secret tool", "error": False},
                            {"role": "assistant", "content": "The sensor S17 fails (often)."}]
    two.save()
    ids = lambda text: [item["id"] for item in _sections.search(store, text)]
    assert ids("bread") == [one.id] and ids("BAKERY winter") == [one.id] and ids("s1?") == [two.id] and ids("sens* fail") == [two.id]
    assert ids("hidden") == ids("secret") == ids("bread sensors") == ids("") == ids("  ") == []
    assert ids("(often)") == [two.id]                                  # a sign of an expression is only a sign
    found, = _sections.search(store, "s17")
    assert found["place"] == "answer" and "S17" in found["snippet"]


def test_a_message_can_be_sent_again(chat, models, service):           # noqa: F811
    made = chat
    made.data["notes"].append("a note about the data")
    service.replies += ["First answer", "Second answer", "Better answer"]
    list(answer(made, models, "first"))
    made.data["notes"].append("another note")
    list(answer(made, models, "second"))
    texts = lambda: [message.get("shown", message["content"]) for message in made.data["messages"]]
    assert texts() == ["first", "First answer", "second", "Second answer"]
    for wrong in (1, 9, -1, "0", True, None):
        with pytest.raises(ValueError, match="no message"):
            rewind(made, wrong)
    assert rewind(made, 2) == "second" and texts() == ["first", "First answer"] and made.data["notes"] == ["another note"]
    assert rewind(made, 0) == "first" and made.data["notes"] == ["a note about the data", "another note"]
    list(answer(made, models, "first, changed"))
    assert "a note about the data" in made.data["messages"][0]["content"] and texts() == ["first, changed", "Better answer"]
    del made.data["messages"][0]["told"]                               # a chat of an earlier version
    with pytest.raises(ValueError, match="earlier version"):
        rewind(made, 0)


def test_sections_over_the_server(server):                             # noqa: F811
    ask = lambda method, path, body=None: (lambda found: (found[0], json.loads(found[1])))(call(server, method, "/api/" + path, body))
    status, made = ask("POST", "sections", {"name": "Shop", "about": "A bakery"})
    assert status == 200 and made["sections"][0]["name"] == "Shop"
    key = made["section"]
    assert ask("POST", "sections", {"name": "shop"})[0] == 400 and ask("POST", "sections", {})[0] == 400
    status, view = ask("POST", "chats", {"section": key})
    assert view["section"] == key and view["pinned"] is False
    assert ask("POST", "chats", {"section": "0" * 12})[0] == 404 and len(ask("GET", "state")[1]["chats"]) == 1
    assert ask("POST", f"sections/{key}/files?name=products.csv", PRODUCTS)[1]["sections"][0]["documents"][0]["name"] == "products.csv"
    path = f"chats/{view['id']}"
    documents = ask("GET", path)[1]["documents"]
    assert documents[0]["origin"] == f"{key}/B1" and ask("DELETE", f"{path}/documents/B1")[0] == 400
    ask("POST", f"{path}/datasets?name=shop.txt", DATA)
    ask("PATCH", path, {"title": "My bread", "pinned": True})
    state = ask("GET", "state")[1]
    assert state["chats"][0]["pinned"] and state["sections"][0]["id"] == key
    assert [item["id"] for item in ask("GET", "search?text=bre*")[1]] == [view["id"]] and ask("GET", "search")[1] == []
    assert ask("PATCH", path, {"section": None})[1]["documents"] == []
    assert ask("PATCH", path, {"section": 7})[0] == 404 and ask("POST", f"{path}/rewind", {"message": 0})[0] == 400
    assert ask("PATCH", f"sections/{key}", {"name": "Bakery"})[1]["sections"][0]["about"] == "A bakery"
    assert ask("DELETE", f"sections/{key}/documents/B1")[1]["sections"][0]["documents"] == []
    assert ask("POST", f"sections/{key}/knowledge", {"source": "file:///etc/passwd"})[0] == 400
    ask("PATCH", path, {"section": key})
    assert ask("DELETE", f"sections/{key}?chats=delete")[1]["sections"] == [] and ask("GET", "state")[1]["chats"] == []
    assert ask("GET", f"sections/{key}")[0] == 404
    assert call(server, "GET", "/api/search?text=a", token="wrong")[0] == 401


def test_sections_in_the_terminal(store):                              # noqa: F811
    lines = []
    terminal = _terminal.Terminal.__new__(_terminal.Terminal)
    terminal._store, terminal._write, terminal._listed = store, lines.append, []
    terminal._chat = new(store, "Bread")
    terminal._section()
    terminal._section("Shop", "data")
    terminal._section("shop", "data")
    assert len(_sections.listed()) == 1 and terminal._chat.data["section"]
    terminal._chats("bre*")
    assert "[Shop data]" in lines[-1]
    terminal._section("none")
    assert terminal._chat.data["section"] is None


@pytest.mark.parametrize("text, count", [("choc*", 2), ("*milk", 2), ("*milk*", 3), ("P0?", 2), ("P0??", 1), ("a[1]*", 1), ("*", 9),
                                         ("P0?, -P01", 1), ("choc* | P0?", 4), ("only: p*", 3), ("zz*", 0), ('"choc*"', 0)])
def test_signs_that_stand_for_letters(text, count):
    names = ["chocolate", "choc bar", "milk", "whole milk", "milk powder", "P01", "P02", "P010", "a[1]x"]
    assert len(Patterns([[name] for name in names]).search(text)[0]) == count


def test_the_meaning_of_the_items_of_a_message_is_given_to_the_model(chat, models, service):  # noqa: F811
    add(chat)
    finished(chat, parameters={"minSup": "2"})
    assert _knowledge.mentioned(chat, "Explain ab of R1") == ""         # no documents
    table = b"code,meaning\naa,apple bread\nbb,butter\n12,the number twelve\n"
    chat.data["documents"] = []
    add(chat, b"aa\tbb\t12\naa\tbb\t12\n", "codes.txt")
    run = finished(chat, parameters={"minSup": "2"}, dataset="D2")
    upload(chat, "codes.csv", table)
    note = _knowledge.mentioned(chat, "Why are aa and bb, together in 12 of 20 rows?")
    assert "aa: " in note and "apple bread" in note and "bb: " in note and "codes.csv" in note and "twelve" not in note
    assert _knowledge.mentioned(chat, "Tell me about aab and xaa.") == ""
    assert _knowledge.mentioned(chat, "Is it 'aa'?") and _knowledge.mentioned(chat, "Only aa.")
    names, rows = _mining.patterns(chat, run)
    number = next(row[0] for row in rows if set(row[1]) == {"bb"})
    assert "butter" in _knowledge.mentioned(chat, f"Explain the patterns No. {number} of {run['id']}.")
    assert _knowledge.mentioned(chat, f"Explain the patterns No. 999 of {run['id']}.") == ""
    service.replies.append("They are breakfast.")
    list(answer(chat, models, "What is bb?"))
    message = chat.data["messages"][0]
    assert "butter" in message["content"] and message["shown"] == "What is bb?" and message["content"].endswith("What is bb?")
    assert not any("butter" in note for note in message["told"])


def test_the_model_is_told_how_minSup_is_to_be_read():
    assert "not a percentage" in _mining.supportMeans({"minSup": "10"}) and "10 %" in _mining.supportMeans({"minSup": 0.1})
    assert _mining.supportMeans({}) == _mining.supportMeans({"minSup": "x"}) == ""


@pytest.mark.parametrize("key", ["", ".", "..", "../chats", "/etc", "a" * 32, None, 5, ["x"], "x\n"])
def test_an_id_that_is_no_section_is_not_found(key, store):  # noqa: F811
    _sections.create("Shop")
    with pytest.raises(KeyError):
        _sections.find(key)
