"""Sections: groups of chats that belong together, such as all chats about one project or one database.

A section has a name, a text about its data, and documents. Every chat of the section can use both: the language model gets
the text once, and the documents are copied into the chat (:func:`sync`), where an explanation cites them as it cites the
documents that were added to the chat itself. A chat belongs to one section or to none.

A section is a folder in ``sections`` beside the chats (:mod:`PAMI.chat._store`), with the same files as a chat that has
documents only, so that the functions which read and keep documents work for both.
"""

import re
import shutil
import threading

from PAMI.chat import _teaching
from PAMI.chat._mining import MiningError
from PAMI.chat._store import _ID, Chat, newId, now, readJson, root

_NAME, _ABOUT = 80, 2000                                               # the longest name and text, in characters
_lock, _held = threading.Lock(), {}
_NOTE = "About the data of this section:"


def _folder():
    path = root() / "sections"
    path.mkdir(exist_ok=True)
    return path


def _name(text):
    text = " ".join(str(text or "").split())[:_NAME]
    if not text:
        raise ValueError("the section needs a name")
    return text


def create(name, about=""):
    """A new section; two sections may not have the same name.

    Raises
    ------
    ValueError
        If the name is empty or already used.
    """
    from PAMI.chat import _tools

    name = _name(name)
    _requireFreeName(name)
    key = newId()
    folder = _folder() / key
    folder.mkdir()
    section = Chat(folder, {"id": key, "title": name, "about": str(about or "").strip()[:_ABOUT], "created": now(),
                            "updated": now(), "system": "", "tools": _tools.TOOLS, "messages": [], "notes": [],
                            "datasets": [], "runs": [], "documents": [], "counters": {}})
    section.save()
    return section


def _requireFreeName(name, but=None):
    if any(item["name"].casefold() == name.casefold() and item["id"] != but for item in listed()):
        raise ValueError(f"there is already a section {name!r}")


def find(key):
    """The section with this id; raises KeyError if there is none."""
    if not isinstance(key, str) or not _ID.fullmatch(key):
        raise KeyError(key)
    # one of the folders that exist, so that no path is made from what a request says
    folder = next((path for path in _folder().iterdir() if path.name == key), None)
    if folder is None or not (folder / "chat.json").exists():
        raise KeyError(key)
    with _lock:                                                        # one object, so that two requests share its lock
        if folder not in _held:
            data = readJson(folder / "chat.json", None)
            if data is None:
                raise KeyError(key)
            _held[folder] = Chat(folder, data)
        section = _held[folder]
    section.refresh()
    return section


def view(section):
    """What an interface shows of a section."""
    data = section.data
    return {"id": data["id"], "name": data["title"], "about": data["about"], "documents": data["documents"]}


def listed():
    """Every section as :func:`view` gives it, in the order of their names."""
    found = []
    for folder in _folder().iterdir():
        try:
            found.append(view(find(folder.name)))
        except (KeyError, TypeError):                                  # not a section, or half deleted
            continue
    return sorted(found, key=lambda item: item["name"].casefold())


def change(section, name=None, about=None):
    """Give a section another name or text."""
    with section.lock:
        if name is not None:
            name = _name(name)
            _requireFreeName(name, section.id)
            section.data["title"] = name
        if about is not None:
            section.data["about"] = str(about).strip()[:_ABOUT]
        section.save()


def delete(store, section, chats=False):
    """Delete a section and its documents. Its chats are kept without a section, or deleted as well if ``chats`` is True."""
    members = [store.chat(item["id"]) for item in store.chats() if item["section"] == section.id]
    for chat in members:                                               # all or nothing
        if chat.answering.locked():
            raise ValueError("a chat of this section is being answered; wait until it has ended")
        chat.requireFree()
    for chat in members:
        if chats:
            store.delete(chat)
        else:
            move(chat, None)
    shutil.rmtree(section.folder, ignore_errors=True)
    with _lock:
        _held.pop(section.folder, None)


def move(chat, key):
    """Put a chat into the section with this id, or out of its section if the id is None."""
    section = find(key) if key else None
    with chat.lock:
        chat.data["section"] = section.id if section else None
        chat.save(touch=False)
    sync(chat)


def sync(chat):
    """Give a chat the text and the documents of its section, and take away those that it has no longer.

    A chat in which another program works, or that is too old for documents, is left as it is until the next call.
    """
    key = chat.data.get("section")
    if key is None and not any(item.get("origin") for item in _teaching.items(chat, "documents")):
        return
    try:
        section = find(key) if key else None
    except KeyError:                                                   # another program has deleted it
        section = None
        with chat.lock:
            chat.data["section"] = None
            chat.save(touch=False)
    wanted = {f"{section.id}/{item['id']}": item for item in section.data["documents"]} if section else {}
    held = {item["origin"]: item for item in _teaching.items(chat, "documents") if item.get("origin")}
    about = section.data["about"] if section else ""
    if wanted.keys() == held.keys() and about == chat.data.get("sectionAbout", ""):
        return
    try:
        chat.requireFree()
        if wanted:
            _teaching.requireTools(chat)
    except ValueError:
        return
    with chat.lock:
        for origin in held.keys() - wanted.keys():
            _teaching.removeDocument(chat, held[origin]["id"], True)
        added = [_copy(chat, section, item, origin) for origin, item in wanted.items() if origin not in held]
        if added:
            chat.data["notes"].append("Documents of the section of this chat: " + ", ".join(
                f"{item['id']} ({item['name']})" for item in added[:20]) + (f" and {len(added) - 20} more" if len(
                    added) > 20 else "") + ". get_domain_knowledge connects them with the items of a run, and "
                "search_documents searches them.")
        if about != chat.data.get("sectionAbout", ""):
            chat.data["notes"] = [note for note in chat.data["notes"] if not note.startswith(_NOTE)]
            chat.data["notes"].append(f"{_NOTE} {about}" if about else f"{_NOTE} what the user said earlier no longer holds.")
            chat.data["sectionAbout"] = about
        chat.save(touch=False)


def _copy(chat, section, item, origin):
    def write(name):
        for kind in ("document", "table"):
            source = section.folder / f"{item['id']}.{kind}.json"
            if source.exists():
                shutil.copy(source, chat.folder / f"{name}.{kind}.json")

    return _teaching._add(chat, "documents", {**{key: value for key, value in item.items() if key not in (
        "id", "position", "added")}, "origin": origin}, write)


def requireOwn(chat, name):
    """Refuse to remove a document of the section from one of its chats, where the next answer would bring it back."""
    if _teaching.find(chat, "documents", name).get("origin"):
        raise MiningError("this document belongs to the section of the chat; remove it there")


# ---- searching chats

def _words(text):
    return [re.compile("".join({"*": r"\S*", "?": r"\S"}.get(sign, re.escape(sign)) for sign in word))
            for word in str(text or "").casefold().split()]


def _texts(data, sections):
    """``(place, text)`` of everything in a chat that a user would search for."""
    yield "title", data["title"]
    if data.get("section") in sections:
        yield "section", sections[data["section"]]
    for kind, place in (("datasets", "dataset"), ("documents", "document")):
        for item in data.get(kind) or ():
            yield place, item["name"]
    for run in data["runs"]:
        yield "run", f"{run['id']} {run['name']}: {run.get('family', '')} in {run['dataset']}"
    for message in data["messages"]:
        text = message.get("shown") if message["role"] == "user" else message["content"] \
            if message["role"] == "assistant" else None
        if text:
            yield "you" if message["role"] == "user" else "answer", text


def search(store, text, limit=100):
    """The chats that hold every word of a text, the newest first; ``*`` and ``?`` stand for letters.

    Returns
    -------
    list of dict
        ``id``, ``title`` and ``section`` of the chat, and the ``place`` and a ``snippet`` of the first text with a word.
    """
    words, found = _words(text), []
    if not words:
        return found
    sections = {item["id"]: item["name"] for item in listed()}
    for item in store.chats():
        try:
            chat = store.chat(item["id"])
        except KeyError:
            continue
        with chat.lock:
            texts = [(place, " ".join(value.split())) for place, value in _texts(chat.data, sections)]
        if not all(any(word.search(value.casefold()) for _, value in texts) for word in words):
            continue
        place, value = max(texts, key=lambda pair: sum(bool(word.search(pair[1].casefold())) for word in words))
        start = min(match.start() for word in words if (match := word.search(value.casefold())))
        begin = max(0, start - 50)
        found.append({"id": item["id"], "title": item["title"], "section": item["section"], "place": place,
                      "snippet": ("..." if begin else "") + value[begin:start + 110] + ("..." if len(value) > start + 110 else "")})
        if len(found) == limit:
            break
    return found
