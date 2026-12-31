"""The knowledge about the user's data in a chat: files, folders, zip files, links, and items looked up on the web.

The documents are kept with the other documents of the chat (:mod:`PAMI.chat._teaching`). This module connects them with
the items of a run (:class:`PAMI.agent._domain.Knowledge`), so that an explanation says what an item means and where that
is written. A lookup on the web sends names of items to Wikipedia and therefore starts only with the user's approval, as
a run does; the language model can only propose it.
"""

import re
import tempfile
from pathlib import Path

from PAMI.agent import _domain
from PAMI.agent.teaching._steps import TeachingError
from PAMI.chat import _mining, _teaching
from PAMI.chat._mining import MiningError
from PAMI.chat._store import now

ASK = ("The user has given no knowledge about these data. If the names of the items explain themselves, explain the patterns and "
       "say that you rely on general knowledge. Otherwise ask the user once for a source: a file, a folder, a zip file or a "
       "link that says what the items mean. If the user has none, call propose_lookup.")


# ---- sources

def addSource(chat, source):
    """Add a file, a folder, a zip file or an address of the web as knowledge; returns ``(documents, skipped)``."""
    documents, skipped = _domain.readSource(source)
    return _keep(chat, documents, skipped, str(source) if _domain.isAddress(source) else Path(source).name), skipped


def addAddress(chat, address):
    """The same for an address of the web only; a path of this computer is refused."""
    documents, skipped = _domain.readAddress(address)
    return _keep(chat, documents, skipped, address), skipped


def addUpload(chat, name, source, size, limit):
    """The same for the stream of an uploaded file."""
    name = _mining.safeName(name)
    if size > min(limit, _domain.MAX_BYTES):
        raise MiningError(f"the file is larger than the limit of {min(limit, _domain.MAX_BYTES) // 2 ** 20} MB")
    with tempfile.TemporaryDirectory(dir=chat.folder) as folder:
        path = Path(folder) / ("source." + (name.rsplit(".", 1)[-1].lower() if "." in name else "txt"))
        _teaching.copyUpload(source, size, path)
        documents, skipped = _domain._zip(path) if path.suffix == ".zip" else ([_domain.readFile(path, name)], [])
    return _keep(chat, documents, skipped, name), skipped


def _keep(chat, documents, skipped, source):
    _teaching.requireTools(chat)
    kept = [_teaching.keepDocument(chat, document) for document in documents]
    names = ", ".join(f"{item['id']} ({item['name']})" for item in kept[:10]) + (
        f" and {len(kept) - 10} more" if len(kept) > 10 else "")
    with chat.lock:
        chat.data["notes"].append(f"The user gave knowledge about the data: {names}. get_domain_knowledge connects it with the "
                                  "items of a run, and search_documents searches it."
                                  + (f" {len(skipped)} files of {source} could not be read." if skipped else ""))
        chat.save()
    return kept


def describes(chat, path, name):
    """The document of an uploaded table if it describes the items of a dataset of this chat, and otherwise None."""
    if _domain._suffix(name) not in _domain.TABLES or path.stat().st_size > 20 * 2 ** 20:
        return None
    datasets = [item for item in chat.data["datasets"] if item["kind"] not in ("table", "graph", "auxiliary")]
    if not datasets:
        return None
    try:
        document = _domain.readFile(path, name)
    except TeachingError:                                              # not a table, and so perhaps a database
        return None
    for dataset in datasets:
        try:
            tokens = _domain.tokensOf(chat.folder / dataset["file"], dataset["profile"].get("separator") or "\t")
        except OSError:
            continue
        if _domain.describesItems(document, tokens):
            return document
    return None


# ---- the knowledge about a run

def knowledge(chat, run):
    """The :class:`~PAMI.agent._domain.Knowledge` about the items of a run, or None if the chat has no document."""
    documents = _teaching.items(chat, "documents")
    if not documents:
        return None
    key = tuple(item["id"] for item in documents), run["id"], run.get("started")
    if getattr(chat, "knowledge", (None,))[0] != key:
        held = _mining.searchable(chat, run)
        chat.knowledge = key, _domain.Knowledge(_teaching.library(chat).documents, held.vocabulary, held.fuzzy)
    return chat.knowledge[1]


def meanings(chat, run):
    """``{item: [texts]}`` for the search of patterns."""
    held = knowledge(chat, run)
    return held.names() if held else {}


def _resolved(chat, run, items):
    """The items of a run for the names that the model or the user wrote; unknown names are kept."""
    held, texts = _mining.searchable(chat, run), meanings(chat, run)
    found = []
    for item in items:
        known, _ = held.read(str(item), texts)
        found += known[:5] or [str(item)]
    return list(dict.fromkeys(found))


def about(chat, run, numbers=None, items=None, k=6):
    """What the documents of the user say about the items of patterns, for the language model."""
    found = _mining.runOf(chat, run)
    wanted = _resolved(chat, found, items or [])
    if numbers:
        held = _mining.searchable(chat, found)
        for number in numbers:
            if not 1 <= number <= len(held.sets):
                raise MiningError(f"{found['id']} has no pattern No. {number}")
            wanted += sorted(held.sets[number - 1])
    if not wanted:
        wanted = topItems(chat, found)
    wanted = list(dict.fromkeys(wanted))[:60]
    held = knowledge(chat, found)
    if held is None:
        lookup = next((item for item in reversed(chat.data.get("lookups", ()))), None)
        return {"run": found["id"], "items": {}, "unknown": wanted, "passages": [], "note":
                "The user does not want to look items up on the web and has given no knowledge; explain from the names of the "
                "items and say so." if lookup and lookup["status"] == "declined" else ASK}
    answer = {"run": found["id"], **held.about(wanted, k)}
    if any(passage.get("fromTheWeb") for passage in answer["passages"]):
        answer["note"] = "An article from the web may be about another meaning of the word; leave it out if it does not fit the data."
    elif not answer["items"] and not answer["passages"]:
        answer["note"] = "The documents name none of these items. Try search_documents with other words, or propose_lookup."
    return answer


def mentioned(chat, text, most=20):
    """What the user's files say about the items that a message names, or whose patterns it names by number, such as
    ``No. 3, 7 of R1``: a note for the language model, which then need not look for them, or an empty text."""
    runs = [run for run in chat.data["runs"] if run["status"] == "ok" and run.get("patterns")]
    if not runs or not _teaching.items(chat, "documents"):
        return ""
    named = {match.upper() for match in re.findall(r"\bR\d+\b", text, re.I)}
    runs = [run for run in runs if run["id"] in named] or runs[-1:]
    words, lines = _spaced(text), {}
    for run in runs[-3:]:
        held, known = _mining.searchable(chat, run), knowledge(chat, run)
        numbers = {int(number) for listed in re.findall(rf"\bNo\.?\s*(\d+(?:(?:\s*,\s*|\s+and\s+)\d+)*) of {run['id']}\b", text, re.I)
                   for number in re.findall(r"\d+", listed)}
        items = {item for number in numbers if 1 <= number <= len(held.sets) for item in held.sets[number - 1]}
        # a number in a sentence is seldom the name of an item
        items |= {item for item in held.vocabulary if not item.isdigit() and len(item) > 1 and f" {_spaced(item).strip()} " in words}
        for item in sorted(items):
            if item in known.meanings and item not in lines and len(lines) < most:
                found = known.about([item], 0)["items"][item]
                lines[item] = f"{item}: {found['meaning'][:300]} ({found['document']}, {found['place']})"
    return "The user's files describe the items of this message: " + " | ".join(lines.values()) if lines else ""


def _spaced(text):
    """A text in which every item stands between spaces, also at a comma or at the end of a sentence."""
    return " " + " ".join(re.sub(r"[,;:!?()\[\]{}\"'`*]|\.(?=\s|$)", " ", text).split()) + " "


def topItems(chat, run, count=20):
    """The items of the patterns with the largest first measure."""
    names, rows = _mining.patterns(chat, dict(run, significance=None))
    if names:
        _, rows = _mining.patterns(chat, dict(run, significance=None), sort=names[0])
    held, found = _mining.searchable(chat, run), {}
    for number, _, _ in rows:
        found.update(dict.fromkeys(sorted(held.sets[number - 1])))
        if len(found) >= count:
            break
    return list(found)[:count]


# ---- looking items up on the web

def lookups(chat):
    return chat.data.setdefault("lookups", [])


def findLookup(chat, name):
    found = next((item for item in lookups(chat) if item["id"] == name), None)
    if found is None:
        raise MiningError(f"there is no lookup {name!r}")
    return found


def proposeLookup(chat, run, terms=None, language="en"):
    """Propose to look items up. ``terms`` is ``{item: words}``; None takes the items of the strongest patterns whose
    names are words and not codes. Nothing is sent before :func:`startLookup`."""
    found = _mining.runOf(chat, run)
    held = _mining.searchable(chat, found)
    if terms is None:
        texts = meanings(chat, found)
        terms = {item: term for item in topItems(chat, found)
                 if (term := _domain.searchTerm(texts[item][0] if texts.get(item) else
                                                _domain.base(item) if held.fuzzy else item))}
        if not terms:
            raise MiningError("the items of these patterns are numbers or codes, which no encyclopedia explains; add a file "
                              "or a link that says what they mean")
    else:
        known = {}
        for item, words in terms.items():
            read, how = held.read('"' + str(item))
            if how != "name":
                raise MiningError(f"{found['id']} has no item {item!r}; use the names of get_patterns")
            if isinstance(words, str) and words.strip():
                known[read[0]] = words.strip()[:100]
        terms = dict(list(known.items())[:_domain._LOOKUPS])
        if not terms:
            raise MiningError("give at least one item with the words to search for")
    if not isinstance(language, str) or not 2 <= len(language) <= 12:
        raise MiningError("the language must be a code such as en or ja")
    lookup = {"id": chat.nextId("lookups"), "run": found["id"], "terms": terms, "language": language, "status": "proposed",
              "position": len(chat.data["messages"]), "added": now()}
    with chat.lock:
        lookups(chat).append(lookup)
        chat.save()
    return lookup


def startLookup(chat, lookup, terms=None, get=None):
    """Send the terms to Wikipedia, after the user has agreed; ``terms`` are those that the user has kept or changed."""
    if lookup["status"] == "done":
        raise MiningError("this lookup has already ended")
    _teaching.requireTools(chat)
    chosen = lookup["terms"] if terms is None else {item: str(terms[item]).strip()[:100] for item in lookup["terms"]
                                                    if str(terms.get(item) or "").strip()}
    if not chosen:
        raise MiningError("choose at least one item")
    document, missing = _domain.lookUp(chosen, lookup["language"], get)
    kept = _teaching.keepDocument(chat, document) if document else None
    with chat.lock:
        lookup.update(status="done", terms=chosen, missing=missing, document=kept["id"] if kept else None)
        chat.data["notes"].append(
            f"The user approved the lookup {lookup['id']}: " + (f"{len(document['passages'])} articles were found; "
                                                                "get_domain_knowledge reads them." if kept else
                                                                "no article was found.")
            + (f" Nothing was found for {len(missing)} items." if missing and kept else ""))
        chat.save()
    return lookup


def declineLookup(chat, lookup):
    with chat.lock:
        if lookup["status"] == "proposed":
            lookup["status"] = "declined"
            chat.data["notes"].append(f"The user declined the lookup {lookup['id']}. Do not propose another one unless asked.")
            chat.save()
    return lookup


def forget(chat, start):
    """Remove the proposals of an answer that failed, whose first message has the position ``start``."""
    chat.data["lookups"] = [item for item in lookups(chat) if item["position"] <= start or item["status"] != "proposed"]
