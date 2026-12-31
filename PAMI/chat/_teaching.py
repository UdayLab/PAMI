"""Documents, lessons and quizzes of a chat, for the user, the language model, the terminal and the browser.

The lessons and the questions are made and marked by :mod:`PAMI.agent.teaching`. A lesson or a quiz belongs to the
place of the conversation at which it was opened, as a run does.
"""

import io
import json
import re
import tempfile
from pathlib import Path

from PAMI.agent import _domain
from PAMI.agent.teaching import _learner
from PAMI.agent.teaching._documents import Library, isDocument, readDocument
from PAMI.agent.teaching._export import FORMATS
from PAMI.agent.teaching._lessons import LEVELS, TOPICS, Lesson, teach, topicOf
from PAMI.agent.teaching._questions import Quiz, checked, quiz
from PAMI.agent.teaching._steps import TeachingError
from PAMI.chat import _mining
from PAMI.chat._mining import MiningError
from PAMI.chat._store import now, readJson, writeJson

EXPORTS = {"md": "text/markdown; charset=utf-8", "html": "text/html; charset=utf-8",
           "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
           "ipynb": "application/x-ipynb+json", "gift": "text/plain; charset=utf-8"}
assert set(FORMATS) < set(EXPORTS)
_DOCUMENT_MB = 200
_TOOL = "get_domain_knowledge"


def items(chat, kind):
    """The documents, lessons or quizzes of a chat; a chat of an earlier version has none."""
    return chat.data.setdefault(kind, [])


def find(chat, kind, name):
    found = next((item for item in items(chat, kind) if item["id"].lower() == str(name).strip().lower()), None)
    if found is None:
        raise MiningError(f"there is no {kind[:-1] if kind != 'quizzes' else 'quiz'} {name!r}")
    return found


def _add(chat, kind, item, write=None):
    with chat.lock:
        item = {"id": chat.nextId(kind), **item, "position": len(chat.data["messages"]), "added": now()}
        if write:
            write(item["id"])
        items(chat, kind).append(item)
        if chat.data["title"] == "New chat" and kind != "documents":
            chat.data["title"] = item["title"][:60]
        chat.save()
    return item


def _note(chat, about, text):
    """Tell the model with the next message what the user did; only the last note about a lesson or a quiz is kept."""
    with chat.lock:
        chat.data["notes"] = [note for note in chat.data["notes"] if not note.startswith(about)] + [f"{about} {text}"]
        chat.save()


# ---- documents

class _Joined:
    """A stream whose beginning has already been read."""

    def __init__(self, start, rest):
        self._start, self._rest = io.BytesIO(start), rest

    def read(self, size):
        return self._start.read(size) or self._rest.read(size)


def copyUpload(source, size, path):
    """Write ``size`` bytes of a stream into a file."""
    with open(path, "wb") as file:
        left = size
        while left:
            block = source.read(min(left, 2 ** 20))
            if not block:
                raise MiningError("the upload was interrupted")
            file.write(block)
            left -= len(block)


def addFile(chat, name, source, size, limit, document=None):
    """Add an upload as a document to read or as a dataset to mine, and return ``('documents' or 'datasets', item)``.

    A table that describes the items of a dataset of the chat, one row for each, is a document, and so is every file of a
    zip file (the first one is returned).

    ``document`` is True or False if the user has said which; None lets the suffix, and for a text file its beginning,
    decide.
    """
    start = b""
    while len(start) < min(size, 8192):
        block = source.read(min(size, 8192) - len(start))
        if not block:
            raise MiningError("the upload was interrupted")
        start += block
    source, wanted = _Joined(start, source), document
    if document is None:
        document = isDocument(name, start)
    suffix = _domain._suffix(name)
    if suffix == "zip" or document and suffix in (*_domain.TABLES, *_domain.SUBTITLES, *_domain.IMAGES):
        from PAMI.chat import _knowledge

        return "documents", _knowledge.addUpload(chat, name, source, size, limit)[0][0]
    if not document:
        if wanted is None and suffix in _domain.TABLES and chat.data["datasets"] and size <= 20 * 2 ** 20:
            from PAMI.chat import _knowledge

            with tempfile.TemporaryDirectory(dir=chat.folder) as folder:
                path = Path(folder) / f"table.{suffix}"
                copyUpload(source, size, path)
                described = _knowledge.describes(chat, path, _mining.safeName(name))
                if described:
                    return "documents", _knowledge._keep(chat, [described], [], name)[0]
                with open(path, "rb") as file:
                    return "datasets", _mining.addDataset(chat, name, file, size, limit)
        return "datasets", _mining.addDataset(chat, name, source, size, limit)
    return "documents", _addDocument(chat, _mining.safeName(name), source, size, min(limit, _DOCUMENT_MB * 2 ** 20))


def requireTools(chat):
    """Give a new chat of an earlier version of PAMI the present tools."""
    from PAMI.chat import _tools

    if not any(tool["name"] == _TOOL for tool in chat.data["tools"]):
        if chat.data["messages"]:
            raise MiningError("this chat was begun with an earlier version of PAMI; start a new chat to add documents")
        with chat.lock:
            chat.data.update(system=_tools.SYSTEM_PROMPT, tools=_tools.TOOLS)


def keepDocument(chat, document):
    """Keep the text of a document ``{'name', 'passages'}`` in the chat, and of a table also its cells, but not the file."""
    passages = document["passages"]
    item = {"name": document["name"], "passages": len(passages), "characters": sum(len(p["text"]) for p in passages),
            "places": len({p["place"] for p in passages}), "begins": passages[0]["place"], "ends": passages[-1]["place"],
            **{key: document[key] for key in ("address", "web") if document.get(key)}}
    if document.get("table"):
        item["columns"] = document["table"]["columns"][:60]

    def write(name):                                                   # before the document is listed
        writeJson(chat.folder / f"{name}.document.json", passages)
        if document.get("table"):
            writeJson(chat.folder / f"{name}.table.json", document["table"])

    return _add(chat, "documents", item, write)


def _addDocument(chat, name, source, size, limit):
    if size > limit:
        raise MiningError(f"the document is larger than the limit of {limit // 2 ** 20} MB")
    requireTools(chat)
    with tempfile.TemporaryDirectory(dir=chat.folder) as folder:
        path = Path(folder) / ("document." + (name.rsplit(".", 1)[-1].lower() if "." in name else "txt"))
        copyUpload(source, size, path)
        passages = readDocument(path, name)
    item = keepDocument(chat, {"name": name, "passages": passages})
    with chat.lock:
        chat.data["notes"].append(f"The user added the document {item['id']} ({name}): {item['characters']} characters, "
                                  f"from {item['begins']} to {item['ends']}. search_documents reads it, and "
                                  "get_domain_knowledge finds what it says about the items of a run.")
        chat.save()
    return item


def documentNames(chat):
    """The documents whose text a request may hold; a removed one can still be quoted in the messages."""
    names = [item["name"] for item in items(chat, "documents") if not item.get("web")]          # what is public may be sent
    removed = chat.data["counters"].get("documents", 0) > len(items(chat, "documents"))
    return names + ["removed documents that the messages quote"] * removed


def removeDocument(chat, name, ofSection=False):
    """Remove a document; one of the section of the chat only if ``ofSection`` says that the section has lost it."""
    from PAMI.chat import _sections

    if not ofSection:
        _sections.requireOwn(chat, name)
    item = find(chat, "documents", name)
    with chat.lock:
        items(chat, "documents").remove(item)
        for kind in ("document", "table"):
            (chat.folder / f"{item['id']}.{kind}.json").unlink(missing_ok=True)
        chat.data["notes"].append(f"The user removed the document {item['id']} ({item['name']}).")
        chat.save()


def library(chat):
    """The documents of the chat, ready to be searched; kept until the documents change."""
    names = tuple(item["id"] for item in items(chat, "documents"))
    if getattr(chat, "library", (None,))[0] != names:
        documents = {}
        for item in items(chat, "documents"):
            try:
                passages = json.loads((chat.folder / f"{item['id']}.document.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raise MiningError(f"the text of {item['id']} is missing; add the document again") from None
            documents[item["id"]] = {"name": item["name"], "passages": passages, "web": item.get("web"),
                                     "table": readJson(chat.folder / f"{item['id']}.table.json", None)}
        chat.library = (names, Library(documents))
    return chat.library[1]


def searchDocuments(chat, query, document=None):
    if not items(chat, "documents"):
        raise MiningError("the user has added no document")
    if document is not None:
        document = find(chat, "documents", document)["id"]
    found = library(chat).search(query, 6, document)
    return {"passages": found} if found else {"passages": [], "note": "no passage shares a word with the query; try "
                                              "other words, also in the language of the document"}


# ---- lessons

def _level(level):
    return level or _learner.learner()["preferences"].get("level", LEVELS[0])


def topicOfChat(chat):
    """The topic that the conversation is about: that of its last lesson, quiz or run, or None."""
    known = [(item["added"], item["topic"]) for kind in ("lessons", "quizzes") for item in items(chat, kind)
             if item["topic"] in TOPICS]
    for run in chat.data["runs"]:
        entry = _mining.resolve(run["algorithm"])
        topic = "closed" if entry["family"] == "frequentPattern" and entry["output"] in ("closed", "maximal") else {
            "frequentPattern": "frequent", "periodicFrequentPattern": "periodic", "highUtilityPattern": "utility",
            "sequentialPattern": "sequential"}.get(entry["family"])
        if topic:
            known.append((run["added"], topic))
    return max(known, key=lambda item: item[0])[1] if known else None


def startLesson(chat, topic, level=None, dataset=None, algorithm=None, thresholds=None):
    """Open a lesson in the chat, on the example of the topic or on a dataset of the user."""
    database, sep = None, "\t"
    if dataset:
        found = chat.find("datasets", dataset)
        if found is None:
            raise MiningError(f"there is no dataset {dataset!r}")
        wanted, kind = TOPICS[topicOf(topic)]["database"], found["profile"]["kind"]
        if kind != wanted and kind != "transactional or temporal":
            raise MiningError(f"this lesson needs a {wanted} database, but {found['id']} is read as {kind}")
        database, sep = chat.folder / found["file"], found["profile"].get("separator") or "\t"
        dataset = found["id"]
    lesson = teach(topic, _level(level), database, sep, algorithm, **(thresholds or {}))
    item = _add(chat, "lessons", dict(lesson, step=0, dataset=dataset or None))
    _note(chat, f"Lesson {item['id']}:", f"it is open on {item['title']}, level {item['level']}; the user is at step 1, "
          f"{item['steps'][0]['title']}")
    return item


def moveLesson(chat, name, step):
    """Go to a step of a lesson, counted from 0."""
    item = find(chat, "lessons", name)
    if isinstance(step, bool) or not isinstance(step, int) or not 0 <= step < len(item["steps"]):
        raise MiningError(f"the lesson has the steps 1 to {len(item['steps'])}")
    item["step"] = step
    _note(chat, f"Lesson {item['id']}:", f"{item['title']}, level {item['level']}; the user is now at step {step + 1} of "
          f"{len(item['steps'])}, {item['steps'][step]['title']}")
    return item


def readLesson(chat, name, step=None):
    """A step of a lesson for the language model. The steps of a lesson on the user's data hold rows of it, which no model
    receives, since the chat may be continued with one on another computer."""
    item = find(chat, "lessons", name)
    number = item["step"] + 1 if step is None else step
    if not 1 <= number <= len(item["steps"]):
        raise MiningError(f"the lesson has the steps 1 to {len(item['steps'])}")
    chosen, text = item["steps"][number - 1], None
    if item["dataset"] and number not in (1, 2, len(item["steps"])):
        text = "This step shows rows of the user's data, which you do not receive. Explain the idea without the numbers."
    return {"lesson": item["id"], "topic": item["topic"], "level": item["level"], "thresholds": item["values"],
            "steps": [entry["title"] for entry in item["steps"]], "step": number, "title": chosen["title"],
            "text": text or chosen["text"]}


# ---- quizzes

def startQuiz(chat, topic, questions=5, formats=None, level=None):
    """Open a quiz with computed questions; the concepts that the learner finds difficult come first."""
    if formats is not None and not (isinstance(formats, list) and all(isinstance(name, str) for name in formats)):
        raise MiningError("the formats of a quiz are a list of names")
    key, preferred = topicOf(topic), _learner.learner()["preferences"]
    made = quiz(key, questions, formats or preferred.get("formats"), _level(level), focus=_learner.weak(key))
    return _open(chat, made)


def _open(chat, made):
    item = _add(chat, "quizzes", dict(made, answers=None, results=None))
    _note(chat, f"Quiz {item['id']}:", "the user has not answered it yet")
    return item


def writeQuiz(chat, title, questions, topic=None):
    """Open a quiz that the language model has written. With documents in the chat every question must quote one."""
    held = library(chat) if items(chat, "documents") else None
    good, problems = checked(questions, held)
    if not good:
        raise MiningError("no question can be used. " + " | ".join(problems)[:3000])
    names = [question["source"]["name"] for question in good if "source" in question]
    try:
        subject = topicOf(topic) if topic else None
    except TeachingError:
        subject = None
    item = _open(chat, Quiz(title=" ".join(title.split())[:100] or "Quiz", questions=good, level=_level(None),
                            topic=subject or (names[0] if names else "other")))
    return item, problems


def _score(results):
    marked = [result["points"] for result in results if result["points"] is not None]
    return sum(marked), len(marked)


def submit(chat, name, answers):
    """Mark the answers of a quiz, one for each question; it can be answered once."""
    item = find(chat, "quizzes", name)
    if item["results"] is not None:
        raise MiningError("this quiz has been answered; open a new one")
    results = Quiz(item).grade(answers)
    with chat.lock:
        item.update(answers=answers, results=results)
        chat.save()
    _learner.record(item["topic"], [(question["concept"], result["points"])
                                    for question, result in zip(item["questions"], results)])
    _noteResult(chat, item)
    return item


def judge(chat, name, number, points):
    """The learner compares the answer to an open question with the model answer: 0, 0.5 or 1 point."""
    item = find(chat, "quizzes", name)
    if item["results"] is None or not isinstance(number, int) or not 1 <= number <= len(item["questions"]):
        raise MiningError("answer the quiz first")
    question, result = item["questions"][number - 1], item["results"][number - 1]
    if question["kind"] != "open" or result["points"] is not None or points not in (0, 0.5, 1) or isinstance(points, bool):
        raise MiningError("only an open question that has not been judged can be given 0, 0.5 or 1 point")
    with chat.lock:
        result.update(points=points, right=points == 1)
        chat.save()
    _learner.record(item["topic"], [(question["concept"], points)])
    _noteResult(chat, item)
    return item


def _noteResult(chat, item):
    reached, asked = _score(item["results"])
    wrong = [f"{number} ({question['concept']})" for number, (question, result) in
             enumerate(zip(item["questions"], item["results"]), 1) if result["right"] is False]
    _note(chat, f"Quiz {item['id']}:", f"the user has answered it: {round(reached, 2):g} of {asked} points"
          + (f"; not right: {', '.join(wrong)}" if wrong else "") + ". get_quiz shows the answers.")


def summary(item):
    """The result of a quiz in one line."""
    reached, asked = _score(item["results"])
    still = sum(result["points"] is None for result in item["results"])
    return f"{round(reached, 2):g} of {asked} points" + (f"; {still} open question{'s' if still > 1 else ''} to compare" if still else "")


def publicQuiz(item):
    """A quiz for the page or the model: before it is answered without the solutions."""
    if item["results"] is not None:
        return dict(item, summary=summary(item))
    hidden = ("answer", "explanation", "source")
    return dict(item, questions=[{key: value for key, value in question.items() if key not in hidden}
                                 for question in item["questions"]])


def readQuiz(chat, name):
    item = publicQuiz(find(chat, "quizzes", name))
    if item["results"] is None:
        return {"quiz": item["id"], "title": item["title"], "questions": item["questions"],
                "note": "The user has not answered yet, so that the solutions are hidden. Give hints, not the answer."}
    return {"quiz": item["id"], "title": item["title"], "result": item["summary"], "questions": [
        {"number": number, "question": question["prompt"], "options": question.get("options") or question.get("right"),
         "answer of the user": answer, "right": result["right"], "solution": result["solution"]}
        for number, (question, answer, result) in enumerate(zip(item["questions"], item["answers"], item["results"]), 1)]}


# ---- the learner, and files

def readLearner():
    found = _learner.learner()
    return {"preferences": found["preferences"], "results": found["results"], "advice": _learner.advice()}


def export(chat, name, form, solutions=False):
    """A lesson or a quiz as ``(file name, bytes, content type)``."""
    if form not in EXPORTS:
        raise MiningError(f"the formats are {', '.join(EXPORTS)}")
    lesson = str(name).upper().startswith("L")
    if lesson and form == "gift":
        raise MiningError("only a quiz can be saved in the format gift")
    item = find(chat, "lessons" if lesson else "quizzes", name)
    if not lesson and item["results"] is None and (solutions or form == "gift") and not item.get("revealed"):
        raise MiningError("answer the quiz first; the solutions can be saved afterwards")
    title = re.sub(r"[^\w]+", "_", item["title"]).strip("_") + ("_solutions" if solutions else "")
    with tempfile.TemporaryDirectory(dir=chat.folder) as folder:
        path = Path(folder) / f"file.{form}"
        Lesson(item).save(path) if lesson else Quiz(item).save(path, solutions)
        return f"{title}.{form}", path.read_bytes(), EXPORTS[form]


def reveal(chat, name):
    """Give up on answering a quiz and show its solutions, for a teacher who wants to print or import it."""
    item = find(chat, "quizzes", name)
    with chat.lock:
        item["revealed"] = True
        chat.save()
    return item


def takeBack(chat, start):
    """Remove the lessons and quizzes that an unfinished turn has opened; the caller holds the lock and saves."""
    for kind in ("lessons", "quizzes"):
        chat.data[kind] = [item for item in items(chat, kind) if item["position"] <= start]

