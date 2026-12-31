"""The files of the chat, which the terminal and the graphical interface share: chats, datasets, results, connections.

Everything is kept in the folder ``chat`` of the cache folder of PAMI (``~/.cache/pami``, or ``$PAMI_CACHE``), which
only the user may read. A chat is a folder with ``chat.json``, its datasets and its results; deleting the chat deletes
the folder. The notes that the user wants to keep for later chats are in ``notes.json``. An API key is written to
``secrets.json`` only when the user asks for it, and is otherwise kept in memory until the program ends.
"""

import json
import os
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone

from PAMI.agent._state import isAlive, thisProcess
from PAMI.assistant._download import cacheFolder

_ID = re.compile(r"[0-9a-f]{12}")
_notesLock = threading.Lock()


def now():
    """The time in UTC; the interface shows it in the time zone of the browser."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def newId():
    return uuid.uuid4().hex[:12]


def root():
    path = cacheFolder() / "chat"
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def writeJson(path, value):
    """Replace a file as a whole, readable by the user only, so that a crash never leaves half a file."""
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
        json.dump(value, file, indent=1)      # ASCII: half of a surrogate pair cannot be written as UTF-8
    temporary.replace(path)


def readJson(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def notes():
    """What the user has asked to remember for later chats: a list of ``{'id', 'text', 'added'}``, the oldest first."""
    return readJson(root() / "notes.json", [])


def addNote(text):
    """Remember a text for later chats; returns the note.

    Raises
    ------
    ValueError
        If the text is empty, or if there are too many notes to give to a model.
    """
    text = " ".join(str(text).split())[:500]
    if not text:
        raise ValueError("the note is empty")
    with _notesLock:
        kept = notes()
        found = next((note for note in kept if note["text"] == text), None)
        if found is None:
            if len(kept) >= 50:
                raise ValueError("there are 50 notes already; delete some of them first")
            found = {"id": newId(), "text": text, "added": now()}
            writeJson(root() / "notes.json", [*kept, found])
    return found


def deleteNote(name):
    """Delete the note with this id; raises KeyError if there is none."""
    with _notesLock:
        kept = notes()
        left = [note for note in kept if note["id"] != name]
        if len(left) == len(kept):
            raise KeyError(name)
        writeJson(root() / "notes.json", left)


class ChatBusy(ValueError):
    """Another program answers in this chat, or runs an algorithm for it, so that it cannot be changed now."""

    def __init__(self):
        super().__init__("another program, such as the terminal beside the browser, works on this chat; wait until "
                         "it has ended")


class Chat:
    """One conversation: its messages, datasets and runs. ``data`` is what ``chat.json`` holds; every change is made
    under ``lock`` and followed by :meth:`save`."""

    def __init__(self, folder, data):
        self.folder = folder
        self.data = data
        self.lock = threading.RLock()
        self.stop = threading.Event()                                  # set when the user stops the reply
        self.answering = threading.Lock()                              # held while a reply is written
        self.cancelled = set()                                         # the runs that the user has stopped
        self._stamp = self._modified()

    def _modified(self):
        try:
            found = (self.folder / "chat.json").stat()
            return found.st_mtime_ns, found.st_ino, found.st_size      # the clock of a file system is coarse
        except OSError:
            return None

    def refresh(self):
        """Read the chat again if another program, such as the terminal beside the browser, has changed it."""
        with self.lock:
            if self._modified() != self._stamp and not self.answering.locked() and not self.runsHere():
                data = readJson(self.folder / "chat.json", None)
                if data is not None:
                    self.data, self._stamp = data, self._modified()

    def runsHere(self):
        """Whether this program executes a run or a study of the chat."""
        return any(process == thisProcess() for process in self._working())

    def _working(self):
        """The processes of the runs and studies that have not ended."""
        return [item.get("process") for item in [*self.data["runs"], *self.data.get("studies", [])]
                if item["status"] in ("running", "checking")]

    def requireFree(self):
        """Raise :class:`ChatBusy` if another program answers in this chat or runs an algorithm for it: the changes of
        one program would overwrite those of the other."""
        if not self.folder.is_dir():
            raise ValueError("another program has deleted this chat; start a new one")
        holder = readJson(self.folder / "busy.json", None)
        if any(process != thisProcess() and isAlive(process) for process in [holder, *self._working()]):
            raise ChatBusy

    def beginAnswer(self):
        """Tell other programs that this one answers in the chat, until :meth:`endAnswer`."""
        self.requireFree()
        self.stop.clear()
        (self.folder / "stop").unlink(missing_ok=True)
        writeJson(self.folder / "busy.json", thisProcess())

    def endAnswer(self):
        (self.folder / "busy.json").unlink(missing_ok=True)

    def requestStop(self, run=None):
        """Stop the answer, or the run with this id, whichever program works on it."""
        if run is None:
            self.stop.set()
        else:
            self.cancelled.add(run)
        try:
            (self.folder / (f"{run}.cancel" if run else "stop")).touch()
        except OSError:                                                # the chat was deleted
            pass

    def stopped(self, run=None):
        """Whether the user, in any program, has stopped the answer or the run, or has deleted the chat."""
        if not self.folder.is_dir():
            return True
        if run is None:
            return self.stop.is_set() or (self.folder / "stop").exists()
        return run in self.cancelled or (self.folder / f"{run}.cancel").exists()

    @property
    def id(self):
        return self.data["id"]

    def save(self, touch=True):
        """Write the chat; ``touch=False`` keeps its place in the list, which is ordered by the time of the last change."""
        with self.lock:
            if self.folder.is_dir():                                   # the chat may have been deleted meanwhile
                if touch:
                    self.data["updated"] = now()
                writeJson(self.folder / "chat.json", self.data)
                self._stamp = self._modified()

    def find(self, kind, name):
        """The dataset or run with this id, or the dataset with this file name (the newest one), or None."""
        items = self.data[kind]
        found = [item for item in items if item["id"].lower() == str(name).strip().lower()]
        found += [item for item in reversed(items) if item.get("name") == name]
        return found[0] if found else None

    def nextId(self, kind):
        """D1, D2, ... for datasets, R for runs, S for studies, B for documents, L for lessons, Q for quizzes
        and W for lookups on the web; the number of a deleted one is not used again."""
        with self.lock:
            number = self.data["counters"][kind] = self.data["counters"].get(kind, 0) + 1
            return {"datasets": "D", "runs": "R", "studies": "S", "documents": "B", "lessons": "L", "quizzes": "Q",
                    "lookups": "W"}[kind] + str(number)


class Store:
    """The chats and connections of the user."""

    def __init__(self):
        self._lock = threading.RLock()
        self._chats = {}
        self._keys = {}                                                # the API keys that are not written to disk
        (root() / "chats").mkdir(exist_ok=True)

    # ---- chats

    def create(self, system, tools, section=None):
        """A new chat, in the section with this id if one is given. The instructions and tools are kept with it, since Claude accepts its own earlier reasoning
        only in an unchanged conversation."""
        name = newId()
        folder = root() / "chats" / name
        folder.mkdir()
        chat = Chat(folder, {"id": name, "title": "New chat", "created": now(), "updated": now(), "model": None,
                             "system": system, "tools": tools, "messages": [], "notes": [], "datasets": [],
                             "runs": [], "counters": {"datasets": 0, "runs": 0}})
        chat.save()
        if section:
            from PAMI.chat import _sections

            try:
                _sections.move(chat, section)
            except KeyError:
                shutil.rmtree(folder, ignore_errors=True)
                raise
        with self._lock:
            self._chats[name] = chat
        return chat

    def chat(self, name):
        """The chat with this id.

        Raises
        ------
        KeyError
            If there is none.
        """
        if not _ID.fullmatch(name or ""):
            raise KeyError(name)
        with self._lock:
            if name in self._chats and not (root() / "chats" / name / "chat.json").exists():
                self._chats.pop(name).stop.set()                       # another program has deleted it
            if name not in self._chats:
                folder = root() / "chats" / name
                data = readJson(folder / "chat.json", None)
                if data is None:
                    raise KeyError(name)
                self._chats[name] = Chat(folder, data)
            chat = self._chats[name]
        chat.refresh()
        with chat.lock:
            for run in chat.data["runs"]:
                if run["status"] in ("running", "checking") and not isAlive(run.get("process")):
                    run.update(status="error", message="the program was closed during the run")
            for study in chat.data.get("studies", []):
                if study["status"] == "running" and not isAlive(study.get("process")):
                    study.update(status="stopped", ended=now())
        return chat

    def chats(self):
        """The id, title, time, section and pin of every chat, the newest first."""
        found = []
        for folder in (root() / "chats").iterdir():
            if _ID.fullmatch(folder.name):
                try:
                    data = self.chat(folder.name).data
                except (KeyError, TypeError):
                    continue
                found.append({key: data[key] for key in ("id", "title", "created", "updated")}
                             | {"section": data.get("section"), "pinned": bool(data.get("pinned"))})
        return sorted(found, key=lambda chat: chat["updated"], reverse=True)

    def delete(self, chat):
        with self._lock, chat.lock:
            chat.stop.set()
            chat.cancelled.update(run["id"] for run in chat.data["runs"])
            shutil.rmtree(chat.folder, ignore_errors=True)
            self._chats.pop(chat.id, None)

    # ---- connections

    def connections(self):
        """{id: {'id', 'vendor', 'label', 'values'}} without the secrets."""
        return readJson(root() / "connections.json", {})

    def saveConnection(self, connection, secrets, remember):
        with self._lock:
            connections = self.connections()
            connections[connection["id"]] = connection
            writeJson(root() / "connections.json", connections)
            stored = readJson(root() / "secrets.json", {})
            stored.pop(connection["id"], None)
            self._keys.pop(connection["id"], None)
            if secrets:
                (stored if remember else self._keys)[connection["id"]] = secrets
            writeJson(root() / "secrets.json", stored)

    def updateConnection(self, name, **values):
        with self._lock:
            connections = self.connections()
            if name in connections:
                connections[name].update(values)
                writeJson(root() / "connections.json", connections)

    def deleteConnection(self, name):
        with self._lock:
            connections = self.connections()
            connections.pop(name, None)
            writeJson(root() / "connections.json", connections)
            stored = readJson(root() / "secrets.json", {})
            stored.pop(name, None)
            writeJson(root() / "secrets.json", stored)
            self._keys.pop(name, None)

    def secrets(self, name):
        return self._keys.get(name) or readJson(root() / "secrets.json", {}).get(name) or {}
