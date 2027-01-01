"""Shared state of a PAMI-Agent experiment: its states, the typed messages of the agents and the provenance ledger.

An experiment lives in a folder that holds everything needed to audit and repeat it:

- ``ledger.jsonl``: one entry per tool call or decision, each with the SHA-256 of the previous entry, so that an entry
  that is changed, removed or reordered afterwards is detected by :meth:`Ledger.verify`;
- ``ledger.head.json``: the number of entries and the hash of the last one, rewritten after every entry, so that
  entries removed from the end of the ledger are detected as well;
- ``messages.jsonl``: the messages that the agents exchanged;
- ``state.json``: the current state and its history;
- the artifacts (samples of the database, pattern files, the report), referred to by the messages by name.

Messages carry references to artifacts and small summaries, never the database or a full set of patterns.
"""

import datetime
import hashlib
import json
import os
import time as _clock
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

JST = datetime.timezone(datetime.timedelta(hours=9), "JST")

# state -> states it may move to
TRANSITIONS = {
    "CREATED": {"PROFILED", "REQUIRES_USER_INPUT", "FAILED", "CANCELLED"},
    "REQUIRES_USER_INPUT": {"CREATED", "CANCELLED"},
    "PROFILED": {"PLANNED", "REQUIRES_USER_INPUT", "FAILED", "CANCELLED"},
    "PLANNED": {"AWAITING_APPROVAL", "EXECUTING", "FAILED", "CANCELLED"},
    "AWAITING_APPROVAL": {"EXECUTING", "PLANNED", "FAILED", "CANCELLED"},
    "EXECUTING": {"EVALUATING", "FAILED", "CANCELLED"},
    "EVALUATING": {"VALIDATING", "EXECUTING", "FAILED", "CANCELLED"},
    "VALIDATING": {"COMPLETED", "EXECUTING", "VALIDATION_FAILED", "FAILED", "CANCELLED"},
    "COMPLETED": set(),
    "VALIDATION_FAILED": set(),
    "FAILED": set(),
    "CANCELLED": set(),
}
FINAL = {state for state, following in TRANSITIONS.items() if not following}


def now():
    """The current time in JST, as an ISO 8601 string."""
    return datetime.datetime.now(JST).isoformat(timespec="seconds")


def sha256(path, chunk=1 << 20):
    """The SHA-256 of a file, as a hexadecimal string."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def thisProcess():
    """This program, as ``[pid, time of its start]``: the system uses a pid again after a program has ended."""
    import psutil

    return [os.getpid(), psutil.Process().create_time()]


def isAlive(process):
    """Whether the program that :func:`thisProcess` described is still running."""
    import psutil

    if not isinstance(process, list) or len(process) != 2:             # an earlier version wrote the pid alone
        return isinstance(process, int) and psutil.pid_exists(process)
    try:
        return abs(psutil.Process(process[0]).create_time() - process[1]) < 1
    except psutil.Error:
        return False


@dataclass
class Message:
    """A message between two agents.

    ``kind`` is one of task, result, proposal, objection, approvalRequest, approval, event or error. ``artifacts``
    names the files of the experiment folder that the message refers to, and ``evidence`` the ledger entries that
    support its payload.
    """

    sender: str
    receiver: str
    kind: str
    payload: dict = field(default_factory=dict)
    status: str = "ok"
    artifacts: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    parent: str = None
    id: str = field(default_factory=lambda: "msg_" + uuid.uuid4().hex[:12])
    time: str = field(default_factory=now)


class Ledger:
    """Append-only record of the tool calls and decisions of an experiment, chained by SHA-256."""

    def __init__(self, path):
        self.path = Path(path)
        self.entries, self.torn = [], False
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    self.entries += [json.loads(line)] if line.strip() else []
                except ValueError:                                 # torn by a crash; verify() finds that it is missing
                    self.torn = True

    @staticmethod
    def _digest(entry):
        content = {key: value for key, value in entry.items() if key != "hash"}
        return hashlib.sha256(json.dumps(content, sort_keys=True, default=str).encode()).hexdigest()

    @property
    def headPath(self):
        """The file that holds the number of entries and the hash of the last entry."""
        return self.path.with_name(self.path.stem + ".head.json")

    def record(self, agent, action, arguments=None, result=None):
        """Append an entry and return its id (L1, L2, ...).

        The entry is converted to its JSON form before it is hashed, so that the hash computed when the ledger is
        read again (where, for example, the int keys of a dict have become strings) is the same.
        """
        entry = {"id": f"L{len(self.entries) + 1}", "time": now(), "agent": agent, "action": action,
                 "arguments": arguments or {}, "result": result,
                 "previous": self.entries[-1]["hash"] if self.entries else None}
        entry = json.loads(json.dumps(entry, default=str))
        entry["hash"] = self._digest(entry)
        with open(self.path, "a", encoding='utf-8') as file:
            file.write(json.dumps(entry) + "\n")
        self.entries.append(entry)
        temporary = self.headPath.with_name(self.headPath.name + ".tmp")
        temporary.write_text(json.dumps({"count": len(self.entries), "head": entry["hash"]}))
        temporary.replace(self.headPath)
        return entry["id"]

    def get(self, entryId):
        """The entry with the given id.

        Raises
        ------
        KeyError
            If the ledger has no such entry.
        """
        for entry in self.entries:
            if entry["id"] == entryId:
                return entry
        raise KeyError(f"the ledger has no entry {entryId!r}")

    def verify(self):
        """True if no entry was changed, removed or reordered since it was written.

        The chain of hashes detects an entry that is changed, removed or reordered before the last one; the head file
        (:attr:`headPath`), which records the number of entries and the hash of the last one, detects entries removed
        from the end. A ledger with entries but without its head file is therefore not verified. Since both files
        lie in the experiment folder, the check detects accidental or partial changes, not a rewrite of both files.
        """
        if self.torn:
            return False
        previous = None
        for number, entry in enumerate(self.entries, 1):
            if entry["id"] != f"L{number}" or entry["previous"] != previous or entry["hash"] != self._digest(entry):
                return False
            previous = entry["hash"]
        if not self.headPath.exists():
            return not self.entries
        try:
            head = json.loads(self.headPath.read_text())
        except (OSError, ValueError):
            return False
        return head.get("count") == len(self.entries) and head.get("head") == previous


class Experiment:
    """The folder, state, messages and ledger of one experiment."""

    def __init__(self, folder, objective=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.id = self.folder.name
        self.ledger = Ledger(self.folder / "ledger.jsonl")
        self.messages = []
        self.rejected = []                                              # the readings that the user has corrected
        self.intent, self.traces, self.results = [], {}, {}                 # how a request was read (PAMI.agent._intent)
        stateFile = self.folder / "state.json"
        if stateFile.exists():
            saved = json.loads(stateFile.read_text())
            self.state, self.history, self.objective = saved["state"], saved["history"], saved["objective"]
            self.created = saved.get("created", 0)
        else:
            self.state, self.history, self.objective = "CREATED", [["CREATED", now(), ""]], objective
            self.created = _clock.time_ns()                            # orders the experiments of the same second
            self._save()

    def _save(self):
        (self.folder / "state.json").write_text(json.dumps(
            {"id": self.id, "objective": self.objective, "state": self.state, "history": self.history,
             "created": self.created}, indent=1))

    def move(self, state, reason=""):
        """Move to ``state``.

        Raises
        ------
        ValueError
            If the experiment cannot move from its current state to ``state``.
        """
        if state not in TRANSITIONS.get(self.state, ()):
            raise ValueError(f"an experiment cannot move from {self.state} to {state}")
        self.state = state
        self.history.append([state, now(), reason])
        self._save()

    def send(self, message):
        """Store a message and return it."""
        self.messages.append(message)
        with open(self.folder / "messages.jsonl", "a", encoding='utf-8') as file:
            file.write(json.dumps(asdict(message), default=str) + "\n")
        return message

    def path(self, name):
        """The path of an artifact of the experiment."""
        return self.folder / name
