"""The chat of PAMI in a terminal. It uses the same chats, models and permissions as the graphical interface."""

import getpass
import re
import shlex
import time
from pathlib import Path

from PAMI.agent._terms import TERMS_SUMMARY, acceptTerms, termsAccepted
from PAMI.chat import _mining, _tools
from PAMI.chat._conversation import Models, PermissionNeeded, answer
from PAMI.chat._providers import ChatError, vendors
from PAMI.chat._store import Store, addNote, deleteNote, notes

HELP = """Write what you want to know, or a command:
  /add FILE               add a dataset (txt, csv, tsv, xlsx, parquet, json, ...)
  /example                add a small example dataset
  /datasets               the datasets of this chat
  /kind D1 KIND           read a dataset as another kind (transactional, temporal, ...)
  /prepare D1 KIND [item=COLUMN ...]  turn a table into a database, step by step
  /runs                   the runs of this chat
  /run R1                 start a proposed run, or run it again with other values
  /run D1 ALGORITHM minSup=0.1 ...   run an algorithm of your choice
  /patterns R1 [WORDS]    show patterns, those that contain the words
  /significant R1 [FILE.csv]         show (and save) the patterns that are not due to chance
  /save R1 FILE.csv [WORDS]          save patterns (csv, tsv, xlsx, json)
  /models                 choose or add a language model
  /memory, /forget N      show or delete the notes that are kept for later chats; /remember TEXT adds one
  /new, /chats, /open N   start, list and open chats
  /delete                 delete this chat with its datasets and results
  /quit                   leave; the chat is kept
Ctrl-C stops an answer or a run."""

_ESCAPES = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def clean(text):
    """Text of a model or a dataset without control characters, which could rewrite the screen of the terminal."""
    return _ESCAPES.sub("", str(text))


def shown(value):
    """A measure as text: every digit of a whole number, six digits of another one, and nothing for None."""
    if value is None:
        return ""
    return str(int(value)) if float(value).is_integer() else f"{value:.6g}"


class Terminal:
    """A conversation in the terminal.

    Parameters
    ----------
    read : collections.abc.Callable
        Reads a line after showing a prompt.
    write : collections.abc.Callable
        Prints, with the interface of :func:`print`.
    readSecret : collections.abc.Callable
        Reads a line without showing it.
    """

    def __init__(self, read=input, write=print, readSecret=getpass.getpass):
        self._read, self._write, self._readSecret = read, write, readSecret
        self._store = Store()
        self._models = Models(self._store)
        self._chat = None
        self._listed = []

    # ---- the conversation

    def run(self, datasets=(), last=False, question=None):
        """Talk until the user leaves; returns 0."""
        try:
            import readline  # noqa: F401  (line editing and history for input())
        except ImportError:
            pass
        self._write("PAMI chat. /help lists the commands, /quit leaves.\n")
        self._terms()
        chats = self._store.chats() if last else []
        if chats:
            self._open(chats[0]["id"])
        else:
            self._new()
        for path in datasets:
            self._guard(self._add, path)
        if question:
            self._guard(self._ask, question)
        elif not self._chat.data["datasets"]:
            self._write("Add your data with /add FILE, or try /example.")
        try:
            while True:
                try:
                    line = self._read("\nyou> ").strip()
                except KeyboardInterrupt:
                    self._write("\n(/quit leaves)")
                    continue
                except EOFError:
                    break
                if line in ("/quit", "/exit"):
                    break
                if line:
                    self._guard(self._command if line.startswith("/") else self._ask, line)
        finally:
            self._models.close()
        return 0

    def _guard(self, function, *arguments):
        """Call a function and show its error, so that a mistake never ends the conversation."""
        self._chat.refresh()                                           # the browser may show the same chat
        try:
            function(*arguments)
        except (ValueError, ChatError) as error:                       # MiningError is a ValueError
            self._write(f"! {clean(error)}")
        except (KeyboardInterrupt, EOFError):
            self._write("\n(stopped)")
        except Exception as error:                                     # a defect must not end the conversation either
            self._write(f"! {type(error).__name__}: {clean(error)}")

    def _terms(self):
        if termsAccepted() is None:
            self._write(TERMS_SUMMARY)
            try:
                acceptTerms(self._yes("Do you accept the terms of use? The chat runs in either case."))
            except (KeyboardInterrupt, EOFError):
                self._write()

    def _yes(self, question):
        return self._read(question + " [y/N] ").strip().lower() in ("y", "yes")

    def _ask(self, text):
        if self._chat.data["model"] is None:
            self._chooseModel()
            if self._chat.data["model"] is None:
                return
        while True:
            try:
                events = answer(self._chat, self._models, text)
                break
            except PermissionNeeded as needed:
                self._write(f"\nThis model is not on your computer. Your messages and saved notes, the names, columns "
                            f"and statistics of your datasets, and the patterns that the model asks for, with the "
                            f"names of their items, will be sent to {clean(needed.address)}. The rows of your datasets "
                            f"are not sent. The terms and the privacy policy of that service apply.")
                if not self._yes("Send them?"):
                    self._write("Nothing was sent. /models chooses another model.")
                    return
                self._models.allow(self._chat.data["model"]["connection"])
        for kind, name in self._show(events):
            if kind == "run":
                self._decide(self._chat.find("runs", name))
            else:
                self._steps(self._dataset(name))

    def _show(self, events):
        """Print an answer while it is written; returns what was proposed, as (kind, id)."""
        proposed, middle = [], False
        self._write("\nPAMI> ", end="", flush=True)
        iterator = iter(events)
        while True:
            try:
                event = next(iterator, None)
            except KeyboardInterrupt:                                  # the generator has taken the turn back
                self._write("\n(stopped; the question was taken back)")
                return []
            if event is None:
                break
            if event["type"] == "text":
                self._write(clean(event["text"]), end="", flush=True)
                middle = True
            elif event["type"] == "tool":
                self._write(("\n" if middle else "") + f"[{clean(event['name']).replace('_', ' ')}] ", end="",
                            flush=True)
                middle = False
            elif event["type"] == "run":
                proposed.append(("run", event["run"]))
            elif event["type"] == "preparation":
                proposed.append(("preparation", event["dataset"]))
            elif event["type"] == "restart":
                self._write("\n(the answer starts again)")
            elif event["type"] == "check":
                mark = "" if event["status"] == "supported" else "! "
                self._write(f"\n{mark}({clean(event['text'])})")
            elif event["type"] == "notice":
                self._write(f"({event['text']})")
            elif event["type"] == "error":
                self._write(f"\n! {clean(event['text'])}")
                return []
        self._write()
        return proposed

    # ---- runs

    def _decide(self, run):
        """Show a proposed run and let the user start, change or refuse it."""
        while run["status"] != "ok":
            self._write(f"\n{run['id']}: {run['name']} ({run['family']}) on {run['dataset']}")
            if run["reason"]:
                self._write(f"  {clean(run['reason'])}")
            for name, value in run["parameters"].items():
                self._write(f"  {name} = {clean(value)}")
            self._write(f"  at most {run['seconds']} s and {run['memoryMB']} MB")
            choice = self._read("Run it? [y]es, [n]o, or new values such as minSup=0.2 seconds=600: ").strip()
            if choice.lower() in ("", "n", "no"):
                self._write(f"Not started. /run {run['id']} starts it later.")
                return
            changes = {} if choice.lower() in ("y", "yes") else self._values(choice)
            limits = {}
            for name, key in (("seconds", "seconds"), ("memoryMB", "memory")):
                if name in changes:
                    limits[key] = _mining._number(changes.pop(name))
            try:
                _mining.start(self._chat, run, {**run["parameters"], **changes}, **limits)
            except ValueError as error:
                self._write(f"! {clean(error)}")
                continue
            self._wait(run)
            return
        self._table(run)

    @staticmethod
    def _values(text):
        pairs = [part.partition("=") for part in shlex.split(text)]
        if not all(name and sign for name, sign, _ in pairs):
            raise ValueError("write values as name=value, separated by spaces")
        return {name: value for name, _, value in pairs}

    def _wait(self, run):
        started = time.time()
        while run["status"] in ("running", "checking"):
            try:
                self._write(f"\r{'Checking the result' if run['status'] == 'checking' else 'Running'} ... "
                            f"{time.time() - started:.0f} s ", end="", flush=True)
                time.sleep(0.2)
            except KeyboardInterrupt:
                self._chat.requestStop(run["id"])
        self._write()
        if run["status"] != "ok":
            self._write(f"! {run['id']} ended without a result: {clean(run.get('message') or run['status'])}")
            return
        self._table(run)
        if run["patterns"] and self._chat.data["model"] and self._yes("Shall the model explain them?"):
            self._ask(f"Explain the most interesting patterns of {run['id']}.")

    def _table(self, run, search="", limit=15, significant=False):
        names, rows = _mining.patterns(self._chat, run, search, significant=significant)
        if names:
            _, rows = _mining.patterns(self._chat, run, search, sort=names[0], significant=significant)
        checked = run.get("check") or {}
        note = {"validated": "The result agrees with the definition of the patterns.",
                "failed": "WARNING: the result does not agree with the definition of the patterns."}
        self._write(f"{run['id']}: {len(rows)} patterns" + (f" of {run['patterns']}" if search or significant else "")
                    + f", {run.get('runtime')} s. {note.get(checked.get('status'), '')}")
        width = min(60, max([len("Pattern")] + [len(clean(", ".join(items))) for _, items, _ in rows[:limit]]))
        if rows:
            self._write(f"{'No.':>6}  {'Pattern':<{width}}  " + "  ".join(clean(name) for name in names))
        for number, items, values in rows[:limit]:
            text = clean(", ".join(items))
            text = text if len(text) <= width else text[:width - 3] + "..."
            measures = "  ".join(shown(value).rjust(len(name))
                                 for name, value in zip(names, values))
            self._write(f"{number:>6}  {text:<{width}}  {measures}")
        if len(rows) > limit:
            self._write(f"... and {len(rows) - limit} more")
        if rows:
            self._write(f"/save {run['id']} patterns.csv saves them.")

    # ---- commands

    def _command(self, line):
        name, _, rest = line.partition(" ")
        rest = rest.strip()
        if name == "/remember" and rest or name == "/add" and Path(rest).expanduser().is_file():
            arguments = [rest]                                         # as it is, with its apostrophes and spaces
        elif name == "/patterns":
            arguments = rest.split()
        else:
            arguments = shlex.split(rest)
        commands = {"/help": (0, 0, lambda: self._write(HELP)), "/add": (1, 1, self._add),
                    "/example": (0, 0, self._example), "/datasets": (0, 0, self._datasets),
                    "/kind": (2, 2, self._kind), "/prepare": (2, 9, self._prepare),
                    "/runs": (0, 0, self._runs), "/run": (1, 99, self._start),
                    "/patterns": (1, 99, self._patterns), "/save": (2, 99, self._save),
                    "/significant": (1, 2, self._significant),
                    "/models": (0, 0, self._chooseModel), "/new": (0, 0, self._new),
                    "/memory": (0, 0, self._memory), "/forget": (1, 1, self._forget),
                    "/remember": (1, 999, self._remember),
                    "/chats": (0, 0, self._chats),
                    "/open": (1, 1, self._openListed), "/delete": (0, 0, self._delete)}
        if name not in commands:
            raise ValueError(f"unknown command {name}; /help lists the commands")
        if name in ("/add", "/example", "/kind", "/prepare", "/run", "/significant"):
            self._chat.requireFree()
        low, high, function = commands[name]
        if not low <= len(arguments) <= high:
            raise ValueError(f"{name} is not complete; /help shows how it is written")
        function(*arguments)

    def _add(self, path):
        path = Path(path).expanduser()
        if not path.is_file():
            raise ValueError(f"there is no file {path}")
        with open(path, "rb") as file:
            dataset = _mining.addDataset(self._chat, path.name, file, path.stat().st_size, 2 ** 40)
        self._describe(dataset)

    def _example(self):
        self._describe(_mining.exampleDataset(self._chat))

    def _describe(self, dataset):
        found = dataset["profile"]
        if found["kind"] == "table":
            self._write(f"{dataset['id']}: {clean(dataset['name'])}, a table with {found['rows']} rows and the columns "
                        f"{clean(', '.join(found['columns']))}. Say what you want to find, or prepare it with "
                        f"/prepare {dataset['id']} transactional.")
            return
        text = f"{dataset['id']}: {clean(dataset['name'])}, read as {found['kind']}"
        if "transactions" in found:
            text += (f", {found['transactions']} transactions, {found.get('items')} items, "
                     f"{found.get('averageLength')} items per transaction on average")
        self._write(text)
        if found["kind"] not in _mining.KINDS:
            self._write(f"The kind is not certain. /kind {dataset['id']} KIND sets it; the kinds are "
                        f"{', '.join(_mining.KINDS)}.")

    def _datasets(self):
        for dataset in self._chat.data["datasets"]:
            self._describe(dataset)
        if not self._chat.data["datasets"]:
            self._write("No datasets yet: /add FILE, or /example.")

    def _dataset(self, name):
        dataset = self._chat.find("datasets", name)
        if dataset is None:
            raise ValueError(f"there is no dataset {name}; /datasets lists them")
        return dataset

    def _kind(self, name, kind):
        dataset = self._dataset(name)
        _mining.changeDataset(self._chat, dataset, kind=kind)
        self._describe(dataset)

    def _prepare(self, name, target, *options):
        dataset = self._dataset(name)
        _mining.prepareDataset(self._chat, dataset, target, self._values(shlex.join(options)))
        self._steps(dataset)

    def _steps(self, dataset):
        """Ask for every step of a preparation, until it has ended or the user stops it."""
        self._write(f"\nPreparation of {dataset['id']} as a {dataset['preparation']['target']} database. Your file is "
                    f"not changed.")
        while dataset.get("preparation"):
            step = dataset["preparation"]["next"]
            self._write(f"  {step['number']}. {clean(step['name'])}: {clean(step['summary'])}")
            try:
                approved = self._yes("Approve?" + (" The preparation needs this step." if step["required"] else ""))
            except (KeyboardInterrupt, EOFError):
                _mining.cancelPreparation(self._chat, dataset)
                raise
            prepared = _mining.answerStep(self._chat, dataset, step["name"], approved)
            if prepared:
                self._describe(prepared)

    def _runs(self):
        for run in self._chat.data["runs"]:
            self._write(clean(_mining.summary(run, forUser=True)))
        if not self._chat.data["runs"]:
            self._write("No runs yet.")

    def _run(self, name):
        run = self._chat.find("runs", name)
        if run is None:
            raise ValueError(f"there is no run {name}; /runs lists them")
        return run

    def _start(self, name, *arguments):
        if self._chat.find("datasets", name) and arguments:
            run = _mining.propose(self._chat, name, arguments[0], self._values(shlex.join(arguments[1:])))
        else:
            run = self._run(name)
            if run["status"] == "ok" or arguments:
                values = {**run["parameters"], **self._values(shlex.join(arguments))}
                run = _mining.propose(self._chat, run["dataset"], run["algorithm"], values)
        self._decide(run)

    def _patterns(self, name, *words):
        self._table(self._run(name), " ".join(words), 50)

    def _significant(self, name, path=None):
        run = self._run(name)
        outcome = _mining.significance(self._chat, run)
        self._write(f"{outcome['significant']} of {outcome['tested']} tested patterns are significant at "
                    f"{outcome['alpha']}, corrected for multiple testing"
                    + (f"; {outcome['untested']} were not tested." if outcome["untested"] else "."))
        if path:
            self._save(name, path, significant=True)
        else:
            self._table(run, "", 50, significant=True)

    def _save(self, name, path, *words, significant=False):
        path = Path(path).expanduser()
        run = self._run(name)
        names, rows = _mining.patterns(self._chat, run, " ".join(words), significant=significant)
        data = _mining.export(names, rows, path.suffix.lstrip(".").lower() or "csv")
        if path.exists() and not self._yes(f"{path} exists. Replace it?"):
            return
        path.write_bytes(data)
        self._write(f"Saved {len(rows)} patterns to {path.resolve()}")

    def _memory(self):
        for number, note in enumerate(notes(), 1):
            self._write(f"{number:>3}  {clean(note['text'])}")
        self._write("These notes are given to the model at the start of a new chat." if notes() else "No notes.")

    def _remember(self, *words):
        self._write("Kept: " + clean(addNote(" ".join(words))["text"]))

    def _forget(self, number):
        kept = notes()
        if not number.isdigit() or not 1 <= int(number) <= len(kept):
            raise ValueError("/memory lists the numbers of the notes")
        deleteNote(kept[int(number) - 1]["id"])
        self._write("Deleted. Chats in which the model has already received the note still contain it.")

    def _new(self):
        previous = self._chat.data["model"] if self._chat else next(
            (self._store.chat(chat["id"]).data["model"] for chat in self._store.chats()), None)
        self._chat = self._store.create(_tools.SYSTEM_PROMPT, _tools.TOOLS)
        if previous and previous["connection"] in self._store.connections():
            self._chat.data["model"] = previous
            self._chat.save()
            self._write(f"New chat with {clean(previous['model'])}.")

    def _chats(self):
        self._listed = [chat["id"] for chat in self._store.chats()]
        for number, chat in enumerate(self._store.chats(), 1):
            self._write(f"{number:>3}  {clean(chat['title'])}" + ("  (this chat)" if chat["id"] == self._chat.id
                                                                    else ""))

    def _openListed(self, number):
        if not self._listed:
            self._listed = [chat["id"] for chat in self._store.chats()]
        if not number.isdigit() or not 1 <= int(number) <= len(self._listed):
            raise ValueError("/chats lists the numbers of the chats")
        self._open(self._listed[int(number) - 1])

    def _open(self, name):
        self._chat = self._store.chat(name)
        self._write(f"Chat: {clean(self._chat.data['title'])}")
        for message in self._chat.data["messages"][-8:]:
            text = message.get("shown") if message["role"] == "user" else message["content"]
            if message["role"] != "tool" and text:
                self._write(f"\n{'you' if message['role'] == 'user' else 'PAMI'}> {clean(text)}")

    def _delete(self):
        if self._yes("Delete this chat with its datasets and results?"):
            self._store.delete(self._chat)
            self._chat = None
            self._new()
            self._write("Deleted. This is a new chat.")

    # ---- models

    def _pick(self, title, options):
        """The index of the option that the user chooses, or None."""
        self._write(title)
        for number, option in enumerate(options, 1):
            self._write(f"{number:>3}  {clean(option)}")
        choice = self._read("Number (Enter: none): ").strip()
        if not choice:
            return None
        if not choice.isdigit() or not 1 <= int(choice) <= len(options):
            raise ValueError("choose one of the numbers")
        return int(choice) - 1

    def _chooseModel(self):
        connections = self._models.listed()
        connection = None
        if connections:
            place = {True: "remote", False: "this computer"}
            options = [f"{c['label']} ({c.get('error') or place[c['remote']]})" for c in connections]
            index = self._pick("Language models:", options + ["Add another one"])
            if index is None:
                return
            connection = connections[index] if index < len(connections) else None
        if connection is None:
            connection = self._addConnection()
            if connection is None:
                return
        models = self._models.models(connection["id"])
        if not models:
            raise ChatError(f"{connection['label']} offers no model.")
        index = 0 if len(models) == 1 else self._pick("Models:", [model["name"] for model in models])
        if index is None:
            return
        self._chat.data["model"] = {"connection": connection["id"], "model": models[index]["id"]}
        self._chat.save()
        self._write(f"Using {clean(models[index]['name'])}.")

    def _addConnection(self):
        found, failures = vendors()
        for failure in failures:
            self._write(f"! The plugin {clean(failure['plugin'])} did not load: {clean(failure['error'])}")
        names = list(found)
        index = self._pick("Add a language model:", [f"{found[name][0].displayName}: {found[name][0].description}"
                                                     for name in names])
        if index is None:
            return None
        values, secret = {}, False
        for setting in found[names[index]][0].settings:
            if setting.help:
                self._write(f"  {clean(setting.help)}")
            label = f"{setting.label}: "
            if setting.kind == "choice":
                chosen = self._pick(setting.label, [text for _, text in setting.choices])
                values[setting.name] = setting.default if chosen is None else setting.choices[chosen][0]
            elif setting.kind == "boolean":
                values[setting.name] = self._yes(f"{setting.label}?")
            elif setting.kind == "secret":
                values[setting.name] = self._readSecret(label).strip()
                secret = secret or bool(values[setting.name])
            else:
                values[setting.name] = self._read(label).strip()
        remember = secret and self._yes("Store the key in a file that only you can read? Otherwise it is forgotten "
                                        "when you leave.")
        return self._models.add(names[index], None, values, remember)
