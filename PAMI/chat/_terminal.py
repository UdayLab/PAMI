"""The chat of PAMI in a terminal. It uses the same chats, models and permissions as the graphical interface."""

import getpass
import os
import re
import time
from pathlib import Path

from PAMI import feedback
from PAMI.agent import _search
from PAMI.agent._terms import TERMS_SUMMARY, acceptTerms, termsAccepted
from PAMI.agent.teaching import _learner
from PAMI.agent.teaching._documents import MissingPackage
from PAMI.agent.teaching._questions import KINDS, answerText, asked
from PAMI.assistant._install import installPackage
from PAMI.chat import _knowledge, _mining, _record, _request, _sections, _studies, _teaching, _tools
from PAMI.chat._choose import ModelChooser, clean
from PAMI.chat._conversation import Models, PermissionNeeded, answer
from PAMI.chat._providers import ChatError
from PAMI.chat._store import Store, addNote, deleteNote, notes

HELP = """Write what you want to know, or a command:
  /add FILE               add a dataset (txt, csv, tsv, xlsx, parquet, json, ...) or a document to learn from
                          (pdf, docx, pptx, odt, epub, html, md, tex, ipynb, ...); /add FILE document forces the latter
  /example                add a small example dataset
  /datasets               the datasets of this chat
  /kind D1 KIND           read a dataset as another kind (transactional, temporal, ...)
  /prepare D1 KIND [item=COLUMN ...]  turn a table into a database, step by step
  /runs                   the runs of this chat
  /run R1                 start a proposed run, or run it again with other values
  /run D1 ALGORITHM minSup=0.1 ...   run an algorithm of your choice
  /patterns R1 [ITEMS]    show patterns, those with these items: bread, milk (both); bread | milk (one of them);
                          bread, -beer (without beer); only: bread, milk; =bread, milk (exactly these); choc* (beginning);
                          bread => milk (rules and sequences)
  /significant R1 [FILE.csv]         show (and save) the patterns that are not due to chance
  /stable R1              do the patterns hold in both halves of the data?
  /save R1 FILE.csv [ITEMS]          save patterns (csv, tsv, xlsx, json)
  /record R1 FILE.zip     save everything that is needed to repeat a run: values, versions, checksums, a program
  /recommend D1 KIND [minSup=0.1 ...]  an algorithm and values for a kind of pattern, such as frequentPattern
  /neighbours D1 [DISTANCE] [geodesic]  make the file of neighbours that spatial patterns need
  /why R1 3               why pattern No. 3 was found, computed from your data; /why R1 bread, milk says why a
                          combination was not found
  /knowledge SOURCE       say what your items mean: a file, a folder, a zip file or a web address
  /lookup R1 [LANGUAGE]   look the items of the patterns up in Wikipedia, after you have approved the search terms
  /compare R1 R2          what is new, gone, stronger or weaker
  /study S1               start a proposed study of several runs; /report S1 FILE.docx saves its report
  /learn [TOPIC] [LEVEL] [D1]        a lesson, step by step: frequent, closed, periodic, utility, sequential
  /quiz [TOPIC] [NUMBER] [FORMATS]   questions, such as /quiz frequent 5 choice,blank,match; /quiz Q1 continues
  /documents, /progress   your documents; your results and what to do next
  /export L1 FILE         save a lesson or a quiz (docx, html, md, ipynb; a quiz also as gift for Moodle);
                          /export Q1 FILE solutions saves the solutions
  /models                 choose a language model: one found on this computer, a download, an API or a plugin
  /memory, /forget N      show or delete the notes that are kept for later chats; /remember TEXT adds one
  /new, /chats, /open N   start, list and open chats; /chats WORDS lists those that hold these words
  /section [NAME]         list the sections, or move this chat into one (a new name makes a new section);
                          /section none takes it out
  /delete                 delete this chat with its datasets and results
  /feedback               tell the authors how well PAMI works for you
  /quit                   leave; the chat is kept
Ctrl-C stops an answer or a run."""

def shown(value):
    """A measure as text: every digit of a whole number, six digits of another one, and nothing for None."""
    if value is None:
        return ""
    return str(int(value)) if float(value).is_integer() else f"{value:.6g}"


def splitWords(text, most=None):
    """The words of a command, where quotation marks hold a word together. A backslash is a part of a path, and an
    apostrophe inside a word is a letter. Before a space or a sign, it is the escape of a shell, as terminals write the name of a
    file that is dropped on them, except on Windows. After ``most`` words, the rest follows as it stands."""
    words, at = [], 0
    while True:
        while at < len(text) and text[at].isspace():
            at += 1
        if at == len(text):
            return words
        if len(words) == most:
            return [*words, text[at:].strip()]
        word = ""
        while at < len(text) and not text[at].isspace():
            if text[at] == "\\" and os.name != "nt" and re.match(r"[^\w.]", text[at + 1:at + 2]):
                word, at = word + text[at + 1], at + 2
                continue
            end = text.find(text[at], at + 1) if text[at] in "\"'" and (not word or word[-1] in "=,") else -1
            word += text[at] if end < 0 else text[at + 1:end]
            at = at + 1 if end < 0 else end + 1
        words.append(word)


def itemsIn(text):
    """The names in a line such as ``bread, "salt, fine"``."""
    query = _search.parse(text)
    if query.any or query.without or query.only or query.then:
        raise ValueError("name only the items of the combination, separated by commas")
    return [term.removeprefix('"') for term in query.all + query.exactly]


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
            self._write("Add your data with /add FILE, try /example, or learn with /learn.")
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
                self._write(f"\nThis model is not on your computer. Your messages, saved notes and the description of the "
                            f"section, the names, columns and statistics of your datasets, and the patterns that the model asks for, with the "
                            f"names of their items, will be sent to {clean(needed.address)}. The rows of your datasets "
                            f"are not sent. The terms and the privacy policy of that service apply."
                            + (f"\nPassages of your documents ({clean(', '.join(needed.documents))}) that fit your "
                               "questions are sent as well." if needed.documents else ""))
                if not self._yes("Send them?"):
                    self._write("Nothing was sent. /models chooses another model.")
                    return
                self._models.allow(self._chat.data["model"]["connection"], documents=bool(needed.documents))
        for kind, name in self._show(events):
            if kind == "run":
                self._decide(self._chat.find("runs", name))
            elif kind == "study":
                self._study(name)
            elif kind == "lookup":
                self._lookup(_knowledge.findLookup(self._chat, name))
            elif kind == "lesson":
                self._lesson(_teaching.find(self._chat, "lessons", name))
            elif kind == "quiz":
                self._questions(_teaching.find(self._chat, "quizzes", name))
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
            elif event["type"] in ("study", "lesson", "quiz", "lookup"):
                proposed.append((event["type"], event[event["type"]]))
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
            for name, item in (run.get("advice") or {}).items():
                self._write(f"    {name}, from {item['source']}: {item['reason']}")
            if run.get("request"):
                self._write("  What you asked for:")
                for line in _request.text(run["request"]):
                    self._write(f"    {clean(line)}")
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

    def _study(self, name):
        """Show a plan of several runs, and execute it if the user approves."""
        study = _studies.find(self._chat, name)
        runs = [self._run(run) for run in study["runs"]]
        self._write(f"\n{study['id']}: {clean(study['title'])}\n  {clean(study['question'])}")
        for run in runs:
            self._write(f"  {clean(_mining.summary(run, forUser=True))}" + (
                f"\n     {clean(run['reason'])}" if run["reason"] else ""))
        waiting = [run for run in runs if run["status"] != "ok"]
        if waiting:
            most = sum(run["seconds"] for run in waiting) / 60
            if not self._yes(f"Execute these {len(waiting)} runs, at most {most:.0f} minutes and {waiting[0]['memoryMB']} MB "
                             "each?"):
                self._write(f"Not started. /study {study['id']} starts it later.")
                return
            thread, started = _studies.start(self._chat, study), time.time()
            while thread.is_alive():
                try:
                    done = sum(run["status"] not in ("proposed", "running", "checking") for run in runs)
                    self._write(f"\r{done} of {len(runs)} runs have ended ... {time.time() - started:.0f} s ", end="",
                                flush=True)
                    time.sleep(0.2)
                except KeyboardInterrupt:
                    _studies.stop(self._chat, study)
            self._write()
            for run in runs:
                self._write(clean(_mining.summary(run, forUser=True)))
        if any(run["status"] == "ok" for run in runs):
            self._write(f"/patterns {runs[0]['id']} shows patterns, /report {study['id']} FILE.docx saves the report.")
            if waiting and self._chat.data["model"] and self._yes("Shall the model explain the results?"):
                self._ask(f"The study {study['id']} has ended. Compare its runs and answer its question.")

    def _report(self, name, path):
        path = Path(path).expanduser()
        _, data, _ = _studies.export(self._chat, name, path.suffix.lstrip(".").lower())
        if path.exists() and not self._yes(f"{path} exists. Replace it?"):
            return
        path.write_bytes(data)
        self._write(f"Saved {path.resolve()}")

    def _record(self, name, path):
        path = Path(path).expanduser()
        if path.suffix.lower() != ".zip":
            raise ValueError("the record is a zip file, such as R1.zip")
        _, data = _record.bundle(self._chat, self._run(name))
        if path.exists() and not self._yes(f"{path} exists. Replace it?"):
            return
        path.write_bytes(data)
        self._write(f"Saved to {path.resolve()}. It names your files, and holds the patterns but not the database.")

    def _recommend(self, dataset, family, *values):
        found = _tools._recommendRun(self._chat, dataset, family, parameters=self._values(values))
        self._write(f"{found['algorithm'].rsplit('.', 1)[-1]} with " + ", ".join(f"{k} = {v}" for k, v in found["parameters"].items()))
        for name, item in found["advice"].items():
            self._write(f"  {name}, from {item['source']}: {item['reason']}")
        if found.get("onlyTheUserCanGive"):
            self._write(f"Give a value for {', '.join(found['onlyTheUserCanGive'])}; PAMI cannot derive it from the data.")
            return
        self._decide(_mining.propose(self._chat, dataset, found["algorithm"], found["parameters"]))

    def _neighbours(self, name, *options):
        distance = next((float(option) for option in options if option != "geodesic"), None)
        found = _mining.neighbourhood(self._chat, self._dataset(name), "geodesic" if "geodesic" in options else "euclidean", distance)
        self._write(f"{found['dataset']}: points within {found['maxDist']:g} {found['unit']}, {found['averageNeighbours']} neighbours on "
                    f"average. Use it as nFile={found['dataset']}.")

    def _why(self, name, number):
        if number.isdigit() and int(number) <= (self._run(name).get("patterns") or 0):
            found = _studies.explain(self._chat, name, int(number), rows=True)
        else:
            found = _studies.explain(self._chat, name, rows=True, items=itemsIn(number))
        self._write(clean(self._plain(_studies.explanationText(found))))

    def _knowledge(self, source):
        """Add what the user knows about the data, and say what it covers."""
        while True:
            try:
                kept, skipped = _knowledge.addSource(self._chat, source)
                break
            except MissingPackage as missing:
                self._write(f"PAMI needs the free package {missing.package} to read a PDF.")
                if not self._yes("Install it now with pip?"):
                    raise
                installPackage(missing.package)
        for item in kept[:20]:
            self._describeDocument(item)
        if len(kept) > 20:
            self._write(f"... and {len(kept) - 20} more")
        for file, why in skipped[:20]:
            self._write(f"Skipped {clean(file)}: {clean(why)}")
        for run in [run for run in self._chat.data["runs"] if run["status"] == "ok" and run["patterns"]][-1:]:
            held = _knowledge.knowledge(self._chat, run)
            self._write(f"The tables describe {len(held.meanings)} of the {len(held.items)} items in the patterns of {run['id']}.")

    def _lookup(self, name, language="en"):
        """Show the search terms, and send them only if the user agrees."""
        lookup = name if isinstance(name, dict) else _knowledge.proposeLookup(self._chat, name, None, language)
        self._write(f"\n{lookup['id']}: PAMI will send these search terms to Wikipedia ({lookup['language']}), and nothing else:")
        for item, term in lookup["terms"].items():
            self._write(f"  {clean(item)}: {clean(term)}")
        choice = self._read("Send them? [y]es, [n]o, or the items to leave out, separated by commas: ").strip()
        if choice.lower() in ("", "n", "no"):
            _knowledge.declineLookup(self._chat, lookup)
            self._write("Nothing was sent.")
            return
        out = set() if choice.lower() in ("y", "yes") else {part.strip().lower() for part in choice.split(",")}
        unknown = out - {item.lower() for item in lookup["terms"]}
        if unknown:                                                    # a typing error must not send an item after all
            raise ValueError(f"nothing was sent: {', '.join(sorted(unknown))} is not in the list")
        _knowledge.startLookup(self._chat, lookup, {item: term for item, term in lookup["terms"].items()
                                                    if item.lower() not in out})
        if lookup["document"]:
            for passage in _teaching.library(self._chat).documents[lookup["document"]]["passages"]:
                self._write(f"  {clean(passage['item'])}: {clean(passage['place'])}, {clean(passage['address'])}")
        if lookup["missing"]:
            self._write("Nothing was found for " + clean(", ".join(lookup["missing"])))

    def _inquire(self, run):
        """Ask once in a chat what the items mean, since PAMI cannot know the application of the user."""
        if _teaching.items(self._chat, "documents") or self._chat.data.get("inquired"):
            return
        with self._chat.lock:
            self._chat.data["inquired"] = True
            self._chat.save()
        source = self._read("What do the items of your data mean? Name a file, a folder, a zip file or a web address that says "
                            "it, write web to look them up in Wikipedia, or press Enter if the names say enough: ").strip()
        if source.startswith("/") and not Path(source.strip("'\"")).exists():             # the next command, not a path
            self._guard(self._command, source)
        elif source.lower() == "web":
            self._guard(self._lookup, run["id"])
        elif source:
            self._guard(self._knowledge, source.strip("'\""))

    def _compare(self, one, other):
        self._write(clean(self._plain(_studies.comparisonText(_studies.compare(self._chat, one, other)))))

    @staticmethod
    def _values(text):
        pairs = [part.partition("=") for part in (splitWords(text) if isinstance(text, str) else text)]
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
            self._inquire(run)
            self._ask(f"Explain the most interesting patterns of {run['id']}.")
        feedback.afterRun("PAMI.chat", self._read, self._write)

    def _table(self, run, search="", limit=15, significant=False):
        notes, texts = [], _knowledge.meanings(self._chat, run)
        names, rows = _mining.patterns(self._chat, run, search, significant=significant, notes=notes)
        for line in _search.describe(notes, texts):
            self._write(clean(line))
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
        if search and not rows and not any(sign in search for sign in "|*=:"):
            self._write(f"/why {run['id']} {clean(search)} says why.")
        shownItems = dict.fromkeys(item for number, _, _ in rows[:limit] for item in
                                   sorted(_mining.searchable(self._chat, run).sets[number - 1])) if texts else {}
        for item in [item for item in shownItems if texts.get(item)][:30]:
            self._write(f"  {clean(item)}: {clean(', '.join(texts[item]))}")
        if rows:
            self._write(f"/save {run['id']} patterns.csv saves them.")

    # ---- commands

    def _command(self, line):
        name, _, rest = line.partition(" ")
        rest = rest.strip()
        if name == "/remember" and rest or name == "/add" and Path(rest).expanduser().is_file():
            arguments = [rest]                                         # as it is, with its apostrophes and spaces
        elif name in ("/patterns", "/why"):
            arguments = rest.split(None, 1)
        elif name == "/save":
            arguments = splitWords(rest, 2)                            # the search keeps its quotation marks
        elif name in ("/section", "/chats"):
            arguments = [rest.strip('"')] if rest.strip('"') else []
        elif name == "/knowledge":
            arguments = [rest.strip("'\"")] if rest else []
        else:
            arguments = splitWords(rest)
        commands = {"/help": (0, 0, lambda: self._write(HELP)), "/add": (1, 2, self._add),
                    "/example": (0, 0, self._example), "/datasets": (0, 0, self._datasets),
                    "/kind": (2, 2, self._kind), "/prepare": (2, 9, self._prepare),
                    "/runs": (0, 0, self._runs), "/run": (1, 99, self._start),
                    "/patterns": (1, 99, self._patterns), "/save": (2, 99, self._save),
                    "/significant": (1, 2, self._significant), "/stable": (1, 1, self._stable),
                    "/why": (2, 2, self._why), "/knowledge": (1, 1, self._knowledge), "/lookup": (1, 2, self._lookup), "/compare": (2, 2, self._compare), "/study": (1, 1, self._study),
                    "/report": (2, 2, self._report), "/record": (2, 2, self._record), "/recommend": (2, 99, self._recommend),
                    "/neighbours": (1, 3, self._neighbours),
                    "/learn": (0, 3, self._learn), "/quiz": (0, 3, self._quiz), "/export": (2, 3, self._export),
                    "/documents": (0, 0, self._documents), "/progress": (0, 0, self._progress),
                    "/models": (0, 0, self._chooseModel), "/new": (0, 0, self._new),
                    "/memory": (0, 0, self._memory), "/forget": (1, 1, self._forget),
                    "/remember": (1, 999, self._remember),
                    "/chats": (0, 99, self._chats), "/section": (0, 99, self._section),
                    "/open": (1, 1, self._openListed), "/delete": (0, 0, self._delete),
                    "/feedback": (0, 0, lambda: feedback.give("PAMI.chat", self._read, self._write))}
        if name not in commands:
            raise ValueError(f"unknown command {name}; /help lists the commands")
        if name in ("/add", "/example", "/kind", "/prepare", "/run", "/recommend", "/neighbours", "/significant", "/study", "/learn", "/quiz", "/knowledge", "/lookup"):
            self._chat.requireFree()
        low, high, function = commands[name]
        if not low <= len(arguments) <= high:
            raise ValueError(f"{name} is not complete; /help shows how it is written")
        function(*arguments)

    def _add(self, path, what=None):
        path = Path(path).expanduser()
        if not path.is_file():
            raise ValueError(f"there is no file {path}")
        if what not in (None, "document", "dataset"):
            raise ValueError("write /add FILE, /add FILE document or /add FILE dataset")
        while True:
            try:
                with open(path, "rb") as file:
                    kind, item = _teaching.addFile(self._chat, path.name, file, path.stat().st_size, 2 ** 40,
                                                   None if what is None else what == "document")
                break
            except MissingPackage as missing:
                self._write(f"PAMI needs the free package {missing.package} to read a PDF.")
                if not self._yes("Install it now with pip?"):
                    raise
                installPackage(missing.package)
        if kind == "datasets":
            self._describe(item)
        else:
            self._describeDocument(item)
            self._write("Ask about it, or for example: make 5 questions from this document.")

    def _describeDocument(self, item):
        self._write(f"{item['id']}: {clean(item['name'])}, a document with {item['characters']} characters, from "
                    f"{clean(item['begins'])} to {clean(item['ends'])}")

    def _documents(self):
        for item in _teaching.items(self._chat, "documents"):
            self._describeDocument(item)
        if not _teaching.items(self._chat, "documents"):
            self._write("No documents yet: /add FILE, such as a PDF.")

    # ---- lessons and quizzes

    def _learn(self, topic=None, *more):
        if topic is None:
            for key, facts in _teaching.TOPICS.items():
                self._write(f"  /learn {key:<11} {facts['title']}")
            self._write(f"The levels are {', '.join(_teaching.LEVELS)}. " + " ".join(_learner.advice()))
            return
        level = next((word for word in more if word in _teaching.LEVELS), None)
        others = [word for word in more if word != level]
        if len(others) > 1:
            raise ValueError("write /learn TOPIC LEVEL D1; /learn lists the topics and levels")
        self._lesson(_teaching.startLesson(self._chat, topic, level, *others))

    def _lesson(self, lesson):
        """Show a lesson step by step. A question in between goes to the model."""
        last, shown_ = len(lesson["steps"]) - 1, None
        while True:
            if lesson["step"] != shown_:
                shown_ = lesson["step"]
                step = lesson["steps"][shown_]
                self._write(f"\n--- {lesson['id']}: {lesson['title']} ({lesson['level']}), step {shown_ + 1} of {last + 1}: "
                            f"{step['title']}\n\n{clean(self._plain(step['text']))}")
            text = self._read("\n[Enter] " + ("next" if shown_ < last else "quiz") + ", b back, q leave, or ask a question: "
                              ).strip()
            if text.lower() == "q":
                self._write(f"/export {lesson['id']} lesson.docx saves it.")
                return
            if text.lower() == "b":
                _teaching.moveLesson(self._chat, lesson["id"], max(0, shown_ - 1))
            elif text:
                self._ask(text)
            elif shown_ < last:
                _teaching.moveLesson(self._chat, lesson["id"], shown_ + 1)
            else:
                self._questions(_teaching.startQuiz(self._chat, lesson["topic"], level=lesson["level"]))
                return

    @staticmethod
    def _plain(text):
        """Markdown for a terminal: tables with even columns, without the marks of bold text and code."""
        lines, rows = [], []
        for line in [*text.split("\n"), ""]:
            if line.startswith("|"):
                rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
                continue
            if rows:
                rows = [row for row in rows if set("".join(row)) != {"-"}]
                widths = [min(60, max(len(row[i]) if i < len(row) else 0 for row in rows)) for i in range(len(rows[0]))]
                shown_ = ["  " + "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]
                lines += [shown_[0], "  " + "  ".join("-" * width for width in widths), *shown_[1:]]
                rows = []
            if not line.startswith("```"):
                lines.append(line.replace("**", ""))
        return "\n".join(lines).rstrip()

    def _quiz(self, topic=None, *more):
        if topic is None or topic.isdigit():                           # the topic comes from the conversation
            more = (topic, *more) if topic else more
            topic = _teaching.topicOfChat(self._chat)
        if topic is None:
            self._write("Write /quiz TOPIC NUMBER FORMATS. The topics are " + ", ".join(_teaching.TOPICS)
                        + "; the formats:")
            for key, (title, _) in KINDS.items():
                self._write(f"  {key:<10} {title}")
            return
        if any(item["id"].lower() == topic.lower() for item in _teaching.items(self._chat, "quizzes")):
            self._questions(_teaching.find(self._chat, "quizzes", topic))
            return
        number = next((int(word) for word in more if word.isdigit()), 5)
        formats = [part for word in more if not word.isdigit() for part in word.split(",") if part]
        self._questions(_teaching.startQuiz(self._chat, topic, number, formats))

    def _questions(self, quiz):
        """Ask the questions one after another, then show the marks."""
        if quiz["results"] is None:
            total, answers = len(quiz["questions"]), []
            self._write(f"\n--- {quiz['id']}: {clean(quiz['title'])}, {total} questions. An empty line leaves one out, q leaves "
                        "the quiz for later.")
            for number, question in enumerate(quiz["questions"], 1):
                self._write(f"\n{number}/{total} ({KINDS[question['kind']][0]})\n{clean(self._plain(asked(question)))}")
                answer = self._answerOf(question)
                if answer == "q":
                    self._write(f"Left. /quiz {quiz['id']} begins it again.")
                    return
                answers.append(answer)
            _teaching.submit(self._chat, quiz["id"], answers)
        for number, (question, answer, result) in enumerate(zip(quiz["questions"], quiz["answers"], quiz["results"]), 1):
            if result["points"] is None:
                self._write(f"\n{number}. You wrote: {clean(answer)}\nA model answer: {clean(answerText(question))}")
                points = self._read("How well does yours agree? 0, 0.5 or 1 point: ").strip()
                if points in ("0", "0.5", "1"):
                    _teaching.judge(self._chat, quiz["id"], number, float(points))
            else:
                self._write(f"\n{number}. " + ("Right." if result["right"] else "Partly right." if result["points"] else
                                               "Not right.") + "\n" + clean(self._plain(result["solution"])))
        self._write(f"\n{quiz['id']}: {_teaching.summary(quiz)}. " + " ".join(_learner.advice(quiz["topic"])))

    def _answerOf(self, question):
        """The answer in the form that the marking expects, asked again until it can be read; None if it is left out."""
        kind = question["kind"]
        hint = {"choice": "a letter", "choices": "letters, such as a c", "truefalse": "t or f", "number": "a number",
                "match": "the letters for 1, 2, 3, ... in order, such as b a c", "order": "the letters in the right order",
                }.get(kind, "your answer")
        while True:
            text = self._read(f"{hint}> ").strip()
            if text in ("", "q"):
                return text or None
            if kind in ("blank", "short", "open", "number"):
                return text
            if kind == "truefalse":
                if text.lower() in ("t", "true", "a", "f", "false", "b"):
                    return text.lower() in ("t", "true", "a")
            else:
                letters = [ord(letter) - ord("a") for letter in text.lower() if letter.isalpha()]
                options = question["right"] if kind == "match" else question["options"]
                wanted = {"choice": 1, "match": len(question.get("left") or ()), "order": len(options)}.get(kind)
                if letters and all(index < len(options) for index in letters) and wanted in (None, len(letters)):
                    return letters[0] if kind == "choice" else letters
            self._write(f"Write {hint}, or an empty line to leave it out.")

    def _progress(self):
        found = _teaching.readLearner()
        for key, value in found["preferences"].items():
            self._write(f"{key}: {clean(', '.join(value) if isinstance(value, list) else value)}")
        self._write("\n".join(clean(line) for line in found["advice"]))
        self._write("This is kept on this computer only.")
        if (found["preferences"] or found["results"]) and self._yes("Delete it?"):
            _learner.forget()

    def _export(self, name, path, what=None):
        path = Path(path).expanduser()
        if what not in (None, "solutions"):
            raise ValueError("write /export Q1 FILE, or /export Q1 FILE solutions")
        form = path.suffix.lstrip(".").lower()
        if name.upper().startswith("Q") and (what or form == "gift"):
            quiz = _teaching.find(self._chat, "quizzes", name)
            if quiz["results"] is None and not quiz.get("revealed"):
                if not self._yes("You have not answered this quiz. Save its solutions all the same?"):
                    return
                _teaching.reveal(self._chat, name)
        _, data, _ = _teaching.export(self._chat, name, form, what == "solutions")
        if path.exists() and not self._yes(f"{path} exists. Replace it?"):
            return
        path.write_bytes(data)
        self._write(f"Saved {path.resolve()}")

    def _example(self):
        self._describe(_mining.exampleDataset(self._chat))

    def _describe(self, dataset):
        found = dataset["profile"]
        if found["kind"] == "table":
            self._write(f"{dataset['id']}: {clean(dataset['name'])}, a table with {found['rows']} rows"
                        f"{', {} empty cells'.format(found['missingCells']) if found.get('missingCells') else ''} and the columns "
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
        _mining.prepareDataset(self._chat, dataset, target, self._values(options))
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
            run = _mining.propose(self._chat, name, arguments[0], self._values(arguments[1:]))
        else:
            run = self._run(name)
            if run["status"] == "ok" or arguments:
                values = {**run["parameters"], **self._values(arguments)}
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

    def _stable(self, name):
        found = _mining.stability(self._chat, self._run(name))
        self._write(f"{found['stable']} of {found['tested']} patterns are stable ({found['split']}). The others fall below "
                    f"a share of {found['threshold']:.4g} in one part, by more than chance explains.")
        for item in found["largestChanges"]:
            self._write(clean(f"  No. {item['number']}: {', '.join(item['items'])}, {item['shares'][0]:.1%} and {item['shares'][1]:.1%}"))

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

    def _chats(self, *words):
        found = _sections.search(self._store, " ".join(words)) if words else self._store.chats()
        names = {item["id"]: item["name"] for item in _sections.listed()}
        self._listed = [chat["id"] for chat in found]
        if not found:
            self._write("No chat holds these words.")
        for number, chat in enumerate(found, 1):
            self._write(f"{number:>3}  {clean(chat['title'])}"
                        + (f"  [{clean(names[chat['section']])}]" if chat["section"] in names else "")
                        + ("  (this chat)" if chat["id"] == self._chat.id else "")
                        + (f"\n     {chat['place']}: {clean(chat['snippet'])}" if words else ""))

    def _section(self, *words):
        name, known = " ".join(words), _sections.listed()
        if not name:
            here = self._chat.data.get("section")
            for item in known:
                self._write(f"{clean(item['name'])}, {len(item['documents'])} documents"
                            + ("  (this chat)" if item["id"] == here else ""))
            if not known:
                self._write("There are no sections. /section NAME makes one for this chat.")
            return
        if name.casefold() == "none":
            _sections.move(self._chat, None)
            self._write("This chat is in no section now.")
            return
        found = next((item for item in known if item["name"].casefold() == name.casefold()), None)
        key = found["id"] if found else _sections.create(name).id
        _sections.move(self._chat, key)
        self._write(f"This chat is in the section {clean(found['name'] if found else name)} now.")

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

    def _chooseModel(self):
        chosen = ModelChooser(self._models, self._read, self._write, self._readSecret).choose()
        if chosen is not None:
            self._chat.data["model"] = chosen
            self._chat.save()
