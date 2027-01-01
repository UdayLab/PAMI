"""Datasets, runs and patterns of a chat: everything that PAMI itself computes for the interface.

A run is first *proposed*, by the language model or by the user, and starts only when the user approves it. It is
executed by :func:`PAMI.agent._execute.run`, in a separate process with limits of time and memory. Where PAMI has an
independent definition of the patterns, the result is checked against it.
"""

import csv
import io
import json
import re
import shutil
import threading
from collections import OrderedDict

from PAMI import _databaseIO, constraints
from PAMI._families import DATABASES, FAMILIES
from PAMI.agent import _definitions, _domain, _execute, _explain, _prepare, _report, _search, _significance, _stability, _validate
from PAMI.agent._agent import _READABLE
from PAMI.agent._profile import ProfileError, profile, readsNoTimestamps as _readsNoTimestamps, withoutTimestamps as _withoutTimestamps
from PAMI.agent._registry import registry
from PAMI.agent._state import sha256
from PAMI.chat import _request
from PAMI.chat._store import now, thisProcess

#: kinds of a dataset that the user may name; a neighbourhood or weight file is an auxiliary input of a run,
#: and a table is a file with a header that must be prepared first
KINDS = ("transactional", "temporal", "utility", "temporalUtility", "fuzzy", "temporalFuzzy", "uncertain",
         "temporalUncertain", "sequence", "graph", "auxiliary", "table")
_TEXT = ("txt", "csv", "tsv")
_FILES = ("nFile", "wFile", "dbFile", "MIS")                            # parameters that name another input file
_RESERVED = ("iFile", "sep", "timeout", "memoryLimitMB", "verbose", "keepCandidates", "outFile", "recordPath",
             "outputDir", "sparkConf", "stopContext")
DEFAULT_SECONDS, DEFAULT_MEMORY = 300, 4096
_CHECKED_PATTERNS, _MANY = 200_000, 10_000
P_VALUE = "Corrected p-value"
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_FORMULA = re.compile(r"[=+@\t\r]|-(?!\d+(?:\.\d+)?$)")                 # a negative number is no formula


class MiningError(ValueError):
    """The request of the user or of the model cannot be carried out; the message says why. ``public`` is a form of the
    message without cells of the data, which the language model may read."""

    def __init__(self, message, public=None):
        super().__init__(message)
        self.public = public or message


# ---- datasets

def safeName(name):
    """A file name without folders or control characters."""
    name = re.sub(r"[\x00-\x1f\x7f]", "", str(name).replace("\\", "/").rsplit("/", 1)[-1]).strip()
    suffix = re.search(r"\.[A-Za-z0-9]{1,8}$", name)
    suffix = suffix.group() if suffix else ""
    return (name[:len(name) - len(suffix)][:120] + suffix) or "dataset.txt"


def addDataset(chat, name, source, size, limit):
    """Copy an upload of ``size`` bytes from the stream ``source`` into the chat and profile it."""
    if size > limit:
        raise MiningError(f"the file is larger than the limit of {limit // 2 ** 20} MB")
    name = safeName(name)
    identifier = chat.nextId("datasets")
    suffix = "." + name.rsplit(".", 1)[-1].lower() if re.search(r"\.[A-Za-z0-9]{1,8}$", name) else ".txt"
    path = chat.folder / f"{identifier}{suffix}"
    try:
        with open(path, "wb") as file:
            left = size
            while left:
                block = source.read(min(left, 2 ** 20))
                if not block:
                    raise MiningError("the upload was interrupted")
                file.write(block)
                left -= len(block)
        dataset = {"id": identifier, "name": name, "file": path.name, "kind": None, "sep": None, "added": now()}
        if _table(chat, dataset) is not None:
            dataset["kind"] = "table"                                  # its preparation reads other encodings, too
        elif suffix in (".csv", ".tsv") and not _isUtf8(path) and _table(chat, dataset, force=True) is not None:
            dataset["kind"] = "table"
        else:
            _requireUtf8(path, name)
        _profile(chat, dataset)
    except BaseException:
        for leftover in chat.folder.glob(f"{identifier}.*"):
            leftover.unlink(missing_ok=True)
        raise
    with chat.lock:
        chat.data["datasets"].append(dataset)
        chat.data["notes"].append(f"The user added the dataset {describe(dataset)}")
        chat.save()
    return dataset


def _requireUtf8(path, name):
    """Every algorithm reads UTF-8; another encoding would fail in every run, or change the names of the items."""
    if not _isUtf8(path):
        raise MiningError(f"the file {name} is not stored in UTF-8. Save it again with the encoding UTF-8 (in Excel: CSV UTF-8)")


def _isUtf8(path):
    """Whether a text file is stored in UTF-8; files of other formats than text state their encoding themselves."""
    if _databaseIO.getFileFormat(str(path)) not in _TEXT:
        return True
    try:
        with open(path, encoding="utf-8") as file:
            while file.read(2 ** 20):
                pass
    except UnicodeDecodeError:
        return False
    return True


def _toText(path, target):
    """Write a file in another format than text, such as Excel or Parquet, as PAMI's text format."""
    with _databaseIO.openDatabase(str(path), "\t") as lines, open(target, "w", encoding="utf-8") as file:
        for line in lines:
            line = line.decode("utf-8") if isinstance(line, bytes) else line
            file.write(line if line.endswith("\n") else line + "\n")


def _convert(chat, dataset, path):
    if _databaseIO.getFileFormat(str(path)) in _TEXT:
        return
    target = path.with_suffix(".txt")
    try:
        _toText(path, target)
    except Exception as error:                                         # each format raises errors of its own package
        raise MiningError(f"the file {dataset['name']} cannot be read: {error}",
                          f"the file {dataset['name']} cannot be read") from None
    dataset["file"] = target.name


def asRead(path, item, sep, target):
    """The path of a file of a record (:mod:`PAMI.chat._record`) as its run has read it: ``path``, or a new file ``target``."""
    if item.get("convertedToText"):
        _toText(path, target)
        path, target = target, f"items_{target}"
    if item.get("withoutTimestamps"):
        _withoutTimestamps(path, target, sep)
        path = target
    return str(path)


def databaseOf(chat, dataset, entry):
    """The file of a dataset as an algorithm reads it: without the timestamps if the algorithm would take them for items."""
    path, sep = chat.folder / dataset["file"], dataset["profile"].get("separator") or "\t"
    if not _readsNoTimestamps(entry, dataset["profile"]["kind"]):
        return path
    target = chat.folder / f"{dataset['id']}.items{''.join(format(ord(sign), 'x') for sign in sep)}.txt"
    if not target.exists():
        part = target.with_name(f"{target.name}.{threading.get_ident()}")
        _withoutTimestamps(path, part, sep)
        part.replace(target)
    return target


def readable(entry, kind):
    """Whether an algorithm can read a database of this kind; its timestamps are left out if it knows none."""
    return kind in _READABLE.get(entry["database"], {entry["database"]}) or _readsNoTimestamps(entry, kind)


def _table(chat, dataset, force=False, options=None):
    """The raw table in the file of a dataset, or None if it is not one."""
    try:
        return _prepare.openTable(chat.folder / dataset["file"], dataset["sep"], options, force)
    except _prepare.PreparationError as error:
        raise MiningError(str(error).replace(dataset["file"], dataset["name"]), error.public) from None
    except Exception:                                                  # each format raises errors of its own package
        return None


def _profile(chat, dataset):
    if dataset["kind"] == "table":
        table = _table(chat, dataset, force=True)
        if table is None:
            raise MiningError(f"the file {dataset['name']} is not a table with a header")
        dataset["profile"] = {"kind": "table", "separator": table.sep, "rows": len(table.rows),
                              "columns": [name[:60] for name in table.columns[:60]], "header": table.firstLine}
        empty = {name[:60]: sum(map(_prepare._isMissing, table.column(name))) for name in table.columns[:60]}
        facts = {"missingCells": sum(empty.values()), "missing": {name: n for name, n in empty.items() if n},
                 "repeatedRows": len(table.rows) - len(set(map(tuple, table.rows)))}
        dataset["profile"].update({name: value for name, value in facts.items() if value})
        if len(table.columns) > 60:
            dataset["profile"]["numberOfColumns"] = len(table.columns)
        return
    path = chat.folder / dataset["file"]
    _convert(chat, dataset, path)
    path = chat.folder / dataset["file"]
    if dataset["kind"] in ("auxiliary", "sequence"):                  # not in a format that the profile describes
        with open(path, errors="replace", encoding='utf-8-sig') as file:
            lines = sum(1 for line in file if line.strip())
        dataset["profile"] = {"kind": dataset["kind"], "lines": lines, "separator": dataset["sep"] or "\t"}
        return
    try:
        found = profile(path, sep=dataset["sep"], kind=dataset["kind"])
    except (ProfileError, ValueError, IndexError) as error:
        message = str(error).replace(str(path), dataset["name"])
        raise MiningError(f"the file {dataset['name']} is not a database that PAMI can read: {message}",
                          f"the file {dataset['name']} is not a database of this kind that PAMI can read") from None
    if str(dataset["kind"]).startswith("temporal") and "temporal" not in found:
        raise MiningError(f"the lines of {dataset['name']} do not begin with a timestamp, which is a whole number")
    keep = ("kind", "separator", "transactions", "items", "minLength", "averageLength", "maxLength", "density",
            "itemSupport", "problems", "temporal", "blankLinesNote", "truncated")
    dataset["profile"] = {key: found[key] for key in keep if found.get(key) not in (None, {}, [])}


def changeDataset(chat, dataset, kind=None, sep=None):
    """Read a dataset again as the kind, or with the separator, that the user names."""
    if kind is not None and kind not in KINDS:
        raise MiningError(f"the kind must be one of {', '.join(KINDS)}")
    if sep is not None and not (isinstance(sep, str) and 0 < len(sep) <= 5):
        raise MiningError("the separator must have one to five characters")
    changed = dict(dataset, kind=kind or dataset["kind"], sep=sep or dataset["sep"], preparation=None)
    if changed["kind"] != "table":
        _requireUtf8(chat.folder / dataset["file"], dataset["name"])
    _profile(chat, changed)
    with chat.lock:
        dataset.update(changed)
        chat.data["notes"].append(f"The user changed how the dataset is read: {describe(dataset)}")
        chat.save()


def removeDataset(chat, dataset):
    with chat.lock:
        if any(run["status"] in ("running", "checking") for run in chat.data["runs"]):
            raise MiningError("wait for the run to end, or stop it, before you remove a dataset")
        chat.data["datasets"].remove(dataset)
        # what the model has not been told yet about the dataset, it need not know any more
        named = f"{dataset['id']} ({dataset['name']})"
        kept = [note for note in chat.data["notes"] if named not in note]
        added = any(note.startswith("The user added") and named in note for note in chat.data["notes"])
        chat.data["notes"] = kept + ([] if added else [f"The user removed the dataset {named}."])
        for path in chat.folder.glob(f"{dataset['id']}.*"):
            path.unlink(missing_ok=True)
        chat.save()


# ---- preparation of a raw table

class _Unanswered(Exception):
    """The preparation has come to a step that the user has not approved or refused yet."""


def prepareDataset(chat, dataset, target, options=None):
    """Propose to turn a raw table into a database of the kind ``target``; the user then decides on every step."""
    if dataset["profile"]["kind"] != "table":
        raise MiningError(f"{dataset['id']} is not a raw table but a database, which needs no preparation; the user "
                          "can change its kind to table")
    options = {name: str(value) for name, value in (options or {}).items() if value not in (None, "")}
    with chat.lock:
        previous = dataset.get("preparation")
        dataset["preparation"] = {"target": target, "options": options, "answers": {}, "next": None}
        try:
            _continue(chat, dataset)
        except MiningError:
            dataset["preparation"] = previous
            raise
    return dataset["preparation"]


def answerStep(chat, dataset, step, approved):
    """Approve or refuse the step that the preparation of the dataset waits for.

    Returns
    -------
    dict or None
        The prepared dataset after the last step; None if another step follows.
    """
    with chat.lock:
        preparation = dataset.get("preparation")
        if not preparation or preparation["next"]["name"] != step:     # answered already, in another window
            raise MiningError("this step does not wait for an answer")
        preparation["answers"][step] = approved is True
        try:
            return _continue(chat, dataset)
        except MiningError as error:
            dataset["preparation"] = None
            chat.data["notes"].append(f"The preparation of {dataset['id']} ended without a database: "
                                      f"{'a required step was refused' if not approved else 'it is not possible'}.")
            chat.save()
            raise MiningError(f"The preparation has ended: {error}") from None


def cancelPreparation(chat, dataset):
    with chat.lock:
        if dataset.get("preparation"):
            dataset["preparation"] = None
            chat.data["notes"].append(f"The user stopped the preparation of {dataset['id']}.")
            chat.save()


def _continue(chat, dataset):
    """Repeat the preparation with the answers given so far, up to the first step without an answer. The steps after
    an answer depend on it, and the file is written only at the end."""
    preparation = dataset["preparation"]
    answers = preparation["answers"]

    def approve(step):
        if step.name not in answers:
            preparation["next"] = {"name": step.name, "summary": step.summary, "required": step.required,
                                   "number": len(answers) + 1}
            raise _Unanswered
        return answers[step.name]

    target, path = preparation["target"], chat.folder / f"{dataset['id']}.prepared.tmp"
    try:
        table = _table(chat, dataset, True, preparation["options"])
        if not answers:
            # try it with every step approved, so that the user learns at once, and not after ten steps, what is missing
            _prepare.prepare(table, target, path, lambda step: True, preparation["options"])
            path.unlink()
        if table.firstLine and answers.get("first line"):
            dataset["profile"]["header"] = "confirmed"
        steps, scale = _prepare.prepare(table, target, path, approve, preparation["options"])
    except _Unanswered:
        chat.save()
        return None
    except _prepare.PreparationError as error:
        path.unlink(missing_ok=True)
        raise MiningError(str(error), error.public) from None
    except _prepare.Refused as error:
        raise MiningError(str(error)) from None
    identifier = chat.nextId("datasets")
    prepared = {"id": identifier, "name": f"{dataset['name'].rpartition('.')[0] or dataset['name']} ({target})",
                "file": f"{identifier}.txt", "kind": target, "sep": "\t", "added": now(), "steps": steps,
                "madeFrom": {"dataset": dataset["id"], "name": dataset["name"], "sha256": sha256(chat.folder / dataset["file"]),
                             "target": target, "options": preparation["options"], "steps": steps}}
    path.rename(chat.folder / prepared["file"])
    _profile(chat, prepared)
    if scale != 1:
        prepared["profile"]["utilitiesMultipliedBy"] = scale
    dataset["preparation"] = None
    chat.data["datasets"].append(prepared)
    refused = [step["step"] for step in steps if not step["approved"]]
    chat.data["notes"].append(f"The user approved the preparation of {dataset['id']}" + (
        f", except for {', '.join(refused)}" if refused else "") + f". The database is {describe(prepared)}" + (
        f". The utilities are multiplied by {scale}, so multiply a minUtil of the user by {scale}." if scale != 1
        else ""))
    chat.save()
    return prepared


def neighbourhood(chat, dataset, measure="euclidean", maxDist=None, share=5):
    """Add the neighbours of the points of a database as a dataset that a run can take as nFile.

    Without ``maxDist`` it is the distance at which the point in the middle has ``share`` neighbours, found on at most 2000
    points. Returns the new dataset, the distance and the average number of neighbours."""
    import contextlib

    import numpy as np

    from PAMI.extras.neighbours import _points

    path, sep = chat.folder / dataset["file"], dataset["profile"].get("separator") or "\t"
    if measure not in ("euclidean", "geodesic"):
        raise MiningError("the measure is euclidean or geodesic")
    if dataset["profile"]["kind"] == "table":
        raise MiningError(f"{dataset['id']} is a raw table; it must first be prepared as a database")
    points = np.array(list(_points.readPoints(str(path), sep, True).values()), dtype=float).reshape(-1, 2)
    if len(points) < 2:
        raise MiningError(f"the items of {dataset['id']} are no points such as Point(139.9 37.5)")
    if len(points) > 20000:
        raise MiningError(f"{dataset['id']} has {len(points)} points; at most 20000 can be compared with each other here")
    if measure == "geodesic" and (abs(points[:, 0]).max() > 180 or abs(points[:, 1]).max() > 90):
        raise MiningError("the points are not degrees of longitude and latitude; use the euclidean distance")
    advised = maxDist is None
    if advised:
        some = points[np.random.default_rng(7).permutation(len(points))[:2000]]
        nearest = []
        for x, y in some:
            if measure == "geodesic":                                  # the haversine formula is near enough for an advice
                a, b, c, d = np.radians([x, y, 0, 0])[:2].tolist() + [np.radians(points[:, 0]), np.radians(points[:, 1])]
                half = np.sin((d - b) / 2) ** 2 + np.cos(b) * np.cos(d) * np.sin((c - a) / 2) ** 2
                distances = 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(half, 0, 1)))
            else:
                distances = np.hypot(points[:, 0] - x, points[:, 1] - y)
            distances = np.sort(distances[distances > 0])
            if len(distances):
                nearest.append(distances[min(share, len(distances)) - 1])
        if not nearest:
            raise MiningError("all points are at the same place")
        # rounded up to three digits, so that the user can read it and the point in the middle keeps its neighbours
        maxDist = float(np.median(nearest))
        step = 10.0 ** (np.floor(np.log10(maxDist)) - 2)
        maxDist = float(f"{np.ceil(maxDist / step) * step:.6g}")
    elif isinstance(maxDist, bool) or not isinstance(maxDist, (int, float)) or not 0 < maxDist < float("inf"):
        raise MiningError("maxDist must be a positive number")
    if measure == "geodesic":
        try:
            from PAMI.extras.neighbours.FindNeighboursUsingGeodesic import FindNeighboursUsingGeodesic as Finder
        except ImportError:
            raise MiningError("geodesic distances need the package geopy: pip install geopy") from None
        if len(points) > 3000:
            raise MiningError("geodesic distances are computed here for at most 3000 points")
    else:
        from PAMI.extras.neighbours.FindNeighboursUsingEuclidean import FindNeighboursUsingEuclidean as Finder
    finder, target = Finder(str(path), maxDist, sep=sep), chat.folder / f"{dataset['id']}.neighbours.tmp"
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            finder.create()
            finder.save(str(target))
        size = target.stat().st_size
        with open(target, "rb") as source:
            made = addDataset(chat, f"neighbours_{dataset['id']}_{maxDist:g}.txt", source, size, size)
    finally:
        target.unlink(missing_ok=True)
    changeDataset(chat, made, "auxiliary", sep)
    with open(chat.folder / made["file"], encoding="utf-8") as file:
        counts = [max(0, len(line.rstrip("\n").rstrip(sep).split(sep)) - 1) for line in file if line.strip()]
    with chat.lock:
        made["madeFrom"] = {"dataset": dataset["id"], "measure": measure, "maxDist": maxDist,
                            "advised": advised}
        chat.save()
    return {"dataset": made["id"], "maxDist": maxDist, "unit": "km" if measure == "geodesic" else "units of the coordinates",
            "advised": advised, "points": len(points), "averageNeighbours": round(sum(counts) / len(points), 2)}


def preview(chat, dataset, lines=12):
    """The first lines of a dataset, for the user; they are not given to the language model."""
    path = chat.folder / dataset["file"]
    if dataset["profile"]["kind"] == "table" and (_databaseIO.getFileFormat(dataset["file"]) not in _TEXT or not _isUtf8(path)):
        table = _table(chat, dataset, force=True)
        return ["\t".join(row)[:300] for row in [table.columns, *table.rows[:lines - 1]]]
    with open(path, errors="replace", encoding='utf-8-sig') as file:
        return [line.rstrip("\n")[:300] for _, line in zip(range(lines), file)]


def publicProfile(dataset):
    """What the language model learns of a dataset: its kind and statistics, without its rows. The first line of a table
    may be a row, so that it is left out until the user has confirmed that it names the columns."""
    facts = dict(dataset["profile"])
    if facts.pop("header", None) is True:
        facts["numberOfColumns"] = facts.get("numberOfColumns", len(facts["columns"]))
        facts.pop("missing", None)                                     # it names the columns
        facts["columns"] = "known after the user has approved the step 'first line' of a preparation"
    return facts


def describe(dataset):
    """One line for the language model: the name and the public profile of a dataset."""
    return f"{dataset['id']} ({dataset['name']}): {json.dumps(publicProfile(dataset), ensure_ascii=False)}"


def exampleDataset(chat):
    """Add a small database of purchases, so that a user without data can try the interface."""
    baskets = ["bread milk butter", "bread milk", "bread butter jam", "milk cereal", "bread milk butter jam",
               "cereal milk banana", "bread butter", "milk banana cereal", "bread milk butter", "coffee sugar milk",
               "coffee sugar", "bread milk butter coffee sugar", "bread jam butter", "cereal milk",
               "coffee sugar bread",
               "milk butter bread", "banana cereal milk", "bread butter milk jam", "coffee milk sugar", "bread milk"]
    data = "".join(basket.replace(" ", "\t") + "\n" for basket in baskets).encode()
    return addDataset(chat, "groceries.txt", io.BytesIO(data), len(data), 2 ** 20)


# ---- algorithms

def algorithms(database=None):
    """The available algorithms by family, optionally those of one kind of database."""
    families = {}
    for entry in registry().values():
        title, kind, definition = FAMILIES[entry["family"]]
        if entry["available"] and not entry["knownFailure"] and database in (None, kind):
            family = families.setdefault(entry["family"], {"title": title, "database": kind,
                                                           "definition": definition, "algorithms": []})
            family["algorithms"].append({"id": entry["id"], "name": entry["name"], "patterns": entry["output"],
                                         "runsOn": entry["backend"], "parameters": _parameters(entry)})
    return families


def outputFile(entry):
    """The argument of the miners that ask for an output file (HUPMS and SHUGrowth): it is only used by save()."""
    return {"outFile": "patterns.txt"} if any(item["name"] == "outFile" and item["required"]
                                              for item in entry["parameters"]) else {}


def _parameters(entry):
    """The parameters that a user may set: the required ones, then the optional ones with their default."""
    listed = entry["parameters"] + entry.get("mineParameters", [])
    result = {}
    for item in sorted(listed, key=lambda item: not item["required"]):
        if item["name"] not in _RESERVED:
            result[item["name"]] = "required" if item["required"] else str(item["default"])
    return result


def resolve(name):
    """The registry entry of an algorithm given by its id or its short name; a CPU algorithm is preferred."""
    entries = registry()
    if name in entries:
        return entries[name]
    short = str(name).rsplit(".", 1)[-1].lower()
    found = [entry for entry in entries.values() if entry["name"].lower() == short]
    if not found:
        raise MiningError(f"PAMI has no algorithm named {name!r}; call list_algorithms for the names")
    return min(found, key=lambda entry: (not entry["available"], entry["backend"] != "cpu",
                                         ".basic." not in entry["id"]))


def _number(value):
    """A value as PAMI reads it: '3' is a count, whereas '3.0' is a proportion or a real number."""
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in ("true", "false", "none"):
            return {"true": True, "false": False, "none": None}[text.lower()]
        for kind in (int, float):
            try:
                return kind(text)
            except ValueError:
                continue
        return text
    return value


def _checked(chat, dataset, entry, parameters):
    """The arguments of the run as Python values, with every file replaced by its path; raises MiningError."""
    if not isinstance(parameters, dict):
        raise MiningError("the parameters must be an object of names and values")
    parameters = _execute.canonicalParameters(entry, {str(k): _number(v) for k, v in parameters.items()})
    parameters = {name: value for name, value in parameters.items() if value not in ("", None)}
    forbidden = sorted(name for name in parameters if name in _RESERVED)
    if forbidden:
        raise MiningError(f"{', '.join(forbidden)} cannot be set here: the dataset, its separator and the limits "
                          "belong to the run")
    arguments = {**parameters, **outputFile(entry)}
    for name in parameters:
        if name in _FILES:
            other = chat.find("datasets", parameters[name])
            if other is None:                                          # never a path: only what the user uploaded
                raise MiningError(f"{name} must be a dataset of this chat, such as D2; ask the user to upload the file")
            parameters[name] = other["id"]
            arguments[name] = str(chat.folder / other["file"])
    kind, needed = dataset["profile"]["kind"], entry["database"]
    if kind == "auxiliary":
        raise MiningError(f"{dataset['id']} was marked as an auxiliary file, not as a database")
    if kind == "table" and entry["output"] != "binary":                # a miner of binary matrices reads the header
        raise MiningError(f"{dataset['id']} is a raw table; it must first be prepared as a database")
    if kind == "table":
        _requireUtf8(chat.folder / dataset["file"], dataset["name"])
    if needed in ("graph", "sequence") and kind != needed:
        raise MiningError(f"{entry['name']} needs a {DATABASES[needed][0].lower()[:-1]}, but {dataset['id']} is read "
                          f"as {kind}; the user can change the kind of the dataset")
    try:
        _execute.arguments(entry, databaseOf(chat, dataset, entry), arguments, dataset["profile"]["separator"])
    except (_execute.ExecutionError, constraints.InvalidParameterError) as error:
        raise MiningError(str(error).replace(str(chat.folder) + "/", "")) from None
    return parameters, arguments


def propose(chat, dataset, algorithm, parameters, reason="", seconds=DEFAULT_SECONDS, memory=DEFAULT_MEMORY, stated=None):
    """Add a run that waits for the approval of the user; ``stated`` holds the user's conditions (:mod:`PAMI.chat._request`)."""
    found = chat.find("datasets", dataset)
    if found is None:
        known = ", ".join(item["id"] for item in chat.data["datasets"]) or "none; ask the user to upload one"
        raise MiningError(f"there is no dataset {dataset!r}; the datasets are: {known}")
    entry = resolve(algorithm)
    if not entry["available"]:
        raise MiningError(f"{entry['name']} cannot run on this computer: {entry['error']}")
    shown, _ = _checked(chat, found, entry, parameters or {})
    run = {"id": chat.nextId("runs"), "dataset": found["id"], "algorithm": entry["id"], "name": entry["name"],
           "family": FAMILIES[entry["family"]][0], "parameters": {name: str(value) for name, value in shown.items()},
           "optional": {name: default for name, default in _parameters(entry).items() if name not in shown},
           "reason": str(reason)[:1000], "status": "proposed", "position": len(chat.data["messages"]),
           "seconds": seconds, "memoryMB": memory, "added": now(),
           "testable": _significance.applicable(entry) is None}
    rows = _request.compare(stated, entry, shown, found["profile"].get("transactions"))
    if rows:
        run["request"] = rows
    advised = chat.data.get("advice", {}).get(found["id"] + " " + entry["id"], {})
    run["advice"] = {name: item for name, item in advised.items() if shown.get(name) == item["value"]}
    with chat.lock:
        chat.data["runs"].append(run)
        chat.save()
    return run


def start(chat, run, parameters=None, seconds=None, memory=None):
    """Start a run that the user has approved, with the parameters and limits that the user sees."""
    if _ending.is_set():
        raise MiningError("PAMI is ending")
    with chat.lock:
        if any(other["status"] in ("running", "checking") for other in chat.data["runs"]):
            raise MiningError("another run of this chat has not ended yet")
        dataset = chat.find("datasets", run["dataset"])
        if dataset is None:
            raise MiningError("the dataset of this run was removed")
        if run["status"] == "ok":
            raise MiningError("this run has ended; propose a new one")
        entry = resolve(run["algorithm"])
        shown, arguments = _checked(chat, dataset, entry, run["parameters"] if parameters is None else parameters)
        limits = {}
        for name, value, low, high in (("seconds", seconds, 1, 86400), ("memoryMB", memory, 64, 2 ** 20)):
            value = run[name] if value is None else value
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not low <= value <= high:
                raise MiningError(f"the limit of {'time' if name == 'seconds' else 'memory'} must lie between {low} "
                                  f"and {high}")
            limits[name] = value
        if run.get("request"):                                         # the user may have changed a value
            said = {"conditions": [row for row in run["request"] if row["name"] != "output"],
                    "output": next((row["value"] for row in run["request"] if row["name"] == "output"), None)}
            run["request"] = _request.compare(said, entry, shown, dataset["profile"].get("transactions"))
        run.update(limits, environment=_report.environment(), parameters={name: str(value) for name, value in shown.items()}, status="running",
                   separator=dataset["profile"]["separator"], started=now(), message=None, process=thisProcess())
        chat.cancelled.discard(run["id"])
        (chat.folder / f"{run['id']}.cancel").unlink(missing_ok=True)
        chat.save()
    thread = threading.Thread(target=_execution, args=(chat, run, dataset, entry, arguments), daemon=True)
    _threads.add(thread)
    thread.start()
    return thread


_threads, _ending = set(), threading.Event()


def stopAll(seconds=5):
    """Stop every run of this program and wait for the end of its processes, before the program itself ends."""
    _ending.set()
    for _ in range(2):                                                 # a study ends after the run that it waits for
        for thread in list(_threads):
            thread.join(seconds)
    _ending.clear()


def _execution(chat, run, dataset, entry, arguments):
    try:
        _executed(chat, run, dataset, entry, arguments)
    finally:
        _threads.discard(threading.current_thread())


def _executed(chat, run, dataset, entry, arguments):
    database, output = databaseOf(chat, dataset, entry), chat.folder / f"{run['id']}.jsonl"
    separator = dataset["profile"]["separator"]
    try:
        result = _execute.run(entry["id"], database, arguments, output, separator, run["seconds"], run["memoryMB"],
                              keepKeys=True, cancelled=lambda: _ending.is_set() or chat.stopped(run["id"]))
    except Exception as error:                                         # a run must always end in a final state
        result = {"status": "error", "error": type(error).__name__, "message": str(error)[:500]}
    outcome = {key: result.get(key) for key in ("status", "error", "message", "patterns", "peakMemoryMB", "columns")
               if result.get(key) is not None}
    outcome["runtime"] = result.get("seconds")
    if result["status"] == "error":
        outcome["message"] = f"{result.get('error')}: {result.get('message')}".replace(str(chat.folder) + "/", "")
    if result["status"] == "ok" and run.get("request"):
        target = chat.folder / f"{run['id']}.asked.jsonl"
        try:
            asked = _request.fulfilled(run["request"], entry, output, target, database, separator)
            if asked:
                outcome["fulfilled"] = asked
        except Exception as error:                                     # the patterns are there, only the count failed
            outcome["fulfilledError"] = type(error).__name__
        finally:
            target.unlink(missing_ok=True)
    checkable = (_definitions.defined(entry) and result["status"] == "ok"
                 and result["patterns"] <= _CHECKED_PATTERNS and readable(entry, dataset["profile"]["kind"]))
    if checkable:
        with chat.lock:
            run.update(outcome, status="checking")
            chat.save()
        try:
            (chat.folder / "check").mkdir(exist_ok=True)
            limits = (min(60, run["seconds"]), run["memoryMB"])
            checked = _validate.validate(
                entry, result, database, arguments, chat.folder / "check",
                lambda a, d, p, o: _execute.run(a, d, p, o, separator, *limits, cancelled=_ending.is_set), sep=separator)
            outcome["check"] = {"status": checked["status"], "note": checked["note"], "details": [
                f"{item['check']}: {item['details']}" for item in checked["checks"] if not item["passed"]]}
        except Exception as error:                                     # the patterns are there, only the check failed
            outcome["check"] = {"status": "partial", "note": f"the check ended with an error: {error}", "details": []}
        finally:
            shutil.rmtree(chat.folder / "check", ignore_errors=True)
    with chat.lock:
        run.update(outcome, ended=now())
        chat.data["notes"].append("The run " + summary(run))
        chat.save()


def _advice(run):
    """What to do about a result that cannot be used as it is."""
    if run["patterns"] == 0:
        return (" No pattern was found: the values are too strict for this dataset. Say so, and call recommend_run with only the values "
                "that the user has stated; if the user stated them all, ask which one may change.")
    if (run.get("fulfilled") or {}).get("kept") == 0:
        return (" No pattern satisfies the user's conditions on the result. Say so first, and propose a run with a looser value that the "
                "user has not stated.")
    if run["patterns"] > _MANY:
        return (" These are too many patterns to read. Suggest a stricter value, closed or maximal patterns, or only the significant "
                "or stable ones.")
    return ""


def stability(chat, run):
    """Test in which half of the database the patterns of a run hold (:mod:`PAMI.agent._stability`); returns the outcome."""
    rows, dataset, entry = _read(chat, run), chat.find("datasets", run["dataset"]), resolve(run["algorithm"])
    if dataset is None:
        raise MiningError("the dataset of this run was removed")
    kind, reason = dataset["profile"]["kind"], _stability.applicable(entry)
    if reason or kind not in ("transactional", "temporal"):
        raise MiningError(f"no test of stability: {reason or 'the dataset has values or another form'}")
    if len(rows) > _CHECKED_PATTERNS:
        raise MiningError(f"no test of stability for more than {_CHECKED_PATTERNS} patterns; use a stricter threshold")
    least = _number(run["parameters"].get("minSup"))
    if entry["output"] == "topk" or not isinstance(least, (int, float)):
        least = None
    elif isinstance(least, int):
        least = least / dataset["profile"]["transactions"]
    try:
        found = _stability.test([tuple(parts) for _, parts, _ in rows], chat.folder / dataset["file"],
                                run.get("separator") or dataset["profile"]["separator"], kind == "temporal", least)
    except ValueError as error:
        raise MiningError(str(error), "the stability of these patterns cannot be tested") from None
    changed = sorted((abs(first - second), number) for (number, _, _), (first, second, stable) in zip(rows, found["rows"]) if not stable)
    outcome = {"meaning": "not stable: below the threshold in one half, and the shares differ by more than chance explains",
               "split": found["split"], "threshold": round(found["threshold"], 6), "tested": len(rows),
               "stable": sum(stable for _, _, stable in found["rows"]),
               "largestChanges": [{"number": number, "items": rows[number - 1][1], "shares": [round(x, 4) for x in found["rows"][number - 1][:2]]}
                                  for _, number in reversed(changed[-10:])]}
    with chat.lock:
        run["stability"] = {key: outcome[key] for key in ("split", "threshold", "tested", "stable")}
        chat.save()
    return outcome


def supportMeans(parameters):
    """How minSup is to be read, for the language model: 10 is a number of transactions and not 10 %."""
    try:
        value = _number(parameters.get("minSup"))
    except (ValueError, TypeError):
        return ""
    if type(value) is int and value >= 1:
        return f"minSup {value} is an absolute number, not a percentage"
    return f"minSup {value} is a proportion, {100 * value:g} %" if type(value) is float and 0 < value < 1 else ""


def summary(run, forUser=False):
    """One line on the state of a run. The message of an error may quote the data (``invalid literal: 'x'``), so that
    only the user sees it, and the language model learns the type of the error."""
    text = f"{run['id']} ({run['name']} on {run['dataset']} with {json.dumps(run['parameters'])}) "
    if run["status"] == "ok":
        means = "" if forUser else supportMeans(run["parameters"])
        checked = run.get("check") or {}
        text += f"ended with {run['patterns']} patterns in {run.get('runtime')} s"
        asked = run.get("fulfilled")
        text += f"; {asked['kept']} of them satisfy the user's conditions {json.dumps(asked['conditions'], ensure_ascii=False)}" if asked else ""
        return text + (f"; check against the definition: {checked['status']}." if checked else ".") + (f" {means}." if means else "") + _advice(run)
    if run["status"] == "proposed":
        return text + "waits for the approval of the user."
    text += f"has the status {run['status']}"
    if run["status"] == "error" and not forUser:
        return text + (f": {run.get('error') or 'Error'}. The message, which may quote the data, is shown to the user "
                       "only: ask for it if you need it.")
    return text + (f": {run['message']}." if run.get("message") else ".")


# ---- patterns

_cache, _cacheLock = OrderedDict(), threading.Lock()                   # the patterns of the last two runs shown


def _read(chat, run):
    if run["status"] not in ("ok", "checking"):
        raise MiningError(f"the run {summary(run)}")
    path = chat.folder / f"{run['id']}.jsonl"
    tested = run.get("significance")
    key = (str(path), run.get("started"), bool(tested))
    with _cacheLock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    form = resolve(run["algorithm"])["database"]
    rows = []
    try:
        with open(path, encoding='utf-8-sig') as file:
            for number, line in enumerate(file, 1):
                record = json.loads(line)
                parts = record["items"]
                if form == "graph":                                        # the vertices before the edges, as mined
                    parts = record["key"] if isinstance(record["key"], list) else [record["key"].strip()]
                elif form == "rules":
                    arrow = parts.index("=>")
                    parts = [f"{', '.join(parts[:arrow])} => {', '.join(parts[arrow + 1:])}"]
                rows.append((number, parts, record["values"]))
    except OSError:
        raise MiningError("the result file is missing; run the algorithm again") from None
    if tested:
        with open(chat.folder / f"{run['id']}.significance.json", encoding='utf-8-sig') as file:
            rows = [(number, parts, [*values, p]) for (number, parts, values), p in zip(rows, json.load(file))]
    with _cacheLock:
        _cache[key] = rows
        while len(_cache) > 2:
            _cache.popitem(last=False)
    return rows


def runOf(chat, name):
    """The run with an id, such as R1, if it has patterns to read."""
    found = chat.find("runs", name)
    if found is None:
        raise MiningError(f"there is no run {name!r}")
    if found["status"] != "ok":
        raise MiningError(f"the run {found['id']} has no finished result")
    return found


_indexes = OrderedDict()


def searchable(chat, run):
    """The patterns of a run as :class:`PAMI.agent._search.Patterns`, in the order of their numbers."""
    key = (str(chat.folder / f"{run['id']}.jsonl"), run.get("started"))
    with _cacheLock:
        if key in _indexes:
            _indexes.move_to_end(key)
            return _indexes[key]
    entry, rows = resolve(run["algorithm"]), _read(chat, dict(run, significance=None))
    if entry["database"] == "graph":
        elements, form = [parts for _, parts, _ in rows], "graph"
    else:
        with open(chat.folder / f"{run['id']}.jsonl", encoding='utf-8-sig') as file:
            elements, form = [json.loads(line)["items"] for line in file], _execute.form(entry)
    held = _search.Patterns(elements, form, "uzzy" in entry["family"])
    with _cacheLock:
        _indexes[key] = held
        while len(_indexes) > 2:
            _indexes.popitem(last=False)
    return held


def columns(run, rows):
    """The names of the measures, from the data frame of the algorithm when they fit the values."""
    width = max((len(values) for _, _, values in rows[:1000]), default=0)
    if run.get("significance"):
        return [*columns(dict(run, significance=None), [(n, parts, values[:-1]) for n, parts, values in rows[:1000]]),
                P_VALUE]
    names = (run.get("columns") or [])[1:]
    return names if len(names) == width else ["Support"] if width == 1 else [f"Measure {i + 1}" for i in range(width)]


def patterns(chat, run, search="", minLength=1, sort=None, descending=True, numbers=None,
             significant=False, notes=None):
    """The measures' names and the patterns [(number, items, values)] that match, in the chosen order.

    ``search`` is a text or a dict of conditions on the items (:mod:`PAMI.agent._search`), which may also name an item by
    its meaning in a file of the user; the list ``notes`` receives how its terms were read. ``sort`` is ``length``, ``pattern`` or the name of a
    measure; ``numbers`` keeps only the patterns with these numbers, and ``significant`` those that passed the
    test of :func:`significance`.
    """
    rows = _read(chat, run)
    names = columns(run, rows)
    if significant:
        if not run.get("significance"):
            raise MiningError(f"the significance of the patterns of {run['id']} was not tested yet")
        rows = [row for row in rows if row[2][-1] is not None and row[2][-1] <= run["significance"]["alpha"]]
    try:
        query = _search.queryOf(search)
        if query:
            from PAMI.chat import _knowledge

            found, read = searchable(chat, run).search(query, _knowledge.meanings(chat, run))
            if notes is not None:
                notes += read
            found = {position + 1 for position in found}
            rows = [row for row in rows if row[0] in found]
    except ValueError as error:
        raise MiningError(str(error)) from None
    if minLength > 1 or numbers:
        wanted = set(numbers or ())
        rows = [row for row in rows if len(row[1]) >= minLength and (not wanted or row[0] in wanted)]
    if sort == "length":
        rows = sorted(rows, key=lambda row: len(row[1]), reverse=descending)
    elif sort == "pattern":
        rows = sorted(rows, key=lambda row: row[1], reverse=descending)
    elif sort is not None:
        if sort not in names:
            raise MiningError(f"sort must be length, pattern or one of the measures {', '.join(names)}")
        index = names.index(sort)
        known = [row for row in rows if len(row[2]) > index and row[2][index] is not None]
        without = [row for row in rows if not (len(row[2]) > index and row[2][index] is not None)]
        rows = sorted(known, key=lambda row: row[2][index], reverse=descending) + without      # none is lost
    return names, rows


def significance(chat, run, alpha=_significance.ALPHA, seconds=60):
    """Test which patterns of a run are associations and not due to chance (:mod:`PAMI.agent._significance`).

    The corrected p-value becomes the last measure of the patterns, None for a single item and for a pattern that was
    not tested. Returns the outcome, which is also kept with the run.
    """
    try:
        alpha = _significance.checkAlpha(alpha)
    except ValueError as error:
        raise MiningError(str(error)) from None
    rows = _read(chat, dict(run, significance=None))
    dataset = chat.find("datasets", run["dataset"])
    if dataset is None:
        raise MiningError("the dataset of this run was removed")
    entry = resolve(run["algorithm"])
    reason = _significance.applicable(entry)
    if reason:
        raise MiningError(f"no significance test: {reason}")
    _, arguments = _checked(chat, dataset, entry, run["parameters"])
    try:
        tester = _significance.Tester(entry, str(databaseOf(chat, dataset, entry)), arguments,
                                      run.get("separator") or dataset["profile"]["separator"])
    except ValueError as error:
        raise MiningError(str(error), "the significance of these patterns cannot be tested") from None
    # with the level 1 no test ends early, so that the p-values of all patterns are exact
    found = tester.testAll([tuple(parts) for _, parts, _ in rows], alpha=1, seconds=seconds)
    values = [found.get(tuple(parts)) for _, parts, _ in rows]
    outcome = {"alpha": alpha, "tested": sum(p is not None for p in values),
               "significant": sum(p is not None and p <= alpha for p in values),
               "untested": sum(p is None for p in found.values())}
    with chat.lock:
        path = chat.folder / f"{run['id']}.significance.json"
        path.write_text(json.dumps(values))
        run["significance"] = outcome
        chat.save()
    with _cacheLock:                                                   # a repeated test may have tested more patterns
        _cache.clear()
    return outcome


def checkAnswer(chat, start):
    """Check the numbers of the last answer against the runs that it is about (:mod:`PAMI.agent._explain`).

    ``start`` is the position of the first message of the turn. The answer is about the runs that it names, or whose
    patterns the model has read in this turn, and otherwise about the last one. Returns None if there is nothing to
    check, and otherwise the ``status`` and a ``text`` for the user.
    """
    messages = chat.data["messages"]
    text, turn = messages[-1]["content"], messages[start:-1]
    ended = {run["id"]: run for run in chat.data["runs"]
             if run["status"] == "ok" and run["patterns"] <= _CHECKED_PATTERNS}
    named = [name for name in ended if re.search(rf"\b{name}\b", text)]
    read = [call["arguments"].get("run") for message in turn for call in message.get("toolCalls") or ()
            if isinstance(call["arguments"], dict)]
    chosen = named or [name for name in ended if name in read] or list(ended)[-1:]
    facts, names = [], []
    from PAMI.chat import _knowledge, _teaching

    for name in chosen:
        run, entry = ended[name], resolve(ended[name]["algorithm"])
        try:
            rows = _read(chat, run)
        except MiningError:                                            # the file was removed
            continue
        profile = (chat.find("datasets", run["dataset"]) or {}).get("profile", {})
        tested = run.get("significance") or {}
        values = {"the number of distinct items": profile.get("items"), "the runtime": run.get("runtime"),
                  "the peak memory": run.get("peakMemoryMB"), "the average length": profile.get("averageLength"),
                  "the shortest transaction": profile.get("minLength"), "alpha": tested.get("alpha"),
                  "the longest transaction": profile.get("maxLength"), "the density": profile.get("density")}
        parameters = {}
        for key, value in run["parameters"].items():
            try:
                parameters[key] = float(value)
            except ValueError:                                         # a file or a word
                parameters[key] = value
        facts.append(_explain.Facts(
            [(items, measures) for _, items, measures in rows], profile.get("transactions"),
            {key: value for key, value in values.items() if isinstance(value, (int, float))},
            {f"{key} patterns": tested[key] for key in ("tested", "significant") if key in tested}, parameters,
            _execute.form(entry) == "sequence"))
        held = _knowledge.knowledge(chat, run)
        if held:                                                       # an answer may name an item by its meaning
            facts[-1].addNames(held.aliases())
            names += [text for found in held.meanings.values() for text in found["fields"].values()]
    documents = _teaching.library(chat).documents if _teaching.items(chat, "documents") else {}
    citations, wrong = _domain.checkCitations(text, documents, _teaching.library(chat)) if documents else (0, [])
    if not facts:
        return {"status": "unsupported", "text": "; ".join(wrong)} if wrong else None
    text = _domain.withoutCitations(text, documents)
    known = [number for message in messages if message["role"] == "user" for number in
             _explain.numbersIn(message["content"].replace(message.get("note") or "\0", ""))]     # not those of the facts
    known += [number for message in turn if message["role"] == "tool" and message["name"] != "get_patterns"
              for number in _explain.numbersIn(message["content"])]
    known += [number for name in names[:20000] for number in _explain.numbersIn(name)]
    outcome = _explain.check(text, facts, known)
    if outcome["status"] == "noNumbers" and not citations:
        return None
    said = [] if outcome["status"] == "noNumbers" else [_explain.describe(outcome)]
    if citations:
        said.append("; ".join(wrong) if wrong else f"{citations} citation{'s' * (citations > 1)} of your documents found")
    return {"status": "unsupported" if wrong or outcome["status"] == "unsupported" else "supported", "text": ". ".join(said)}


FORMATS = {"csv": "text/csv; charset=utf-8", "tsv": "text/tab-separated-values; charset=utf-8",
           "json": "application/json",
           "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}


def export(names, rows, fileFormat):
    """The patterns as the bytes of a csv, tsv, json or xlsx file: the items, the length and every measure."""
    if fileFormat not in FORMATS:
        raise MiningError(f"the format must be one of {', '.join(FORMATS)}")
    if fileFormat == "json":
        return json.dumps([dict(zip(names, values), Pattern=items) for _, items, values in rows],
                          ensure_ascii=False, indent=1).encode()
    header = ["Pattern", "Length", *names]
    # control characters are not allowed in a sheet and useless in a text file
    table = ([_CONTROL.sub("", ", ".join(items)), len(items), *values] for _, items, values in rows)
    if fileFormat == "xlsx":
        if len(rows) >= 1_048_576:
            raise MiningError("an Excel sheet cannot hold so many patterns; save them as csv")
        try:
            import openpyxl
        except ImportError:
            raise MiningError("Excel files need the package openpyxl: pip install openpyxl") from None
        workbook = openpyxl.Workbook(write_only=True)
        sheet = workbook.create_sheet("Patterns")
        sheet.append(header)
        for row in table:
            cell = openpyxl.cell.WriteOnlyCell(sheet, value=row[0])
            cell.data_type = "s"                                       # an item such as =1+1 is text, not a formula
            sheet.append([cell, *row[1:]])
        output = io.BytesIO()
        workbook.save(output)
        return output.getvalue()
    text = io.StringIO()
    writer = csv.writer(text, delimiter="," if fileFormat == "csv" else "\t", lineterminator="\r\n")
    writer.writerow(header)
    # a spreadsheet would compute a cell such as =1+1; the apostrophe marks it as text
    writer.writerows([("'" if _FORMULA.match(row[0]) else "") + row[0], *row[1:]] for row in table)
    # the byte order mark tells Excel that a csv file is UTF-8, so that Japanese item names are shown correctly
    return text.getvalue().encode("utf-8-sig" if fileFormat == "csv" else "utf-8")
