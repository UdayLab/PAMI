"""Studies of several runs, comparisons of two results, and the reason why a pattern was found.

A study is a plan of runs that the user approves once. PAMI then executes them one after another, compares their results
and writes a report. Every number of this module is computed from the results and the database, none by a language model.
"""

import contextlib
import json
import math
import re
import statistics
import tempfile
import threading
from datetime import datetime
from pathlib import Path

from PAMI.agent import _definitions, _domain, _execute
from PAMI.agent._search import Patterns
from PAMI.agent.teaching._export import FORMATS, save
from PAMI.agent.teaching._lessons import _sequence
from PAMI.agent.teaching._steps import sequenceName, table
from PAMI.chat import _mining, _teaching
from PAMI.chat._mining import P_VALUE, MiningError
from PAMI.chat._store import now, thisProcess

MAX_RUNS = 8
_MOST_PATTERNS = 500_000                                               # of a result that is compared
_ORDERED = ("sequence", "graph", "rules")                              # their patterns are more than a set of items


def _runOf(chat, name):
    found = chat.find("runs", name)
    if found is None:
        raise MiningError(f"there is no run {name!r}")
    return found


# ---- the comparison of two results

def _keyed(chat, run):
    """``({key: (items, values)}, measures)`` of a run, the key being equal for the same pattern of another run."""
    if run["status"] != "ok":
        raise MiningError(f"the run {_mining.summary(run)}")
    if run["patterns"] > _MOST_PATTERNS:
        raise MiningError(f"{run['id']} has more than {_MOST_PATTERNS} patterns; raise its thresholds to compare it")
    form = _mining.resolve(run["algorithm"])["database"]
    names, rows = _mining.patterns(chat, run)
    if form not in _ORDERED:
        return {frozenset(items): (items, values) for _, items, values in rows}, names
    with open(chat.folder / f"{run['id']}.jsonl", encoding='utf-8-sig') as file:             # the items alone lose the order of the events
        keys = [json.dumps(json.loads(line)["key"], ensure_ascii=False) for line in file]
    return {keys[number - 1]: ([_events(keys[number - 1])] if form == "sequence" else items, values)
            for number, items, values in rows}, names


def _events(key):
    """A sequence with its events in braces, such as <{a, b} {c}>."""
    try:
        return sequenceName(_sequence(json.loads(key)))
    except (TypeError, ValueError, IndexError):
        return key


def _facts(run):
    return {"run": run["id"], "algorithm": run["name"], "patternType": run["family"], "dataset": run["dataset"],
            "parameters": run["parameters"], "patterns": run["patterns"], "seconds": run.get("runtime"),
            "memoryMB": run.get("peakMemoryMB"), "check": (run.get("check") or {}).get("status", "not checked")}


def compare(chat, first, second, limit=10):
    """Compare the results of two runs.

    The supports of two datasets are compared as shares of their transactions, since the datasets may differ in size.
    """
    first, second = _runOf(chat, first), _runOf(chat, second)
    if first is second:
        raise MiningError("name two different runs")
    forms = [_mining.resolve(run["algorithm"])["database"] for run in (first, second)]
    if forms[0] != forms[1] and set(forms) & set(_ORDERED):
        raise MiningError(f"{first['id']} and {second['id']} have different kinds of patterns, which cannot be compared")
    (one, names), (other, otherNames) = _keyed(chat, first), _keyed(chat, second)
    places = [(name, names.index(name), otherNames.index(name)) for name in names if name in otherNames and name != P_VALUE]
    places.sort(key=lambda place: place[0].lower() != "support")
    both = [key for key in one if key in other]
    result = {"first": _facts(first), "second": _facts(second), "inBoth": len(both),
              "onlyInFirst": len(one) - len(both), "onlyInSecond": len(other) - len(both)}
    size = [1, 1]
    if places:
        name = places[0][0]
        if first["dataset"] != second["dataset"] and "support" in name.lower():
            counts = [(chat.find("datasets", run["dataset"]) or {}).get("profile", {}).get("transactions")
                      for run in (first, second)]
            size = counts if all(counts) else size
        shares = size != [1, 1]
        result["measure"] = name + (" as a share of the transactions" if shares else "")

        def pair(key):
            return [None if values[place] is None else values[place] / n if shares else values[place]
                    for values, place, n in zip((one[key][1], other[key][1]), places[0][1:], size)]

        changes = [(key, *pair(key)) for key in both]
        changes = [(key, a, b) for key, a, b in changes if a is not None and b is not None
                   and not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)]
        result.update(higherInSecond=sum(b > a for _, a, b in changes), lowerInSecond=sum(b < a for _, a, b in changes))
        changes.sort(key=lambda change: -abs(change[2] - change[1]))
        result["largestChanges"] = [{"items": one[key][0], "first": _round(a), "second": _round(b)}
                                    for key, a, b in changes[:limit]]
    for label, own, against, place, n in (("onlyInFirst", one, other, 1, size[0]), ("onlyInSecond", other, one, 2, size[1])):
        rest = [row for key, row in own.items() if key not in against]
        if places:
            index = places[0][place]
            rest.sort(key=lambda row: (row[1][index] is None, -(row[1][index] or 0)))
        result[label + "Examples"] = [{"items": items, "value": _round(values[places[0][place]] / n) if places and values[
            places[0][place]] is not None else None} for items, values in rest[:limit]]
    # the same question to two algorithms has one answer
    result["sameQuestion"] = _question(first) == _question(second) and _output(first) != "topk"
    if result["sameQuestion"]:
        result["agree"] = len(both) == len(one) == len(other) and all(
            values[i] is None or other[key][1][j] is None or math.isclose(values[i], other[key][1][j], rel_tol=1e-4, abs_tol=1e-6)
            for key, (_, values) in one.items() for _, i, j in places)
    result["note"] = ("A pattern that only one run has does not satisfy the thresholds of the other one; it may still occur "
                      "there. The comparison does not test whether a difference is due to chance.")
    return result


def _question(run):
    return run["dataset"], run["family"], run["parameters"], _output(run)


def _output(run):
    return _mining.resolve(run["algorithm"])["output"]


def _round(value):
    if isinstance(value, float):
        return int(value) if value.is_integer() else round(value, 6)
    return value


def comparisonText(found):
    """The comparison as Markdown."""
    a, b = found["first"], found["second"]
    names = [f"{run['run']} ({run['algorithm']} on {run['dataset']})" for run in (a, b)]
    lines = [table(["", *names], [
        ["Parameters", *(", ".join(f"{k} = {v}" for k, v in run["parameters"].items()) for run in (a, b))],
        ["Patterns", a["patterns"], b["patterns"]], ["Seconds", a["seconds"], b["seconds"]],
        ["Memory (MB)", a["memoryMB"], b["memoryMB"]], ["Check against the definition", a["check"], b["check"]]]), "",
        f"{found['inBoth']} patterns are in both results, {found['onlyInFirst']} only in {a['run']} and "
        f"{found['onlyInSecond']} only in {b['run']}."]
    if found["sameQuestion"]:
        lines += ["", "Both runs answer the same question, and their results **" + (
            "agree**." if found["agree"] else "do not agree**. One of them is wrong; do not rely on them.")]
    if found.get("largestChanges"):
        lines += ["", f"Of the common patterns, {found['higherInSecond']} have a higher value in {b['run']} and "
                  f"{found['lowerInSecond']} a lower one. The largest changes ({found['measure']}):", "",
                  table(["Pattern", a["run"], b["run"]], [[", ".join(row["items"]), row["first"], row["second"]]
                                                          for row in found["largestChanges"]])]
    for label, run in (("onlyInFirst", a), ("onlyInSecond", b)):
        if found[label]:
            lines += ["", f"Only in {run['run']}" + (f", the first {len(found[label + 'Examples'])}" if found[label] > len(
                found[label + "Examples"]) else "") + ":", "", table(["Pattern", found.get("measure", "Value")], [
                    [", ".join(row["items"]), row["value"]] for row in found[label + "Examples"]])]
    return "\n".join([*lines, "", found["note"]])


# ---- why a pattern was found

def explain(chat, run, number=None, rows=False, items=None):
    """The reason why a pattern satisfies the thresholds, or why a combination of ``items`` is not in the result, computed
    again from the database. What the user's documents say about the items is added.

    ``rows`` adds the numbers and timestamps of the transactions that hold the pattern, which only the user sees.
    """
    run = _runOf(chat, run)
    if (number is None) == (not items):
        raise MiningError("give the number of a pattern or the items of a combination")
    _, found = _mining.patterns(chat, dict(run, significance=None), numbers=None if items else [number])
    if not items:
        if not found:
            raise MiningError(f"{run['id']} has no pattern No. {number}")
        items = found[0][1]
    else:
        number = 0
    entry, dataset = _mining.resolve(run["algorithm"]), chat.find("datasets", run["dataset"])
    if dataset is None:
        raise MiningError("the dataset of this run was removed")
    unable = MiningError("PAMI can explain only patterns that are sets of items and whose type has an independent definition")
    if not _definitions.defined(entry) or _definitions._class(entry) is not _definitions.ItemModel:
        raise unable
    _, arguments = _mining._checked(chat, dataset, entry, run["parameters"])
    separator = run.get("separator") or dataset["profile"]["separator"]      # as it was read in the run
    try:
        header, records = _definitions.read(entry, _mining.databaseOf(chat, dataset, entry), separator)
        reported = {tuple(parts): values for _, parts, values in _mining._read(chat, dict(run, significance=None))} \
            if entry["output"] == "topk" else None
        model = _definitions.model(entry, header, records, arguments, separator, reported)
        documents = _teaching.items(chat, "documents")
        fuzzy = "uzzy" in run["family"]
        held = _domain.Knowledge(_teaching.library(chat).documents if documents else {}, model.items, fuzzy)
        if not number:
            items = _named(items, model.items, held, fuzzy)
            number = next((position for position, known in enumerate(_mining.searchable(chat, run).sets, 1)
                           if known == set(items)), None)
        verdict = model.evaluate(tuple(items))
    except _definitions.Unsupported:
        raise unable from None
    if verdict is None and number:
        raise MiningError("the pattern does not occur in the database by its definition; do not rely on this result")
    names = _mining.columns(dict(run, significance=None), found)
    cover = sorted(model.cover(tuple(items)))
    share = len(cover) / max(1, model.size)
    alone = {item: model.support(item) for item in items}
    result = {"run": run["id"], "number": number, "items": items, "patternType": run["family"],
              "satisfiesTheDefinition": bool(verdict and verdict.ok),
              "measures": dict(zip(names, map(_round, verdict.values))) if verdict else {},
              "thresholds": {name: _round(value) for name, value in model.t.items()
                             if isinstance(value, (int, float)) and not isinstance(value, bool)},
              **({"note": means} if (means := _mining.supportMeans(run["parameters"])) else {}),
              "transactions": model.size, "transactionsWithPattern": len(cover), "share": round(share, 6),
              "transactionsWithItem": alone}
    if len(items) > 1 and cover:
        expected = math.prod(count / model.size for count in alone.values())
        result["timesMoreThanIndependent"] = round(share / expected, 4) if expected else None
        if len(items) <= 12:
            rest = {item: len(model.cover(tuple(i for i in items if i != item))) for item in items}
            result["shareOfTheOthersWithItem"] = {item: round(len(cover) / count, 4) for item, count in rest.items()}
    if "temporal" in model.options and cover:
        stamps = model.stampsOf(cover)
        gaps = _definitions.gaps(stamps)
        if gaps:
            result["gaps"] = {"shortest": min(gaps), "median": statistics.median(gaps), "longest": max(gaps)}
    if number is None:
        result["inTheResult"] = False
        # a closed or maximal result leaves out patterns that satisfy the thresholds
        thresholds = model._verdict(tuple(items), cover) if verdict and entry["output"] in ("closed", "maximal") else verdict
        result["satisfiesTheThresholds"] = bool(thresholds and thresholds.ok)
        if result["satisfiesTheThresholds"]:
            result["largerPatternsInTheResult"] = [
                {"number": position, "items": sorted(known)} for position, known in
                enumerate(_mining.searchable(chat, run).sets, 1) if known > set(items)][:5]
    known = held.about(items, 4)
    if known["items"] or known["passages"]:
        result["knowledge"] = known
    if rows:
        result["rows"] = [row + 1 for row in cover[:20]]
        if "temporal" in model.options:
            result["timestamps"] = [model.stamps[row] for row in cover[:20]]
    return result


def _named(names, known, held, fuzzy):
    """The items of the data for the names that a user or a model wrote; each must stand for one item."""
    patterns, items = Patterns([known], fuzzy=fuzzy), []
    for name in names:
        found, _ = patterns.read(str(name), held.names())
        if not found:
            raise MiningError(f"the data have no item like {name!r}", "the data have no item of this name")
        if len(found) > 1:
            raise MiningError(f"{name!r} may be any of these items: {', '.join(found[:10])}; name one")
        items.append(found[0])
    return sorted(set(items))


def explanationText(found):
    """The reason as Markdown."""
    text = _reasonText(found)
    return text + ("\n\n**What your documents say**\n\n" + _domain.knowledgeText(found["knowledge"]) if found.get("knowledge") else "")


def _reasonText(found):
    pattern, size = ", ".join(found["items"]), found["transactions"]
    if found.get("inTheResult") is False:
        lines = [f"**{pattern}** is not in the result of {found['run']} ({found['patternType']}).", ""]
        if found["satisfiesTheThresholds"]:
            larger = found.get("largerPatternsInTheResult")
            reason = "It satisfies the thresholds, but " + (
                "the result keeps only larger patterns that contain it: " + "; ".join(
                    f"No. {item['number']} ({', '.join(item['items'])})" for item in larger) if larger else
                "the kind of the result, such as closed, maximal or the best k patterns, leaves it out") + "."
        else:
            reason = "It does not satisfy the thresholds." if found["transactionsWithPattern"] else \
                "The items never occur together."
        lines += [reason, "", f"{found['transactionsWithPattern']} of {size} transactions hold it ({found['share']:.2%})."]
        if found["measures"]:
            lines += ["", table(["Measure", "Value"], found["measures"].items())]
        lines += ["", table(["Threshold", "Value that the algorithm used"], found["thresholds"].items()), "",
                  table(["Item", "Transactions with it"], found["transactionsWithItem"].items())]
        return "\n".join(lines)
    lines = [f"**{pattern}** is No. {found['number']} of {found['run']} ({found['patternType']}).", "",
             f"{found['transactionsWithPattern']} of {size} transactions hold it ({found['share']:.2%})."]
    lines += ["", table(["Measure of the pattern", "Value"], found["measures"].items()), "",
              table(["Threshold", "Value that the algorithm used"], found["thresholds"].items()), "",
              "Computed again from the database, the pattern " + (
                  "satisfies all conditions." if found["satisfiesTheDefinition"] else
                  "**does not satisfy** the conditions; do not rely on this result.")]
    if len(found["items"]) > 1:
        others = found.get("shareOfTheOthersWithItem", {})
        lines += ["", table(["Item", "Transactions with it", "Share of the transactions with the other items that also hold it"],
                            [[item, count, f"{others[item]:.2%}" if item in others else "-"]
                             for item, count in found["transactionsWithItem"].items()])]
        times = found.get("timesMoreThanIndependent")
        if times is not None:
            lines += ["", f"The items occur together {times:g} times as often as they would if they were independent of each "
                      "other (1 means no relation)."]
    if found.get("gaps"):
        gaps = found["gaps"]
        lines += ["", f"The time between two occurrences is {gaps['shortest']} to {gaps['longest']}, with the median "
                  f"{gaps['median']:g}."]
    if found.get("rows"):
        more = " (the first 20)" if found["transactionsWithPattern"] > 20 else ""
        lines += ["", f"Transactions{more}: " + ", ".join(map(str, found["rows"]))]
        if found.get("timestamps"):
            lines += ["", f"Timestamps{more}: " + ", ".join(map(str, found["timestamps"]))]
    return "\n".join(lines)


# ---- studies

def studies(chat):
    """The studies of a chat; a chat of an earlier version has none."""
    return chat.data.setdefault("studies", [])


def find(chat, name):
    found = next((study for study in studies(chat) if study["id"].lower() == str(name).strip().lower()), None)
    if found is None:
        raise MiningError(f"there is no study {name!r}")
    return found


def propose(chat, title, question, runs):
    """Add a plan of 2 to 8 runs, each with ``dataset``, ``algorithm``, ``parameters`` and ``reason``, that waits for the
    approval of the user. If one of them is not possible, none is added."""
    if not 2 <= len(runs) <= MAX_RUNS:
        raise MiningError(f"a study has 2 to {MAX_RUNS} runs")
    added = []
    with chat.lock:
        try:
            for number, run in enumerate(runs, 1):
                try:
                    added.append(_mining.propose(chat, run["dataset"], run["algorithm"], run.get("parameters"),
                                                 run.get("reason", "")))
                except MiningError as error:
                    raise MiningError(f"run {number}: {error}", f"run {number}: {error.public}") from None
        except BaseException:
            chat.data["runs"] = [run for run in chat.data["runs"] if run not in added]
            chat.save()
            raise
        study = {"id": chat.nextId("studies"), "title": " ".join(str(title).split())[:100] or "Study",
                 "question": str(question)[:1000], "runs": [run["id"] for run in added], "status": "proposed",
                 "position": len(chat.data["messages"]), "added": now()}
        for run in added:
            run["study"] = study["id"]
        studies(chat).append(study)
        chat.save()
    return study


def start(chat, study):
    """Execute the runs of a study that the user has approved, one after another, in a thread."""
    with chat.lock:
        if study["status"] == "running":
            raise MiningError("this study is running")
        if any(run["status"] in ("running", "checking") for run in chat.data["runs"]) or any(
                other["status"] == "running" for other in studies(chat)):
            raise MiningError("another run of this chat has not ended yet")
        waiting = [run for run in map(lambda name: _runOf(chat, name), study["runs"]) if run["status"] != "ok"]
        if not waiting:
            raise MiningError("all runs of this study have ended")
        study.update(status="running", started=now(), process=thisProcess())
        chat.cancelled.discard(study["id"])
        (chat.folder / f"{study['id']}.cancel").unlink(missing_ok=True)
        chat.save()
    thread = threading.Thread(target=_execution, args=(chat, study, waiting), daemon=True)
    _mining._threads.add(thread)
    thread.start()
    return thread


def _execution(chat, study, waiting):
    try:
        for run in waiting:
            if chat.stopped(study["id"]) or _mining._ending.is_set():
                break
            try:
                thread = _mining.start(chat, run)
                while thread.is_alive():
                    thread.join(0.2)
                    if chat.stopped(study["id"]):
                        chat.requestStop(run["id"])
            except Exception as error:                                 # the other runs do not depend on this one
                if _mining._ending.is_set():
                    break
                with chat.lock:
                    run.update(status="error", error=type(error).__name__, message=str(error)[:500])
    finally:
        done = sum(_runOf(chat, name)["status"] == "ok" for name in study["runs"])
        stopped = chat.stopped(study["id"]) or _mining._ending.is_set()
        _mining._threads.discard(threading.current_thread())
        with chat.lock:
            study.update(status="stopped" if stopped else "ended", ended=now())
            chat.data["notes"].append(f"The study {study['id']} was {'stopped' if stopped else 'completed'}: {done} of "
                                      f"{len(study['runs'])} runs have a result. compare_runs compares two of them.")
            chat.save()


def stop(chat, study):
    chat.requestStop(study["id"])


def takeBack(chat, start):
    """Remove the studies that an unfinished turn has proposed, with their runs; the caller holds the lock and saves."""
    gone = [study for study in studies(chat) if study["position"] > start and study["status"] == "proposed"]
    names = {study["id"] for study in gone}
    chat.data["studies"] = [study for study in studies(chat) if study["id"] not in names]
    chat.data["runs"] = [run for run in chat.data["runs"] if run.get("study") not in names]


# ---- the report

def _pairs(ended):
    """The pairs that a report compares: every run with an earlier one that answers the same question, or else with the
    first one of a comparable kind."""
    pairs, bases = [], []
    for number, run in enumerate(ended):
        same = next((other for other in ended[:number] if _question(other) == _question(run)), None)
        if same:
            pairs.append((same["id"], run["id"]))
            continue
        form = _mining.resolve(run["algorithm"])["database"]
        kind = form if form in _ORDERED else "items"
        base = next((other for name, other in bases if name == kind), None)
        if base:
            pairs.append((base["id"], run["id"]))
        else:
            bases.append((kind, run))
    return pairs


def _words(chat, study, runs):
    """The last explanation of the language model about the study, with the outcome of the check of its numbers."""
    names = [study["id"], *(run["id"] for run in runs)]
    for message in reversed(chat.data["messages"]):
        if message["role"] == "assistant" and not message.get("toolCalls") and message.get("time", "") >= study.get(
                "ended", "~") and any(re.search(rf"\b{name}\b", message["content"]) for name in names):
            return message
    return None


def report(chat, study, top=10):
    """The report of a study as Markdown: question, data, runs, patterns, comparisons, limits and how to repeat it."""
    runs = [_runOf(chat, name) for name in study["runs"]]
    ended = [run for run in runs if run["status"] == "ok"]
    if study["status"] not in ("ended", "stopped") or not ended:
        raise MiningError("the study has no result yet")
    lines = [f"# {study['title']}", "", f"**Question.** {study['question']}", "",
             f"Made by PAMI Agent-AI, study {study['id']}, {_local(study['ended'])}. PAMI computed all numbers in the tables.", "",
             "## Data", ""]
    names = list(dict.fromkeys(run["dataset"] for run in runs))
    rows = []
    for name in names:
        dataset = chat.find("datasets", name)
        profile = dataset["profile"] if dataset else {}
        rows.append([name, dataset["name"] if dataset else "(removed)", profile.get("kind", "-"),
                     profile.get("transactions", "-"), profile.get("items", "-"), profile.get("averageLength", "-")])
    lines += [table(["Dataset", "File", "Kind", "Transactions", "Items", "Average length"], rows), "", "## Runs", "", table(
        ["Run", "Algorithm", "Patterns searched", "Dataset", "Parameters", "Result", "Seconds", "Memory (MB)", "Check"],
        [[run["id"], run["name"], run["family"], run["dataset"], ", ".join(f"{k} = {v}" for k, v in run["parameters"].items()),
          f"{run['patterns']} patterns" if run["status"] == "ok" else run["status"], run.get("runtime", "-"),
          run.get("peakMemoryMB", "-"), (run.get("check") or {}).get("status", "not checked")] for run in runs])]
    for run in runs:
        if run["reason"]:
            lines += ["", f"**{run['id']}.** {run['reason']}"]
    if any((run.get("check") or {}).get("status") == "failed" for run in ended):
        lines += ["", "**Attention:** the result of a run whose check is *failed* does not agree with the definition of the "
                  "patterns. Do not rely on it."]
    lines += ["", "## Patterns"]
    for run in ended:
        measures, _ = _mining.patterns(chat, run)
        _, rows = _mining.patterns(chat, run, sort=measures[0] if measures else None)
        lines += ["", f"### {run['id']}: {run['family']}", ""]
        lines += [f"The first {top} of {len(rows)}, by {measures[0]}:" if len(rows) > top else f"All {len(rows)}:", "", table(
            ["Pattern", *measures], [[", ".join(items), *map(_round, values)] for _, items, values in rows[:top]])] \
            if rows else ["No pattern satisfies the thresholds."]
    pairs = _pairs(ended)
    if pairs:
        lines += ["", "## Comparisons"]
    for one, other in pairs:
        lines += ["", f"### {one} and {other}", ""]
        try:
            lines.append(comparisonText(compare(chat, one, other, 5)))
        except MiningError as error:
            lines.append(f"Not compared: {error}")
    words = _words(chat, study, runs)
    if words:
        check = words.get("check") or {}
        # a heading of the model must not look like a part of the report
        text = re.sub(r"(?m)^#+\s*(.+)$", r"**\1**", words["content"])
        lines += ["", "## Explanation by the language model", "", f"*Written by {words.get('model') or 'a language model'}, "
                  "which can be wrong. " + (f"Check of its numbers: {check['text']}*" if check.get("text") else
                                            "Its numbers were not checked.*"), "", text]
    lines += ["", "## Limits", "", "- The patterns show that items occur together, not that one causes the other.",
              "- A frequent pattern can be due to chance; *Test significance* in the chat tests this for one run.",
              "- The times are of one run each on one computer, so that small differences mean little.", "",
              "## Repeat it", "", "```python"]
    for run in ended:
        lines += [_code(chat, run), ""]
    return "\n".join([*lines[:-1], "```", ""])


def _local(moment):
    """A time in the time zone of this computer."""
    try:
        return datetime.fromisoformat(moment).astimezone().strftime("%Y-%m-%d %H:%M %Z")
    except ValueError:
        return moment


def _code(chat, run):
    """A run as a Python program."""
    entry, dataset = _mining.resolve(run["algorithm"]), chat.find("datasets", run["dataset"])
    values = {name: _mining._number(value) for name, value in run["parameters"].items()}
    sep = run.get("separator") or (dataset or {}).get("profile", {}).get("separator") or "\t"
    files = {name: chat.find("datasets", values[name]) for name in _mining._FILES if name in values}
    with contextlib.suppress(_execute.ExecutionError):
        sep = _execute.separatorOf(entry, {name: chat.folder / item["file"] for name, item in files.items() if item}, sep)
    values.update({name: item["name"] for name, item in files.items() if item})
    values.update(_mining.outputFile(entry))
    ofMine = _execute.mineArguments(entry, values)
    known = {item["name"] for item in entry["parameters"]}
    given = {"iFile": dataset["name"] if dataset else run["dataset"], **{k: v for k, v in values.items() if k not in ofMine}}
    if "sep" in known and dataset:
        given["sep"] = sep
    module, name = run["algorithm"].rsplit(".", 1)

    def listed(arguments):
        return ", ".join(f"{key}={value!r}" for key, value in arguments.items())

    return (f"# {run['id']}\nfrom {module} import {name}\n\nminer = {name}({listed(given)})\nminer.mine({listed(ofMine)})\n"
            f"print(len(miner.getPatterns()))")


def export(chat, name, form):
    """The report of a study as ``(file name, bytes, content type)``."""
    from PAMI.chat._teaching import EXPORTS

    if form not in FORMATS:
        raise MiningError(f"the formats are {', '.join(FORMATS)}")
    study = find(chat, name)
    text = report(chat, study)
    with tempfile.TemporaryDirectory(dir=chat.folder) as folder:
        path = save(Path(folder) / f"file.{form}", text, title=study["title"])
        return re.sub(r"[^\w]+", "_", study["title"]).strip("_") + f".{form}", path.read_bytes(), EXPORTS[form]
