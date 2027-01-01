"""The record of a run: everything that is needed to repeat it, and to check that the repetition is the same.

:func:`record` is the content of ``record.json``. :func:`bundle` packs it with the patterns, a report to read and ``repeat.py``,
a program that checks the database by its SHA-256 checksum, runs the algorithm again and compares all patterns. The database
itself is not in the package, since it may be confidential; the report says which file is needed.
"""

import hashlib
import io
import json
import zipfile
from pathlib import Path

from PAMI.agent._state import sha256
from PAMI.chat import _mining

_REPEAT = '''"""Repeat {run} and compare the result: python repeat.py DATABASE{more}"""
import hashlib
import json
import sys
from pathlib import Path

from PAMI.agent import _execute
from PAMI.agent._registry import registry
from PAMI.chat._mining import asRead

record = json.loads(Path(__file__).with_name("record.json").read_text(encoding="utf-8"))
files = [record["database"], *record["otherFiles"].values()]
if len(sys.argv) != len(files) + 1:
    sys.exit("usage: python repeat.py " + " ".join(item["name"] for item in files))
for path, item in zip(sys.argv[1:], files):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != item["sha256"]:
        sys.exit(f"{{path}} is not the file of the run: its checksum differs from that of {{item['name']}}")
paths = [asRead(path, item, record["separator"], f"read{{number}}.txt") for number, (path, item) in enumerate(zip(sys.argv[1:], files))]
parameters = {{name: record["values"][name] for name in record["values"]}}
parameters.update(zip(record["otherFiles"], paths[1:]))
result = _execute.run(record["algorithm"], paths[0], parameters, "repeated.jsonl", record["separator"],
                      record["limits"]["seconds"], record["limits"]["memoryMB"])
if result["status"] != "ok":
    sys.exit(f"the run ended with {{result['status']}}: {{result.get('message')}}")
lines = sorted(json.dumps([row["items"], [round(value, 9) if isinstance(value, float) else value for value in row["values"]]])
               for row in map(json.loads, open("repeated.jsonl", encoding="utf-8")))
same = hashlib.sha256("\\n".join(lines).encode()).hexdigest() == record["result"]["patternsSha256"]
print(f"{{result['patterns']}} patterns;", "identical to the recorded result" if same else "DIFFERENT from the recorded result")
sys.exit(0 if same else 1)
'''


def _digest(path):
    """A checksum of the patterns and their values that does not depend on their order."""
    with open(path, encoding="utf-8") as file:
        lines = sorted(json.dumps([row["items"], [round(value, 9) if isinstance(value, float) else value
                                                  for value in row["values"]]]) for row in map(json.loads, file))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _file(chat, name, entry=None):
    dataset = chat.find("datasets", name)
    if dataset is None:
        raise _mining.MiningError(f"the dataset {name} of this run was removed, so that the run cannot be recorded")
    path, profile = chat.folder / dataset["file"], dataset["profile"]
    original = path.with_suffix(Path(dataset["name"]).suffix.lower())
    converted = original != path and original.suffix != "" and original.is_file() and not dataset.get("madeFrom")
    path = original if converted else path                             # the file that the user has
    found = {"id": name, "name": dataset["name"], "sha256": sha256(path), "bytes": path.stat().st_size, "kind": profile.get("kind"),
             "statistics": {key: profile[key] for key in ("transactions", "items", "averageLength", "density", "problems")
                            if key in profile}}
    if converted:
        found["convertedToText"] = True
    if entry is not None and _mining.databaseOf(chat, dataset, entry) != chat.folder / dataset["file"]:
        found["withoutTimestamps"] = True
    if dataset.get("madeFrom"):
        found["madeFrom"] = dataset["madeFrom"]
    return found


def record(chat, run):
    """What ``record.json`` holds."""
    if run["status"] != "ok":
        raise _mining.MiningError(f"{run['id']} has no result yet")
    entry = _mining.resolve(run["algorithm"])
    values = {name: _mining._number(value) for name, value in run["parameters"].items()}
    others = {name: _file(chat, values.pop(name)) for name in _mining._FILES if name in values}
    asked = [message.get("shown") or "" for message in chat.data["messages"][:run["position"]] if message["role"] == "user"]
    model = (chat.data.get("model") or {}).get("model")
    return {
        "format": 1, "run": run["id"], "request": asked[-1] if asked else None, "conditions": run.get("request") or [],
        "algorithm": run["algorithm"], "family": entry["family"], "values": values, "advice": run.get("advice") or {},
        "reason": run["reason"], "languageModel": model, "database": _file(chat, run["dataset"], entry), "otherFiles": others,
        "separator": run["separator"], "limits": {"seconds": run["seconds"], "memoryMB": run["memoryMB"]},
        "log": [{"time": run[key], "event": event} for key, event in (
            ("added", "proposed"), ("started", "approved and started"), ("ended", "ended")) if run.get(key)],
        "result": {"patterns": run["patterns"], "runtimeSeconds": run.get("runtime"), "peakMemoryMB": run.get("peakMemoryMB"),
                   "patternsSha256": _digest(chat.folder / f"{run['id']}.jsonl")},
        "check": run.get("check"), "fulfilled": run.get("fulfilled"), "significance": run.get("significance"),
        "stability": run.get("stability"),
        "environment": run.get("environment") or {"note": "the run was made by an earlier version, which did not record it"},
    }


def limits(found):
    """What the result does not show, derived from what was done and not written by a language model."""
    lines, status = [], (found["check"] or {}).get("status")
    if status != "validated":
        lines.append("The patterns were not fully checked against their definition." if status != "failed" else
                     "The patterns do NOT agree with their definition; do not rely on them.")
    if any(row["status"] in ("other value", "not expressed") for row in found["conditions"]):
        lines.append("The run does not keep every condition of the request; see the conditions above.")
    usual = [name for name, item in found["advice"].items() if item["source"] == "convention"]
    if usual:
        lines.append(f"{', '.join(usual)} has a usual value to begin with, which was not derived from the data.")
    if not found["significance"]:
        lines.append("It was not tested whether the items occur together more often than by chance.")
    if not found["stability"]:
        lines.append("It was not tested whether the patterns hold in all parts of the data.")
    elif found["stability"]["stable"] < found["stability"]["tested"]:
        lines.append(f"{found['stability']['tested'] - found['stability']['stable']} of {found['stability']['tested']} patterns do not hold "
                     f"in both parts of the data, by more than chance explains ({found['stability']['split']}).")
    refused = [step["step"] for step in found["database"].get("madeFrom", {}).get("steps", []) if not step["approved"]]
    if refused:
        lines.append(f"These steps of the preparation were refused: {', '.join(refused)}.")
    lines.append("A pattern shows that items occur together in these data. It does not show that one causes the other, or that it "
                 "will hold in other data.")
    return lines


def _text(found):
    result, check = found["result"], found["check"] or {}
    lines = [f"# {found['run']}: {found['algorithm'].rsplit('.', 1)[-1]}", ""]
    if found["request"]:
        lines += [f"Request: {found['request']}", ""]
    lines += ["## Plan", "", f"- Algorithm: `{found['algorithm']}`", *(
        f"- {name} = {value}" + (f" (advised from {found['advice'][name]['source']}: {found['advice'][name]['reason']})"
                                 if name in found["advice"] and found["advice"][name]["value"] == value else "")
        for name, value in found["values"].items()), *(f"- {name}: `{item['name']}`" for name, item in found["otherFiles"].items())]
    if found["reason"]:
        lines.append(f"- Reason: {found['reason']}")
    if found["conditions"]:
        from PAMI.chat import _request

        lines += ["", "## Conditions of the user", "", *(f"- {line}" for line in _request.text(found["conditions"]))]
    lines += ["", "## Result", "", f"- {result['patterns']} patterns in {result['runtimeSeconds']} s, peak memory "
              f"{result['peakMemoryMB']} MB", f"- Check against the definition: {check.get('status', 'not checked')}"
              + (f" ({check['note']})" if check.get("note") else "")]
    if found["fulfilled"]:
        lines.append(f"- {found['fulfilled']['kept']} of {found['fulfilled']['of']} patterns satisfy the user's conditions on the result")
    if found["significance"]:
        lines.append(f"- {found['significance']['significant']} of {found['significance']['tested']} tested patterns are significant "
                     f"at {found['significance']['alpha']}")
    lines += ["", "## Limits of this result", "", *(f"- {line}" for line in limits(found))]
    files = [found["database"], *found["otherFiles"].values()]
    return "\n".join([*lines, "", "## Repeat it", "", "Put these files, which are not in this package, beside `repeat.py`:", "",
                      *(f"- `{item['name']}` ({item['bytes']} bytes, SHA-256 `{item['sha256']}`)" for item in files), "",
                      "```", "python repeat.py " + " ".join(f'"{item["name"]}"' for item in files), "```", "",
                      "`record.json` holds the versions, the machine, the times and all values.", ""])


def bundle(chat, run):
    """``(file name, bytes)`` of a zip file with ``record.json``, ``report.md``, ``repeat.py`` and ``patterns.csv``."""
    found = record(chat, run)
    names, rows = _mining.patterns(chat, run)
    more = "".join(f" {name}" for name in found["otherFiles"])
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("record.json", json.dumps(found, indent=1, ensure_ascii=False))
        archive.writestr("report.md", _text(found))
        archive.writestr("repeat.py", _REPEAT.format(run=run["id"], more=more))
        archive.writestr("patterns.csv", _mining.export(names, rows, "csv"))
    return f"{run['name']}_{run['id']}_record.zip", output.getvalue()

