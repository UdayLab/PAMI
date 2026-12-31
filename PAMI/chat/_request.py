"""What the user has asked for, as fields that software can check: the limits, the kind of result, and the proposed run.

The step before an answer (:mod:`PAMI.chat._intent`) reads the kind of a message. For a message on data, :func:`read` also lets
the model list the *conditions* in the words of the user. Software keeps a condition only if the quoted words are in the
message and the number in them is the value. :func:`compare` then sets the conditions against a proposed run, before the user
approves it: each is ``expressed``, has an ``other value``, applies to the ``result`` afterwards, or is ``not expressed``.
:func:`fulfilled` counts, after the run, the patterns that satisfy the conditions on the result.
"""

import json
import re

from PAMI import constraints
from PAMI.agent import _conditions
from PAMI.agent._intent import _holds, isQuoted

OUTPUTS = ("all", "closed", "maximal", "topk")
ON_RESULT = ("minLength", "maxLength", "top", "items")
_KINDS = ("countOrFraction", "proportion", "duration", "positive", "range")
THRESHOLDS = ("k", *(name for name, rule in constraints.RULES.items() if rule.kind in _KINDS))
_WORDS = {"closed": r"closed|without repetition|no redundan\w+|飽和|閉", "maximal": r"maximal|largest (groups|sets|patterns)|極大",
          "topk": r"\btop\b|\bbest \d+|\d+ (strongest|best|most)|上位"}
_WITHOUT = re.compile(r"\b(without|except|excluding|exclude|no|not|never|ignore|leave out)\b|なし|除", re.I)
_READ = """List the conditions that the user states for a pattern-mining task. Do not solve the task, and add nothing that the user \
has not said. Reply with JSON only:
{"conditions": [{"quote": "...", "name": "...", "value": ...}], "output": null}
quote: the exact words of the message that state the condition, with the number.
name: one of %s; or minLength / maxLength for the number of items of a pattern, top for how many patterns to show, items for names \
that the patterns must contain (write a minus sign before a name that they must not contain, such as \
{"quote": "without beer", "name": "items", "value": "-beer"}).
value: the number, a percentage as a proportion with a decimal point (5%% is 0.05); for items, the names separated by commas.
output: "closed", "maximal" or "topk" if the user asks for such patterns, otherwise null.
MESSAGE
%s"""


def _same(first, second):
    return abs(float(first) - float(second)) <= 1e-9 * max(1, abs(float(second)))


def _isNumber(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def read(ask, text):
    """``{"conditions": [{"quote", "name", "value"}], "output"}`` of a message; only what software finds in the message."""
    from PAMI.chat._intent import _object

    found = _object(ask(_READ % (", ".join(THRESHOLDS), text)))
    kept, names = [], set()
    for row in found.get("conditions") or [] if isinstance(found.get("conditions"), list) else []:
        if not isinstance(row, dict) or not isinstance(row.get("quote"), str) or not isQuoted(row["quote"], text):
            continue
        name, value = row.get("name"), row.get("value")
        if isinstance(name, str) and name.startswith("-"):             # {"name": "-fish"}
            name, value = "items", name
        if name in names or name not in THRESHOLDS + ON_RESULT:
            continue
        if name == "items":
            terms = [term.strip(" -") for term in str(value or "").split(",") if term.strip(" -")]
            if not terms or not all(isQuoted(term, text) for term in terms):
                continue
            if _WITHOUT.search(row["quote"]) and "-" not in str(value):   # the wrong way round it would demand the item
                if len(terms) > 1 and re.search(r"\b(with|contain\w*|include\w*)\b", row["quote"], re.I):
                    continue                                           # which of them are unwanted is not certain
                value = ", ".join("-" + term for term in terms)
        elif not _isNumber(value) or not _holds(value, row["quote"]) or name in ON_RESULT and (value != int(value) or value < 1):
            continue
        elif name in ON_RESULT:
            value = int(value)
        names.add(name)
        kept.append({"quote": " ".join(row["quote"].split())[:200], "name": name, "value": value})
    output = found.get("output")
    if output not in _WORDS or not re.search(_WORDS[output], text, re.I):
        output = None
    try:
        _conditions.normalize({row["name"]: row["value"] for row in kept if row["name"] in ON_RESULT})
    except ValueError:                                                 # they contradict each other: nothing to select by
        kept = [row for row in kept if row["name"] not in ON_RESULT]
    return {"conditions": kept, "output": output}


def merged(before, new):
    """The conditions that hold after a new message. Those of an earlier message hold until a run was proposed for them, so
    that the answer "yes, do that" to a question does not lose them; a new value replaces an old one."""
    if before and not before.get("used"):
        names = {row["name"] for row in new["conditions"]}
        new = {"conditions": [row for row in before["conditions"] if row["name"] not in names] + new["conditions"],
               "output": new["output"] or before["output"]}
    return new if new["conditions"] or new["output"] else None


def compare(stated, entry, parameters, transactions=None):
    """The conditions of the user beside a run: ``[{"quote", "name", "value", "status", "used"}]``."""
    rows = []
    known = {item["name"] for item in entry["parameters"] + entry.get("mineParameters", [])}
    for row in (stated or {}).get("conditions", ()):
        name, value, used = row["name"], row["value"], parameters.get(row["name"])
        if name == "top" and "k" in known and _isNumber(parameters.get("k")):
            name, used = "k", parameters["k"]
        if used is None:
            status = "result" if name in ON_RESULT else "not expressed"
        else:
            share = transactions and name in constraints.RULES and constraints.RULES[name].kind == "countOrFraction"
            equal = _isNumber(used) and _isNumber(value) and (_same(used, value) or (
                # a share of the transactions and the count that it stands for are the same condition
                share and isinstance(value, float) and 0 < value < 1 and isinstance(used, int)
                and abs(used - value * transactions) < 1) or (
                share and isinstance(used, float) and 0 < used < 1 and value >= 1 and abs(used * transactions - value) < 1))
            status = "expressed" if equal else "other value"
        rows.append(dict(row, status=status, used=used))
    output = (stated or {}).get("output")
    if output:
        rows.append({"quote": output, "name": "output", "value": output, "used": entry["output"],
                     "status": "expressed" if entry["output"] == output else "not expressed"})
    return rows


def wrong(rows):
    """The conditions that the run does not keep, in words, for the model or the user."""
    return [f"the user said \"{row['quote']}\" ({row['name']} = {row['value']}), but the run has "
            + (f"{row['name']} = {row['used']}" if row["used"] is not None else f"no {row['name']}")
            for row in rows if row["status"] in ("other value", "not expressed")]


def text(rows):
    """One line for every condition, for the card of a run."""
    said = {"expressed": "yes", "result": "applied to the patterns after the run", "not expressed": "NOT in this run"}
    return [f"\"{row['quote']}\": " + (said.get(row["status"]) or f"DIFFERENT: {row['name']} = {row['used']}") for row in rows]


def fulfilled(rows, entry, patterns, target, database, sep):
    """How many patterns of a run satisfy the conditions on the result, or None if there are none."""
    wanted = _conditions.normalize({row["name"]: row["value"] for row in rows if row["status"] == "result"})
    if not wanted:
        return None
    found = _conditions.select(patterns, target, wanted, entry, database, sep)
    return {"conditions": json.loads(json.dumps(wanted)), "kept": found["kept"], "of": found["of"]}

