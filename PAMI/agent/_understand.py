"""From a request to a specification that the library can run: what a language model is told, and what is checked.

A specification may satisfy its schema and still fit no algorithm, for example if a threshold of one family is given
to another. :func:`menu` therefore tells the model, for every family, its full definition and the thresholds of each
output, and :func:`understand` checks the answer against the registry. The problems are returned to the model, at most
``CORRECTIONS`` times. The checks never change an answer themselves, and an answer that still has a problem is
passed on, so that the experiment stops with the reason, as it does for a specification of the user.

The checks use only the registry and the request. They cannot tell whether the model chose the family that the user
meant; this remains the decision of the user, who sees the definition before the run.
"""

import json
import re

from PAMI._families import FAMILIES
from PAMI.agent import _execute
from PAMI.agent._registry import compatible, registry

CORRECTIONS = 2
OUTPUTS = {
    "all": "every pattern that satisfies the thresholds",
    "closed": "only patterns without a larger pattern of the same support: nothing is lost, since every other "
              "pattern and its support follow from them",
    "maximal": "only patterns without a larger pattern in the result, whatever its support: the largest ones",
    "topk": "the k best patterns",
}
_NUMBER = re.compile(r"(?<![\w.])\d[\d,_']*(?:\.\d+)?(?![\w]*\d)")
# a number in words; the numbers up to nine are left out, since "one" and "two" are seldom a threshold
_WORDS = re.compile(r"\b(half|halves|thirds?|quarters?|fifths?|tenths?|ten|eleven|twelve|dozens?|\w+teen|(twen|thir|for|fif|six|"
                    r"seven|eigh|nine)ty|hundreds?|thousands?|millions?|percent|all|most|every|always)\b", re.I)


def menu(backends=("cpu",)):
    """For every family that can be mined: its definition, the kind of its database, and the thresholds of each
    output. The text depends on the library alone, so that a model can keep it in its cache."""
    entries = registry()
    found = {}
    for family, output in sorted({(entry["family"], entry["output"]) for entry in entries.values()}):
        candidates = compatible(family, output, backends, entries)
        if candidates:
            item = found.setdefault(family, {"definition": FAMILIES[family][2], "database": candidates[0]["database"],
                                             "thresholds": {}})
            item["thresholds"][output] = sorted({name for entry in candidates for name in entry["thresholds"]})
    return found


def _values(text):
    """The numbers of a text as they may appear in a specification: 5% is 5 and 0.05."""
    values = set()
    for match in _NUMBER.finditer(text):
        value = float(re.sub(r"[,_']", "", match[0]))
        values |= {value, round(value / 100, 12)}
    return values


def problems(spec, backends=("cpu",)):
    """Why no algorithm can run ``spec``: an output that the family does not have, thresholds that no algorithm
    accepts, and required thresholds that are neither given nor listed in ``missing``."""
    family, output, given = spec["family"], spec["output"], spec["parameters"]
    entries = registry()
    candidates = compatible(family, output, backends, entries)
    if not candidates:
        outputs = sorted({entry["output"] for entry in entries.values()
                          if compatible(family, entry["output"], backends, entries)})
        return [f"{family} has no output {output}; its outputs are {', '.join(outputs) or 'none'}"]
    best = None
    for entry in candidates:
        named = _execute.canonicalParameters(entry, given)
        accepted = {parameter["name"] for parameter in entry["parameters"] + entry.get("mineParameters", [])}
        unknown = sorted(set(named) - accepted)
        absent = [name for name in entry["thresholds"] if name not in named and name not in spec.get("missing", [])
                  and not (spec.get("goal") and name in ("minSup", "minPS", "minUtil", "k"))]
        if best is None or len(unknown) + len(absent) < len(best[0]) + len(best[1]):
            best = unknown, absent, entry
    unknown, absent, entry = best
    needed = ", ".join(entry["thresholds"])
    found = [f"{family} has no threshold {name}; for the output {output} it needs {needed}. Use the right name, or "
             "the family whose definition has this condition" for name in unknown]
    return found + [f"{family} needs {name}: give it if the user states it, otherwise list it in missing"
                    for name in absent]


def unstated(spec, request):
    """The thresholds whose value is not a number of the request, unless the request has a number in words, such as
    "half". It is a question to the model and not an error, since the request may be in another language."""
    if _WORDS.search(request):
        return []
    stated = _values(request)
    return [f"the request has no number {value} for {name}; if the user did not state it in words either, leave it out "
            "and list it in missing" for name, value in spec["parameters"].items()
            if isinstance(value, (int, float)) and not isinstance(value, bool) and round(float(value), 12) not in stated]


def understand(ask, request, read, backends=("cpu",), record=None):
    """The specification of ``request``, corrected by the model where it cannot be run.

    Parameters
    ----------
    ask : collections.abc.Callable
        ``ask(messages) -> dict``: the answer of the model to further messages, which satisfies the schema.
    request : str
        The request of the user, with the thresholds that the user gave apart from it.
    read : collections.abc.Callable
        ``read(answer) -> dict``: the answer with its thresholds as a dict; it may raise ValueError.
    record : collections.abc.Callable or None
        ``record(problems, answer)`` is called for every correction.
    """
    answer, messages, asked = ask([]), [], False
    for _ in range(CORRECTIONS):
        if answer.get("previous"):                       # it states only what changes, so that it is not complete
            break
        try:
            spec = read(answer)
            found = problems(spec, backends)
            if not asked:
                doubts = unstated(spec, request)
                asked = bool(doubts)
                found = found + doubts
        except ValueError as error:
            found = [str(error)]
        if not found:
            break
        messages += [{"role": "assistant", "content": json.dumps(answer)},
                     {"role": "user", "content": "Check this specification: " + "; ".join(found[:6]) + ". Read the "
                      "request again and answer with the complete corrected JSON object only."}]
        try:
            answer = ask(messages)
        except Exception as error:                       # noqa: BLE001 - the answer before it is kept and judged
            if record:
                record(found, {"error": str(error)})
            break
        if record:
            record(found, answer)
    return answer
