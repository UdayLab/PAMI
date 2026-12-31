"""From a request to a specification that the library can run: what a language model is told, and what is checked.

A specification may satisfy its schema and still fit no algorithm, for example if a threshold of one family is given
to another. :func:`menu` therefore tells the model, for every family, its full definition and the thresholds of each
output, and :func:`understand` checks the answer against the registry. The problems are returned to the model, at most
``CORRECTIONS`` times. The checks never change an answer themselves, and an answer that still has a problem is
passed on, so that the experiment stops with the reason, as it does for a specification of the user.

The registry cannot tell whether the model chose the patterns that the user meant. :func:`reread` therefore lets the
model compare the request with the definition of its choice and with those of the patterns most easily confused with
it. If the two readings differ, a third one without the earlier answers decides; if all differ, :class:`Ambiguous`
names the readings, and the user decides. Agreement of a model with itself is no proof: the user still sees, before
the run, how the request was understood.
"""

import json
import re
from fractions import Fraction

from PAMI._families import FAMILIES
from PAMI.agent import _conditions, _execute
from PAMI.agent._registry import compatible, registry

CORRECTIONS = 2
#: Between a request and what the user corrects after reading how it was understood (:mod:`PAMI.agent._intent`).
CORRECTION = "\n\nThe user has read how this request was understood and corrects it. The correction prevails: "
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


def definition(family):
    """The definition of a family without markup and without the remark on its variants."""
    return re.sub(r":\w+:`([^`]*)`|\*", lambda match: match[1] or "", FAMILIES[family][2]).split(" The variants ")[0]


def menu(backends=("cpu",)):
    """For every family that can be mined: its definition, the kind of its database, and the thresholds of each
    output. The text depends on the library alone, so that a model can keep it in its cache."""
    entries = registry()
    found = {}
    for family, output in sorted({(entry["family"], entry["output"]) for entry in entries.values()}):
        candidates = compatible(family, output, backends, entries)
        if candidates:
            item = found.setdefault(family, {"definition": definition(family), "database": candidates[0]["database"],
                                             "thresholds": {}})
            item["thresholds"][output] = sorted({name for entry in candidates for name in entry["thresholds"]})
    return found


def thresholdsOf(family, output, backends=("cpu",)):
    """The thresholds that an output of a family needs, or an empty set if there is no such output."""
    return {name for entry in compatible(family, output, backends, registry()) for name in entry["thresholds"]}


PLACES = ('A number of items per group belongs to "minLength" or "maxLength" of "conditions", a number of groups to show to '
          '"top", items that a group must or must not have to "items", and how often, how much or how far apart to the thresholds '
          "of a family that has them.")


def reallyMissing(answer, stated, backends=("cpu",)):
    """The values that the user has to give: those that the model calls missing, without the ones that are stated, those that
    the output of the family does not have, and optional ones, without which an algorithm can run."""
    missing = [name for name in answer.get("missing") or [] if name not in stated]
    needs = [set(entry["thresholds"]) for entry in compatible(answer["family"], answer["output"], backends, registry())]
    if any(need <= set(stated) for need in needs):
        return []
    return [name for name in missing if any(name in need for need in needs)] if needs else missing


def familiesWith(names, family, output, backends=("cpu",)):
    """The families on the kind of database of ``family`` whose thresholds are exactly ``names``."""
    return sorted({entry["family"] for entry in registry().values() if set(entry["thresholds"]) == set(names)
                   and FAMILIES[entry["family"]][1] == FAMILIES[family][1] and entry["family"] != family
                   and compatible(entry["family"], output, backends, registry())})


def _values(text):
    """The numbers of a text as they may appear in a specification: 5% is 5 and 0.05."""
    values = set()
    for match in _NUMBER.finditer(text):
        value = float(re.sub(r"[,_']", "", match[0]))
        values |= {value, round(value / 100, 12)}
    return values


_PERCENT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:%|per\s?cent\b)", re.I)


def asStated(parameters, request, transactions):
    """The thresholds with the percentage of the user in minSup, if the model has multiplied it by the number of
    transactions: 30 for "15 percent" of 200 transactions is 0.15 again. The report then shows what the user has said, and
    a rounded product, such as 30 for 15 percent of 201 transactions, lets no pattern below the percentage through."""
    count = parameters.get("minSup")
    if type(count) is not int or not transactions or count in _values(request):
        return parameters
    shares = {Fraction(stated) / 100 for stated in _PERCENT.findall(request)}
    fitting = [share for share in shares if 0 < share < 1 and abs(share * transactions - count) < 1]
    return dict(parameters, minSup=float(fitting[0])) if len(fitting) == 1 else parameters


def number(value):
    """A number that a model has written as a text, such as "2" or "5%", as a number; every other value as it is."""
    match = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*(%?)\s*", value) if isinstance(value, str) else None
    if not match:
        return value
    return float(match[1]) / 100 if match[2] else float(match[1]) if "." in match[1] else int(match[1])


def isEmpty(value):
    """Whether a value says that there is none, also as a text."""
    return value is None or isinstance(value, str) and value.strip().lower() in ("", "null", "none", "no")


def problems(spec, backends=("cpu",)):
    """Why no algorithm can run ``spec``: an output that the family does not have, thresholds that no algorithm
    accepts, and required thresholds that are neither given nor listed in ``missing``."""
    family, output, given = spec["family"], spec["output"], spec["parameters"]
    entries = registry()
    candidates = compatible(family, output, backends, entries)
    if not candidates:
        outputs = sorted({entry["output"] for entry in entries.values()
                          if compatible(family, entry["output"], backends, entries)})
        return [f"{family} has no output {output}; its outputs are {', '.join(outputs) or 'none'}" + (
            '. To show only the strongest, use the output all and "top" of "conditions"' if output == "topk" else "")]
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
    if output == "topk" and unknown:                     # the strongest of the patterns that satisfy a threshold
        return [f"the output topk has no {', '.join(unknown)}. To show the strongest of the patterns that satisfy a "
                'threshold, use the output all and "top" of "conditions"']
    found = [f"{family} has no threshold {name}; for the output {output} it needs {needed}. Use the right name, or "
             "the family whose definition has this condition" for name in unknown]
    fitting = familiesWith(given, family, output, backends) if unknown else []
    if fitting:
        found[-1] += f". With exactly the thresholds {', '.join(given)}, there is {' and '.join(fitting)}"
    return found + [f"{family} needs {name}: give it if the user states it, otherwise list it in missing"
                    for name in absent]


class Ambiguous(ValueError):
    """The model read the request in different ways, and the user has to choose."""


def meaning(family, output, parameters, conditions=None):
    """A specification in words."""
    values = ", ".join(f"{name} = {value}" for name, value in sorted(parameters.items())) or "no threshold given"
    return f"{family}, output {output} ({OUTPUTS.get(output, output)}), with {values}: {definition(family)}" + (
        f" Of these patterns, only the following are shown: {_conditions.describe(conditions)}" if conditions else "")


def _reading(spec):
    """What decides on the patterns of a specification: two readings are equal if these are equal."""
    values = {name: round(float(value), 12) if isinstance(value, (int, float)) else str(value)
              for name, value in spec["parameters"].items()}
    conditions = json.dumps(spec.get("conditions") or {}, sort_keys=True, default=str)
    return spec["family"], spec["output"], tuple(sorted(values.items())), conditions


def alternatives(spec, backends=("cpu",)):
    """The other outputs of the family, and the families on the same kind of database that need as many or one more or
    fewer thresholds and share one with it: those that a request is most easily confused with."""
    families = menu(backends)
    own = families.get(spec["family"])
    if not own:
        return []
    needs = set(own["thresholds"].get(spec["output"], []))
    found = [f"output {output}: {OUTPUTS[output]}" for output in own["thresholds"]
             if output != spec["output"] and output in OUTPUTS]
    for family, item in families.items():
        other = set(item["thresholds"].get("all", []))
        if family != spec["family"] and item["database"] == own["database"] and other & needs \
                and abs(len(other) - len(needs)) <= 1:
            found.append(f"{family} (needs {', '.join(sorted(other))}): " + item["definition"])
    return found


def reread(ask, answer, read, backends=("cpu",), record=None):
    """The answer after a second look, or a third one if the second differs from the first.

    Raises
    ------
    Ambiguous
        If the three readings are all different.
    """
    def later(messages):
        """The answer and its specification, or None if the model gives none that can be run."""
        try:
            value = ask(messages)
            spec = read(value)
            return None if value.get("previous") or problems(spec, backends) else (value, spec)
        except Exception:                                # noqa: BLE001 - the reading before it is kept
            return None

    try:
        first = read(answer)
    except ValueError:
        return answer
    if answer.get("previous") or problems(first, backends):
        return answer                                    # it cannot be run, and the reason is reported
    compare = ("The specification means:\n" + meaning(first["family"], first["output"], first["parameters"],
                                                      first.get("conditions"))
               + "\nPatterns that are easily confused with it:\n- " + "\n- ".join(alternatives(first, backends))
               + "\nCompare every condition of the request, one by one, with these definitions. Answer with the JSON "
               "object of the specification that fits all conditions: the same one if it is right.")
    second = later([{"role": "assistant", "content": json.dumps(answer)}, {"role": "user", "content": compare}])
    if second is None or _reading(second[1]) == _reading(first):
        return answer
    readings = [meaning(spec["family"], spec["output"], spec["parameters"], spec.get("conditions")) for spec in (first, second[1])]
    choose = ("Two readings of the request were proposed:\n" + "\n".join(f"{number}. {text}" for number, text in
              enumerate(sorted(readings), 1)) + "\nWhich one fits every condition of the request? Answer with the JSON "
              "object of the specification.")
    third = later(choose)                                # a new conversation, without the earlier answers
    chosen = next((value for value, spec in ((answer, first), second) if third
                   and _reading(spec) == _reading(third[1])), None)
    if record:
        record(readings, chosen)
    if chosen is None:
        raise Ambiguous("the request can be read in more than one way: " + "; or: ".join(readings))
    return chosen


def unstated(spec, request):
    """The thresholds whose value is not a number of the request, unless the request has a number in words, such as
    "half". It is a question to the model and not an error, since the request may be in another language."""
    if _WORDS.search(request):
        return []
    stated = _values(request)
    return [f"the request has no number {value} for {name}; if the user did not state it in words either, leave it out "
            "and list it in missing" for name, value in spec["parameters"].items()
            if isinstance(value, (int, float)) and not isinstance(value, bool) and round(float(value), 12) not in stated]


def unused(spec, request):
    """The numbers of the request that the specification does not hold. This, too, is a question to the model, since a number
    may belong to a remark; 0 and 1 are left out."""
    _, corrected, later = request.partition(CORRECTION)
    if corrected and _NUMBER.search(later):              # its numbers may replace those of the request
        request = later
    held = " ".join(str(value) for part in (spec["parameters"], spec.get("conditions") or {}, spec.get("goal") or {},
                                            {"alpha": spec.get("alpha")}) for value in part.values())
    known = {float(number) for number in re.findall(r"\d+(?:\.\d+)?(?:e-?\d+)?", held)}
    known |= {round(value * 100, 10) for value in known} | {round(value / 100, 12) for value in known}
    found = []
    for match in _NUMBER.finditer(request):
        value = float(re.sub(r"[,_']", "", match[0]))
        if value not in (0, 1) and value not in known and round(1 - value / 100, 12) not in known and match[0] not in found:
            found.append(match[0])
    return found


def doubtOf(unsupported):
    """The question to a model that has named a part of the request which no field can express."""
    return (f'"unsupported" is {unsupported!r}. Does this part leave out some of the transactions of the file, or ask for a '
            "second, different mining task? Only then repeat it. If it defines a pattern or a measure, says what is counted "
            "or from when to when, names the columns, or is expressed by the family, a threshold or a condition, set "
            '"unsupported" to null')


def understand(ask, request, read, backends=("cpu",), record=None, unfit=None):
    """The specification of ``request``, corrected by the model where it cannot be run.

    Parameters
    ----------
    ask : collections.abc.Callable
        ``ask(messages) -> dict``: the answer of the model, which satisfies the schema, to the request and further
        messages, or to the request and a text that is added to it.
    request : str
        The request of the user, with the thresholds that the user gave apart from it.
    read : collections.abc.Callable
        ``read(answer) -> dict``: the answer with its thresholds as a dict; it may raise ValueError.
    record : collections.abc.Callable or None
        ``record(problems, answer)`` is called for every correction.
    unfit : collections.abc.Callable or None
        ``unfit(spec) -> list of str``: why the specification does not fit the database.
    """
    answer, messages, asked, doubted = ask([]), [], False, False
    for _ in range(CORRECTIONS):
        if answer.get("previous"):                       # it states only what changes, so that it is not complete
            break
        try:
            spec = read(answer)
            found = problems(spec, backends)
            if not found and unfit:
                found = unfit(spec)
            if not asked:
                doubts = unstated(spec, request)
                asked = bool(doubts)
                found = found + doubts
                left = unused(spec, request)
                if left and not answer.get("unsupported"):
                    asked, found = True, [*found, f"the request has the number{'s' * (len(left) > 1)} {', '.join(left)}, "
                                          "which the specification does not use: is it a threshold or a condition, and does "
                                          "the family have it? " + PLACES + " If it belongs to a remark, leave the "
                                          "specification as it is"]
            if not doubted and not isEmpty(answer.get("unsupported")):
                doubted, found = True, [*found, doubtOf(answer["unsupported"])]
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
