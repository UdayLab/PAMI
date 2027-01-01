"""What the user means: the record of a request, its reading in everyday words, and the user's confirmation.

A certificate proves that a result fits its specification, and not that the specification fits the user. This module
closes the gap as far as it can be closed, in three steps:

1. **The intent record** (:func:`record`) lists the conditions of the request in the user's own words, each with the place
   of the specification that expresses it. A language model proposes the pairs, and software checks them: the quoted words
   must be in the request, a number in them must be the value of the place, and nothing may be left over on either side,
   neither a condition of the request without a place nor a part of the specification without words of the user.
2. **The nearest other meanings** (:func:`neighbours`, :func:`examples`): patterns of the user's own database that are in
   the answer, or missing from it, only because of how the request was read. They are computed and not written by a model.
3. **The confirmation** (:func:`summary`): before anything is mined for good, the user reads in everyday words what will be
   searched for, and agrees or says what is different. A correction is read together with the request.
"""

import re

from PAMI.agent import _conditions, _deliberate, _understand

#: Stands between a request and a correction of the user.
CORRECTION = _understand.CORRECTION
CORRECTIONS = 2


# ---- 1. the intent record

def _plainText(text):
    return " ".join(re.sub(r"[^\w.%]+", " ", str(text).lower()).split())


def isQuoted(quote, request):
    """Whether the words are in the request, apart from case, spaces and punctuation."""
    quote = _plainText(quote).strip(". ")
    return bool(quote) and quote in _plainText(request)


def _holds(value, text):
    """Whether a number of ``text`` is ``value``, also as a percentage."""
    stated = _understand._values(text)
    return any(round(float(one), 12) in stated for one in (value, value * 100, value / 100))


def _isNumber(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def record(spec, rows, request):
    """The conditions of the request and the parts of the specification, matched and checked.

    Parameters
    ----------
    spec : dict
        The specification.
    rows : list of dict or None
        ``{"quote", "place"}`` as a model proposes them (:func:`PAMI.agent._deliberate.traceRows`).
    request : str
        The request of the user.

    Returns
    -------
    list of dict
        ``{"quote", "place", "value", "status"}``. The status is ``expressed``, ``remark`` (the words limit nothing),
        ``not expressed`` (a condition or number without a place), ``other value`` (the quoted number is not that of the
        place), or ``not stated`` (a part of the specification for which the request has no words).
    """
    held, found, covered = _deliberate.fields(spec), [], set()
    for row in rows or []:
        quote, place = row["quote"], row["place"]
        if not isQuoted(quote, request):
            continue                                     # words that the user has not written prove nothing
        value = held.get(place)
        if place == "remark":
            status = "remark"
        elif place not in held:
            status = "not expressed"
        elif _isNumber(value) and _understand._values(quote) and not _holds(value, quote):
            status = "other value"
        else:
            status = "expressed"
            covered.add(place)
        one = {"quote": quote, "place": place if place in held else None, "value": value, "status": status}
        if one not in found:
            found.append(one)
    for place, value in held.items():
        if place in covered or place == "family" or place == "output" and value == "all":
            continue
        # a number that the request holds needs no model to find it
        quote = next((part.strip() for part in re.split(r"(?<=[.;?!])\s+|\n", request)
                      if _isNumber(value) and _holds(value, part)), None)
        found.append({"quote": quote, "place": place, "value": value, "status": "expressed" if quote else "not stated"})
    known = " ".join(row["quote"] or "" for row in found if row["status"] == "not expressed")
    found += [{"quote": number, "place": None, "value": None, "status": "not expressed"}
              for number in _understand.unused(spec, request) if number not in known]
    return found


def additions(spec, rows, request):
    """The conditions on the shown patterns for which the request has no words, such as ``condition minLength = 2``; empty
    if no model has matched them, since software alone cannot tell this."""
    if not rows:
        return []
    return [f"{row['place']} = {row['value']}" for row in record(spec, rows, request)
            if row["status"] == "not stated" and row["place"].startswith("condition ")]


def recordText(found, bullet="  - "):
    """An intent record as lines of text."""
    lines = []
    for row in found:
        where = f"{row['place']} = {row['value']}" if row["place"] else None
        lines.append(bullet + {
            "expressed": f"\"{row['quote']}\": {where}",
            "remark": f"\"{row['quote']}\": a remark that limits nothing",
            "not expressed": f"\"{row['quote']}\": NOT EXPRESSED by the specification",
            "other value": f"\"{row['quote']}\": OTHER VALUE, {where}",
            "not stated": f"NOT STATED in the request: {where}"}[row["status"]])
    return lines


# ---- 3. everyday words

def _count(value, unit="lines"):
    return f"{value * 100:g}% of the {unit}" if isinstance(value, float) and 0 < value <= 1 else f"{value:.12g} {unit}" \
        if isinstance(value, float) else f"{value} {unit}"


def _share(value):
    return f"{value * 100:g}%" if _isNumber(value) else str(value)


def _limits(spec):
    """The thresholds of the best-known families in everyday words, or None for another family."""
    family, given = spec["family"], spec["parameters"]
    get = lambda name: given.get(name)
    missing = lambda name: f"(you have not said {name})"
    amount = lambda name, unit="lines": _count(given[name], unit) if name in given else missing(name)
    share = lambda name: _share(given[name]) if name in given else missing(name)
    time = lambda name="maxPer": _count(given[name], "time units" if not isinstance(given[name], float) else
                                        "whole time") if name in given else missing(name)
    together = f"they occur together in at least {amount('minSup')}"
    steady = (f"the wait from one joint occurrence to the next is never longer than {time()}, also not at the start and at "
              "the end of the data")
    texts = {
        "frequentPattern": [together],
        "correlatedPattern": [together, f"these are at least {share('minAllConf')} of the lines with the most frequent "
                                        "item of the group"],
        "relativeFrequentPattern": [together, f"these are at least {share('minRS')} of the lines with the rarest item of "
                                              "the group"],
        "uncertainFrequentPattern": [f"by the given probabilities, they are expected together in at least {amount('minSup')}"],
        "uncertainPeriodicFrequentPattern": [
            f"by the given probabilities, they are expected together in at least {amount('minSup')}", steady],
        "highUtilityPattern": [f"in the lines with the whole group, its items bring a total utility, such as a profit, of at "
                               f"least {get('minUtil') if 'minUtil' in given else missing('minUtil')}"],
        "highUtilityFrequentPattern": [
            together, "in these lines, the items of the group bring a total utility, such as a profit, of at least "
                      f"{get('minUtil') if 'minUtil' in given else missing('minUtil')}"],
        "periodicFrequentPattern": [together, steady],
        "partialPeriodicPattern": [f"at least {get('minPS') if 'minPS' in given else missing('minPS')} times, the next joint "
                                   f"occurrence follows within {time()}; longer waits are allowed as well"],
        "partialPeriodicFrequentPattern": [together, f"at least {share('minPR')} of the waits between joint occurrences are "
                                                     f"at most {time()}; the others may be longer"],
        "stablePeriodicFrequentPattern": [together, f"the waits stay close to at most {time()}: what they exceed it by, added "
                                                    f"up and reduced by shorter waits, is never more than {time('maxLa')}"],
        "recurringPattern": [f"they have at least {get('minRec') if 'minRec' in given else missing('minRec')} active phases, "
                             f"in each of which they occur together at least "
                             f"{get('minPS') if 'minPS' in given else missing('minPS')} times with waits of at most {time()}"],
        "periodicCorrelatedPattern": [
            together, f"these are at least {share('minAllConf')} of the lines with the most frequent item of the group", steady,
            f"the longest wait is at most {get('maxPerAllConf') if 'maxPerAllConf' in given else missing('maxPerAllConf')} "
            "times that of the item with the shortest longest wait"]}
    if family not in texts:
        return None
    if spec["output"] == "topk":                         # it has a number of patterns in place of a threshold
        return [text for text in texts[family] if "(you have not said min" not in text]
    return texts[family]


_OUTPUT = {"closed": "A group is left out if a larger group occurs in exactly as many lines.",
           "maximal": "Only the largest groups are shown: a group is left out as soon as a larger one fulfils the same "
                      "conditions, even if the larger one is rarer."}


def summary(spec):
    """What will be searched for, in everyday words and without the names of families and thresholds where possible."""
    limits = _limits(spec)
    if limits:
        text = "I will search for groups of one or more items for which the following holds: " + "; ".join(
            f"({number}) {limit}" for number, limit in enumerate(limits, 1)) + "."
    else:
        values = ", ".join(f"{name} = {value}" for name, value in sorted(spec["parameters"].items()))
        text = f"I will search for this kind of pattern: {_understand.definition(spec['family'])}" + (
            f" The limits are {values}." if values else "")
    if spec["output"] in _OUTPUT:
        text += " " + _OUTPUT[spec["output"]]
    elif spec["output"] == "topk":
        text += f" Only the {spec['parameters'].get('k', 'k')} best of them are found."
    elif spec["output"] == "all":
        text += " Every such group is shown, also if it is a part of a larger one."
    if spec.get("conditions"):
        text += f" Of these, only the following are shown: {_conditions.describe(spec['conditions'])}."
    if spec.get("significant"):
        text += " Groups that chance alone could explain are left out."
    if spec.get("missing"):
        text += f" You have not said a value for {', '.join(spec['missing'])}."
    return text


def refusal(spec, backends=("cpu",)):
    """Why a reading that the user has corrected is not accepted again, for the model: in everyday words, since a model that
    confuses two terms does so again if it reads only the terms."""
    needs = _understand.thresholdsOf(spec["family"], spec["output"], backends)
    others = [f'"output" {output}: {_OUTPUT.get(output, "Every such group is shown, also if it is a part of a larger one.")}'
              for output in ("all", "closed", "maximal") if output != spec["output"]
              and _understand.thresholdsOf(spec["family"], output, backends) == needs]
    return ("the user has read this specification in everyday words and has corrected it, so that it is wrong. It means: "
            + summary(spec) + " Change what the correction is about" + (
                ". If it is about which groups are left out, the other choices are: " + " ".join(others) if others else ""))


# ---- 2. the nearest other meanings, with patterns of the database

def neighbours(spec, request, backends=("cpu",)):
    """The specifications that a request is most easily confused with: the family that differs in one threshold, and the
    other outputs of the same family; at most three."""
    # a minimum support for every item (MIS) is a file, so that no single number can take its place
    found = [dict(rival) for rival in _deliberate.rivals(spec, request, backends) if "MIS" not in rival["parameters"]][:1]
    needs = _understand.thresholdsOf(spec["family"], spec["output"], backends)
    for output in {"all": ("closed", "maximal"), "closed": ("maximal", "all"), "maximal": ("closed", "all")}.get(
            spec["output"], ()):
        if _understand.thresholdsOf(spec["family"], output, backends) == needs:
            found.append(dict(spec, output=output))
    return found[:3]


def _named(items, columns, values):
    text = _deliberate.describe(len(items), columns, values)
    return "{" + ", ".join(map(str, items)) + "}" + (f" ({text.split(' with ', 1)[1]})" if " with " in text else "")


def examples(mine, others):
    """Patterns that show how the request was read: ``[{"items", "shown", "text", "instead"}]``.

    ``mine`` is the result of the specification and ``others`` holds ``(specification, result)`` of its neighbours. Each
    example is in one of the two results only, so that the user can see from a pattern whether the reading is right.
    """
    found, seen = [], set()
    for spec, result in others:
        for one, items in _deliberate.cases(mine, result, 1):
            if items in seen:
                continue
            seen.add(items)
            source = (mine, result)[one]
            name = _named(items, source["columns"], source["patterns"][items])
            found.append({"items": list(items), "shown": one == 0, "instead": spec, "text": name + (
                " will be shown" if one == 0 else " will NOT be shown")})
            break
    return found


def question(spec, rows, shown=(), number=None):
    """What the user is asked before the mining: ``{"question", "summary", "record", "examples", "number", "spec"}``."""
    return {"question": "Is this what you want?", "summary": summary(spec), "record": rows, "examples": list(shown),
            "number": number, "spec": spec}


def questionText(asked):
    """A :func:`question` as text."""
    lines = ["This is how I understand your request.", asked["summary"]]
    if asked["number"] is not None:
        lines.append(f"The answer has {asked['number']} group{'s' * (asked['number'] != 1)}.")
    if asked["examples"]:
        lines += ["For example:"] + [f"  - {case['text']}" for case in asked["examples"]]
    doubts = [row for row in asked["record"] if row["status"] not in ("expressed", "remark")]
    if doubts:
        lines += ["Please check:"] + recordText(doubts)
    return "\n".join([*lines, asked["question"]])
