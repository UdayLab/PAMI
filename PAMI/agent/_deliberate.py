"""A second way from a request to a specification, and the decision between two readings.

:mod:`PAMI.agent._understand` reads a request at once and compares its reading with the definitions. A wrong first reading can
survive this, because the model sees no data. :func:`explore` therefore works in steps, after the scheme of ReAct (reason, act,
observe): the model reads definitions, tries specifications on the database, sees what they return, and submits one. It differs
from ReAct in what may be submitted: only a specification that passes every check of the library, never a result of its own.

If the two readings differ, :func:`witnesses` computes patterns that only one of them contains, with their measures under both
definitions, and :func:`decide` lets the model judge these cases instead of the wording of two definitions. The question is asked
twice with the readings in both orders. If the answers contradict each other, nothing is decided, and the user is asked.

The model sees numbers of patterns, lengths and measures, but no names of items and no rows.
"""

import json
import re
from collections import Counter

from PAMI._families import FAMILIES
from PAMI.agent import _understand
from PAMI.agent._registry import registry

STEPS = 8
ACTIONS = ("read_definition", "try_specification", "submit", "ask_user")
_HOW = """Work in steps. In every step, say in "thought" what you need to know next, and choose one "action":
- "read_definition" with "family": the full definition of a family, its outputs and thresholds, and the families that are \
easily confused with it.
- "try_specification" with "specification": checks it and runs it on the database. You see the problems, or how many patterns \
it returns and what they look like.
- "submit" with "specification": your final answer. It must fit every condition of the request.
- "ask_user" with "specification" and "question": the request lacks a value that no part of it states; "missing" of the \
specification names it.
Read the definition of a family before you submit it. If a specification has a problem or returns nothing, find out why and \
correct it. Every number of the request should have its place in the specification, and every value of the specification should \
come from the request. You have at most {steps} steps. Answer with the JSON object of the next step only."""


def stepSchema(specification):
    """The schema of a step; ``specification`` is that of a mining specification."""
    return {"type": "object", "properties": {
        "thought": {"type": "string"},
        "action": {"type": "string", "enum": list(ACTIONS)},
        "family": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "specification": {"anyOf": [specification, {"type": "null"}]},
        "question": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
        "required": ["thought", "action"], "additionalProperties": False}


def definitionOf(family, backends=("cpu",)):
    """What a step sees of a family."""
    families = _understand.menu(backends)
    if family not in families:
        return f"there is no family {family!r}; the families are " + ", ".join(families)
    item = families[family]
    output = "all" if "all" in item["thresholds"] else sorted(item["thresholds"])[0]
    near = _understand.alternatives({"family": family, "output": output}, backends)
    return (f"{family} (reads a {item['database']} database): {item['definition']}\nThresholds of each output: "
            f"{json.dumps(item['thresholds'])}\nEasily confused with it:\n- " + "\n- ".join(near))


def explore(ask, trial, backends=("cpu",), steps=STEPS, record=None):
    """The specification that the model reaches in steps.

    Parameters
    ----------
    ask : collections.abc.Callable
        ``ask(messages) -> dict``: the next step of the model.
    trial : collections.abc.Callable
        ``trial(specification) -> (bool or None, str)``: whether it passes every check (None: ask once more), and what the
        model sees of it.
    backends : tuple of str
        The backends that may be used.
    steps : int
        The largest number of steps.
    record : collections.abc.Callable or None
        ``record(step, observation)`` is called for every step.

    Returns
    -------
    dict or None
        The answer of the model, with ``missing`` if it asks the user, or None if it submits nothing valid.
    """
    messages, tried = [{"role": "user", "content": _HOW.format(steps=steps)}], {}
    for number in range(1, steps + 1):
        try:
            step = ask(messages)
            action, answer, end = step["action"], step.get("specification"), False
        except Exception as error:                       # noqa: BLE001 - the reading of the other way remains
            if record:
                record({"action": "none"}, f"{type(error).__name__}: {error}")
            return None
        if action == "read_definition":
            seen = definitionOf(step.get("family") or (answer or {}).get("family"), backends)
        elif not answer:
            seen = f"{action} needs the \"specification\", as far as the request states it" + (
                ', with the thresholds that it does not state in "missing"' if action == "ask_user" else "")
        elif action == "ask_user" and not answer.get("missing"):
            seen = 'name the thresholds that the request does not state in "missing" of the specification'
        else:
            key = json.dumps(answer, sort_keys=True)
            if key not in tried or tried[key][0] is None:
                tried[key] = trial(answer)
            fits, seen = tried[key]
            end = fits and action != "try_specification"
            if not fits and action != "try_specification":
                seen = "it is not accepted: " + seen
        if record:
            record(step, seen)
        if end:
            return answer
        left = steps - number
        messages += [{"role": "assistant", "content": json.dumps(step)}, {"role": "user", "content":
                     f"Observation: {seen}\nSteps left: {left}." + (" Submit now." if left == 1 else "")}]
    return None


def describe(size, columns, values):
    """A pattern without the names of its items."""
    named = [f"{name} {value:.12g}" if isinstance(value, float) else f"{name} {value}"
             for name, value in zip(list(columns or [])[1:], values)] or [str(value) for value in values[:4]]
    return f"a group of {size} item{'s' * (size > 1)}" + (f" with {', '.join(named)}" if named else "")


def outcome(found):
    """What a trial returned: ``found`` has the ``patterns`` {items: measures}, their ``columns`` and the number ``of``
    patterns before the conditions."""
    patterns = found["patterns"]
    if not patterns:
        return "it returns no pattern" + (f"; {found['of']} patterns satisfy the thresholds, but none of them the conditions"
                                          if found["of"] else "") + ". Is every value, and every item, meant like this?"
    sizes = Counter(len(items) for items in patterns)
    text = f"it returns {len(patterns)} patterns" + (f" of {found['of']} that satisfy the thresholds"
                                                     if found["of"] != len(patterns) else "")
    text += ": " + ", ".join(f"{count} of {size} item{'s' * (size > 1)}" for size, count in sorted(sizes.items()))
    some = sorted(patterns.items(), key=lambda pattern: (-len(pattern[0]), pattern[0]))
    shown = [some[0], some[len(some) // 2], some[-1]] if len(some) > 2 else some
    return text + ". For example, " + "; ".join(describe(len(items), found["columns"], values) for items, values in shown)


def witnesses(first, second, measure, number=2):
    """Patterns that only one of two results contains, in words.

    ``measure(which, items)`` gives the measures of a pattern under the definition of a reading, or None.
    """
    lines = []
    for one, items in cases(first, second, number):
        mine, others = (first, second)[one], (first, second)[1 - one]
        text = describe(len(items), mine["columns"], mine["patterns"][items])
        seen = measure(1 - one, items)
        lines.append((one, text, describe(len(items), others["columns"], seen).split(" with ", 1)[-1] if seen else None))
    return lines


def cases(first, second, number=2):
    """``(which, items)`` of up to ``number`` patterns of each result that the other one does not contain."""
    found = []
    for one in (0, 1):
        mine, others = (first, second)[one], (first, second)[1 - one]
        only = sorted(set(mine["patterns"]) - set(others["patterns"]), key=lambda items: (len(items), items))
        # one with several items, which says more, and a single one if there is any
        chosen = [items for items in only if len(items) > 1][:1] + only[:number]
        found += [(one, items) for items in list(dict.fromkeys(chosen))[:number]]
    return found


def question(meanings, found=None, measure=None):
    """What the user is asked if a request has two readings: ``{"question", "options", "cases"}``.

    Unlike the language model, the user sees the names of the items, since the database is theirs. ``found`` are the two
    results, if both readings can be run.
    """
    lines = []
    for one, items in cases(*found) if found else ():
        def measures(which, values):
            text = describe(len(items), found[which]["columns"], values)
            return text.split(" with ", 1)[1] if " with " in text else ""
        own, seen = measures(one, found[one]["patterns"][items]), measure(1 - one, items)
        there = measures(1 - one, seen) if seen else ""
        lines.append({"option": one + 1, "items": list(items), "text": "{" + ", ".join(map(str, items)) + "}"
                      + (f" ({own})" if own else "") + f" is only in the answer to reading {one + 1}"
                      + (f"; under reading {2 - one}, it has {there}" if there and there != own else "")})
    return {"question": "Your request can be read in two ways. Which one do you mean?", "options": list(meanings),
            "numbers": [len(result["patterns"]) for result in found] if found else None, "cases": lines}


def questionText(asked):
    """A :func:`question` as text."""
    numbers = asked["numbers"] or [None, None]
    lines = [asked["question"]] + [f"  {number}. {text}" + (f" ({count} patterns)" if count is not None else "")
                                   for number, (text, count) in enumerate(zip(asked["options"], numbers), 1)]
    if asked["cases"]:
        lines += ["They differ, for example, in these patterns:"] + [f"  - {case['text']}" for case in asked["cases"]]
    return "\n".join(lines)


def reading(spec, stop=None):
    """A specification in words, with what is missing or not possible (``stop``)."""
    text = _understand.meaning(spec["family"], spec["output"], spec["parameters"], spec.get("conditions"))
    if spec["missing"]:
        text += f" The request does not state {', '.join(spec['missing'])}, so that the user is asked."
    if stop:
        text += f" The library cannot do this part of the request, so that the user is asked: {stop!r}."
    return text


def differences(first, second, lines, order):
    """The witnesses as the model reads them, with the readings numbered in ``order``."""
    place = {which: position for position, which in enumerate(order, 1)}
    counts = [len(found["patterns"]) for found in (first, second)]
    texts = [f"Reading {place[which]} returns {counts[which]} patterns." for which in order]
    for one, text, other in lines:
        texts.append(f"- Only reading {place[one]} shows {text}; reading {place[1 - one]} leaves it out" + (
            f", although or because it has {other} there." if other else "."))
    return "\n".join(texts)


CHOICE = {"type": "object", "properties": {"comparison": {"type": "string"}, "choice": {
    "type": "string", "enum": ["1", "2", "neither"]}}, "required": ["comparison", "choice"], "additionalProperties": False}


def decide(ask, meanings, evidence=None, record=None):
    """0 or 1, the reading that the model chooses in both orders; otherwise None.

    Parameters
    ----------
    ask : collections.abc.Callable
        ``ask(text) -> dict``: the answer to the request with ``text`` added, in a new conversation.
    meanings : list of str
        The two readings in words.
    evidence : collections.abc.Callable or None
        ``evidence(order) -> str``: how the results differ, with the readings numbered in this order.
    record : collections.abc.Callable or None
        ``record(order, answer)`` is called for each of the two questions.
    """
    chosen = []
    for order in ((0, 1), (1, 0)):
        text = "The request was read in two ways:\n" + "\n".join(
            f"{number}. {meanings[which]}" for number, which in enumerate(order, 1))
        if evidence:
            text += "\nOn the database, they differ as follows:\n" + evidence(order)
        text += ("\nGo through the conditions of the request one by one, and say for each which reading fulfils it and whether "
                 "the patterns shown above belong to the answer that the user wants. Then choose the reading that fulfils all of "
                 'them: "1" or "2", or "neither" if both violate a condition.')
        try:
            answer = ask(text)
        except Exception:                                # noqa: BLE001 - nothing is decided
            return None
        if record:
            record(order, answer)
        chosen.append(None if answer["choice"] == "neither" else order[int(answer["choice"]) - 1])
    return chosen[0] if chosen[0] == chosen[1] else None


def candidatesOf(spec, backends):
    """The CPU algorithms that can try a specification, or all if there is none."""
    from PAMI.agent._registry import compatible

    found = compatible(spec["family"], spec["output"], backends, registry())
    return [entry for entry in found if entry["backend"] == "cpu"] or found


# ---- every condition of the request has its place in the specification

def fields(spec):
    """The places of a specification that hold something, with their values."""
    held = {"family": spec["family"], "output": spec["output"]}
    held.update({f"threshold {name}": value for name, value in spec["parameters"].items()})
    held.update({f"condition {name}": value for name, value in (spec.get("conditions") or {}).items()})
    held.update({name: spec[name] for name in ("goal", "significant") if spec.get(name)})
    return held


def traceSchema(spec):
    """The schema of the answer to :func:`trace`."""
    places = [*fields(spec), "remark", "nowhere"]
    return {"type": "object", "properties": {"conditions": {"type": "array", "items": {
        "type": "object", "properties": {"quote": {"type": "string"}, "place": {"type": "string", "enum": places}},
        "required": ["quote", "place"], "additionalProperties": False}}}, "required": ["conditions"],
        "additionalProperties": False}


def trace(ask, spec, record=None):
    """The words of the request that have no place in ``spec``, according to the model; None if it gives no answer."""
    rows = traceRows(ask, spec, record)
    return None if rows is None else [row["quote"] for row in rows if row["place"] == "nowhere"]


def traceRows(ask, spec, record=None):
    """``[{"quote", "place"}]``: every condition of the request with the place of ``spec`` that expresses it, according to
    the model; None if it gives no answer.

    ``ask(text, schema) -> dict`` asks in a new conversation that begins with the request.
    """
    schema = traceSchema(spec)
    text = ("The request was read as follows:\n" + _understand.meaning(spec["family"], spec["output"], spec["parameters"],
                                                                      spec.get("conditions"))
            + "\nThe places of this specification: " + "; ".join(f"{name} = {value}" for name, value in fields(spec).items())
            + '\nGo through the request from its first to its last word. For every condition on the groups that the user wants '
            'to see, give the exact words as "quote" and the "place" of the specification that expresses it. A condition may '
            'be about how often, when, with which items, with how many items, alone or together with others, how many groups, '
            'or which groups to leave out. A part of the definition of the family belongs to "family". Use "remark" for words '
            'that only describe the data, or explain how something is counted as the definition does, and "nowhere" for a '
            "condition that this specification does not fulfil.")
    try:
        answer = ask(text, schema)
    except Exception:                                    # noqa: BLE001 - the specification stays as it is
        return None
    if record:
        record(answer)
    return list(answer.get("conditions") or [])


# ---- the nearest other definition

def words(name):
    """The words of a family or an output: periodicFrequentPattern -> periodic frequent."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", re.sub(r"Patterns?$", "", name)).lower()


def says(request, name):
    """Whether the request holds the words of ``name``, also with hyphens."""
    return re.search(r"\b" + words(name).replace(" ", r"[\s-]+") + r"\b", request, re.IGNORECASE) is not None


def rivals(spec, request, backends=("cpu",)):
    """The specification with the family replaced by those that read the same kind of database and differ in one threshold
    only, such as the support and the periodic support; none if the request names the family or this threshold itself."""
    if says(request, spec["family"]):
        return []
    mine, found = set(spec["parameters"]), []
    for family in dict.fromkeys(entry["family"] for entry in registry().values()):
        if family == spec["family"] or FAMILIES[family][1] != FAMILIES[spec["family"]][1]:
            continue
        for entry in candidatesOf(dict(spec, family=family), backends):
            theirs = set(entry["thresholds"])
            if len(theirs) == len(mine) and len(theirs - mine) == 1 and mine - theirs:
                (old,), (new,) = mine - theirs, theirs - mine
                if not re.search(rf"\b{old}\b", request):
                    found.append(dict(spec, family=family, parameters={
                        new if name == old else name: value for name, value in spec["parameters"].items()}))
                break
    return found


# ---- closed or maximal: a case instead of two terms

SIBLING = {"closed": "maximal", "maximal": "closed"}
PROBE = {"type": "object", "properties": {"quote": {"type": "string"}, "answer": {"type": "string", "enum": ["yes", "no"]}},
         "required": ["quote", "answer"], "additionalProperties": False}


def lostGroup(closed):
    """``(items, larger)``: a closed pattern and a larger one with the largest difference of their first measures, both with
    more than one item if possible; or None if every closed pattern is maximal."""
    best = None
    patterns = {frozenset(items): (items, values) for items, values in closed["patterns"].items()}
    by = {}
    for items in patterns:
        by.setdefault(len(items), []).append(items)
    for size in sorted(by, reverse=True)[:6]:
        for larger in by[size][:400]:
            for item in larger:
                smaller = larger - {item}
                if smaller in patterns:
                    gap = patterns[smaller][1][0] - patterns[larger][1][0]
                    rank = (len(smaller) > 1, gap)
                    if gap > 0 and (best is None or rank > best[0]):
                        best = rank, patterns[smaller][0], patterns[larger][0]
    return best and best[1:]


def probe(ask, output, closed=None, record=None):
    """The output, closed or maximal, that fits the answer of the model to one case; ``output`` if it gives none.

    ``closed`` is the closed result on the database, from which the case is taken; without it, the case is invented.
    """
    pair = lostGroup(closed) if closed else None
    if closed and not pair:
        return output                                    # both are the same here
    if pair:
        first, second = ([describe(len(items), closed["columns"], closed["patterns"][items]) for items in pair])
    else:
        first, second = "a group of 2 items that occurs 52 times", "a group of 3 items that occurs 40 times"
    text = (f"Take one case. A is {first}. B holds all items of A and one more: {second}. Both satisfy the thresholds of the "
            "request. According to the request, is A in the answer, beside B? Say \"yes\" if the user leaves out a group only "
            "if a larger one occurs just as often, so that nothing is lost; A occurs more often than B, and stays. Say \"no\" if "
            "the user wants only the largest groups, those that cannot be extended without failing a threshold, whatever is "
            'lost. "quote" holds the words of the request that decide this.')
    try:
        answer = ask(text, PROBE)
    except Exception:                                    # noqa: BLE001 - nothing speaks against the reading
        return output
    if record:
        record({"A": first, "B": second}, answer)
    return {"yes": "closed", "no": "maximal"}.get(answer.get("answer"), output)
