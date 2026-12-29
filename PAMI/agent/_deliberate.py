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
        except Exception as error:                       # noqa: BLE001 - the reading of the other way remains
            if record:
                record({"action": "none"}, f"{type(error).__name__}: {error}")
            return None
        action, answer, end = step["action"], step.get("specification"), False
        if action == "read_definition":
            seen = definitionOf(step.get("family") or (answer or {}).get("family"), backends)
        elif not answer:
            seen = f"{action} needs a specification"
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
    named = [f"{name} {value:g}" if isinstance(value, float) else f"{name} {value}"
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
    for one, other in ((0, 1), (1, 0)):
        mine, others = (first, second)[one], (first, second)[other]
        only = sorted(set(mine["patterns"]) - set(others["patterns"]), key=lambda items: (len(items), items))
        # one with several items, which says more, and a single one if there is any
        chosen = [items for items in only if len(items) > 1][:1] + only[:number]
        for items in list(dict.fromkeys(chosen))[:number]:
            text = describe(len(items), mine["columns"], mine["patterns"][items])
            seen = measure(other, items)
            lines.append((one, text, describe(len(items), others["columns"], seen).split(" with ", 1)[-1] if seen else None))
    return lines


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


def kindOf(family):
    """The kind of database that a family reads."""
    return FAMILIES[family][1]


def candidatesOf(spec, backends):
    """The CPU algorithms that can try a specification, or all if there is none."""
    from PAMI.agent._registry import compatible

    found = compatible(spec["family"], spec["output"], backends, registry())
    return [entry for entry in found if entry["backend"] == "cpu"] or found
