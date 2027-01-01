"""Conditions on the patterns that the user wants to see: their items, their length, and how many of the strongest.

A threshold decides what a pattern of the result is, and an algorithm of the library applies it. A condition only selects
from the complete result, after it was checked, so that no algorithm has to support it, and the certificate still says that
nothing is missing before the selection. In particular, a closed or maximal pattern stays one, whatever is selected: a set is
not maximal because the larger set was left out.
"""

import json
import re
from fnmatch import fnmatchcase

from PAMI.agent import _execute, _search

SCHEMA = {
    "type": "object",
    "properties": {"items": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                   "minLength": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                   "maxLength": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                   "top": {"anyOf": [{"type": "integer"}, {"type": "null"}]}},
    "additionalProperties": False,
}


def normalize(conditions):
    """The conditions that select something, or None if there is none.

    Raises
    ------
    ValueError
        If a number is no int of at least 1, the lengths contradict each other or the items cannot be read.
    """
    found = {}
    for name, value in (conditions or {}).items():
        if name not in SCHEMA["properties"]:
            raise ValueError(f"the conditions have no {name}; they have " + ", ".join(SCHEMA["properties"]))
        if value in (None, "") or value == 0 and not isinstance(value, bool) or name == "minLength" and value == 1:
            continue                                                   # it excludes nothing
        if name == "items":
            value = re.sub(r"(^|,)\s*-\s*(?=,|$)", "", value).strip(" ,") if isinstance(value, str) else value
            if not value:                                              # only a minus sign without a name
                continue
            _search.queryOf(value)
        elif isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"the condition {name}={value!r} is invalid: it must be an int of at least 1")
        found[name] = value
    query = _search.queryOf(found.get("items"))
    both = {_search.normal(term) for term in query.all + query.exactly} & {_search.normal(term) for term in query.without}
    if both:
        raise ValueError(f"no pattern is both with and without {', '.join(sorted(both))}")
    if found.get("minLength", 1) > found.get("maxLength", float("inf")):
        raise ValueError(f"no pattern has at least {found['minLength']} and at most {found['maxLength']} items")
    return found or None


def describe(conditions):
    """The conditions in words."""
    texts = []
    if "items" in conditions:
        texts.append(f"items: {conditions['items']}")
    if "minLength" in conditions:
        texts.append(f"at least {conditions['minLength']} items")
    if "maxLength" in conditions:
        texts.append(f"at most {conditions['maxLength']} item" + "s" * (conditions["maxLength"] > 1))
    if "top" in conditions:
        texts.append(f"the {conditions['top']} strongest")
    return "; ".join(texts)


def absent(conditions, database, sep="\t"):
    """The terms that the patterns must hold although no item of the database has such a name or a part of it."""
    query = _search.queryOf((conditions or {}).get("items"))
    needed = [[term] for term in query.all + query.exactly + query.then] + query.any
    if not needed:
        return []
    names = _namesOf(database, sep)

    def known(term):
        wanted = _search.normal(term.removeprefix('"'))
        pattern = f"*{wanted}*"
        return wanted in names or any(fnmatchcase(name, pattern) for name in names) or (
            " " in wanted and all(known(part) for part in wanted.split()))

    return [term.removeprefix('"') for terms in needed if not any(map(known, terms)) for term in terms]


def _namesOf(database, sep):
    """Every item of a database file, to tell an item without a pattern from a part of a name."""
    names, split = set(), re.compile(re.escape(sep or "\t") + "|:")
    with open(database, encoding="utf-8-sig", errors="replace") as file:
        for line in file:
            names.update(_search.normal(part) for part in split.split(line))
    return names


def select(source, target, conditions, entry, database=None, sep="\t", meanings=None):
    """Write the patterns of ``source`` that satisfy the conditions to ``target``.

    Returns
    -------
    dict
        The ``conditions``, the file ``patterns``, how many patterns were ``kept`` ``of`` how many, for the items how every
        term was read (``terms``), and ``ties``, the number of patterns beyond ``top`` that have the same value as the last
        of them and are kept as well.
    """
    with open(source, encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    form = _execute.form(entry)
    held, terms, ties = _search.Patterns([row["items"] for row in rows], form, "uzzy" in entry["family"]), [], 0
    positions = range(len(rows))
    if "items" in conditions:
        known = _namesOf(database, sep) if database else set()
        read = held.read

        def strict(term, meanings=None):
            """An item of the database that no pattern has is not taken for a part of another name."""
            items, how = read(term, meanings)
            absent = how != "name" and _search.normal(term.removeprefix('"')) in known
            return ([], "nothing") if absent else (items, how)

        held.read = strict
        positions, terms = held.search(conditions["items"], meanings)
    low, high = conditions.get("minLength", 0), conditions.get("maxLength", float("inf"))
    positions = [position for position in positions if low <= sum(map(len, held.elements[position])) <= high]
    if len(positions) > conditions.get("top", float("inf")):
        top, first = conditions["top"], lambda position: _strength(entry, rows[position]["values"])
        ordered = sorted(positions, key=lambda position: -first(position))
        last = first(ordered[top - 1])
        positions = [position for position in ordered if first(position) >= last]
        ties = len(positions) - top
    with open(target, "w", encoding="utf-8") as file:
        file.writelines(json.dumps(rows[position]) + "\n" for position in positions)
    return {"conditions": conditions, "patterns": str(target), "kept": len(positions), "of": len(rows), "terms": terms,
            "ties": ties}


def _strength(entry, values):
    """How strong a pattern is: its first measure, unless that is a time or better the smaller it is."""
    if not values:
        return 0
    if entry["family"] == "localPeriodicPattern":                    # the intervals: how long they are together
        return sum(end - start for start, end in zip(values[::2], values[1::2]))
    if entry["family"] == "recurringPattern":                        # the intervals and then the support
        return values[-1]
    return -values[0] if entry["name"] == "kPFPMiner" else values[0]             # a periodicity


def outcome(found):
    """The selection in a sentence."""
    text = f"{found['kept']} of {found['of']} patterns satisfy the conditions ({describe(found['conditions'])})"
    if found["ties"]:
        text += f"; {found['ties']} of them are beyond the number asked for, because they equal the last one"
    for term in found["terms"]:
        if term["readAs"] == "nothing":
            text += f"; no pattern has an item {term['term']!r}"
        elif term["readAs"] != "name":
            text += f"; {term['term']!r} was read as {', '.join(term['items'][:5])}" + ", ..." * (len(term["items"]) > 5)
    return text
