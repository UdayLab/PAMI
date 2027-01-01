"""Search the patterns of a result for an item or for a combination of items.

A :class:`Query` holds conditions on the items of a pattern, and :func:`parse` reads one from a line of text:

=========================  ==========================================================================
``bread, milk``            patterns with bread and with milk
``bread | butter``         with bread or with butter, or with both
``bread, -beer``           with bread and without beer
``only: bread, milk``      of no other items than these
``=bread, milk``           exactly the pattern of bread and milk
``bread => milk``          rules with bread on the left and milk on the right, or sequences with bread before milk
``choc*``                  with an item that begins with choc
``*milk``, ``*milk*``      with an item that ends with milk, or that has milk anywhere in its name
``P0?``                    ``?`` stands for exactly one sign: P01 to P09, and not P010
``"salt, fine"``           an item whose name contains a comma, a quotation mark or another sign of this table
=========================  ==========================================================================

A term is compared with the items of the result in steps, and the first step that finds an item decides: the name of an
item, its meaning in a file that the user has given (:mod:`PAMI.agent._domain`), and a part of either. The term ``12``
thus finds the item 12 and not also 112, and ``milk`` finds *whole milk* only if no item is called milk. The capitals of
letters do not matter. The answer says how every term was read, so that a search never fails or widens silently.
"""

import difflib
import re
import unicodedata
from dataclasses import dataclass, field

from PAMI.agent._definitions import base

_TERM = re.compile(r'"((?:[^"]|"")*)"(?!")|([^,|"]+)|([,|])')
CONDITIONS = ("all", "any", "without", "only", "exactly", "then")


def normal(text):
    """A name as it is compared: without capitals, and with every space, underscore and hyphen as one space."""
    return re.sub(r"[\s_\-]+", " ", unicodedata.normalize("NFKC", str(text)).lower()).strip()


@dataclass
class Query:
    """Conditions on the items of a pattern; every list may be empty.

    Attributes
    ----------
    all : list of str
        Every one of these items is in the pattern.
    any : list of list of str
        Of each of these lists, at least one item is in the pattern.
    without : list of str
        None of these items is in the pattern.
    only : list of str
        The pattern has no other items than these.
    exactly : list of str
        The pattern consists of these items.
    then : list of str
        These items are on the right side of a rule, or in a sequence after the items of ``all``.
    """

    all: list = field(default_factory=list)
    any: list = field(default_factory=list)
    without: list = field(default_factory=list)
    only: list = field(default_factory=list)
    exactly: list = field(default_factory=list)
    then: list = field(default_factory=list)

    def __bool__(self):
        return any((self.all, self.any, self.without, self.only, self.exactly, self.then))


def _wild(text):
    """The expression of a term with ``*`` (any signs) and ``?`` (one sign); every other sign stands for itself."""
    return re.compile("".join({"*": ".*", "?": "."}.get(sign, re.escape(sign)) for sign in text), re.DOTALL)


def _items(text):
    """``[[alternative, ...], ...]`` of a comma-separated text; a quoted name is kept as it is, marked with a quote.
    Inside the quotation marks, ``""`` stands for one of them."""
    groups, fresh = [], True
    for quoted, plain, sign in _TERM.findall(text):
        term = '"' + quoted.replace('""', '"') if quoted else plain.strip()
        if sign:
            fresh = sign == ","
        elif term:
            if fresh or not groups:
                groups.append([])
            groups[-1].append(term)
            fresh = True
    return groups


def parse(text):
    """The :class:`Query` of a line of text, as the table above describes it."""
    query, text = Query(), str(text or "").strip()
    if not text:
        return query
    keyword = re.match(r"(only|exactly)\s*:\s*|=(?!>)\s*", text, re.I)
    if keyword:
        terms = [term for group in _items(text[keyword.end():]) for term in group]
        setattr(query, "only" if (keyword.group(1) or "").lower() == "only" else "exactly", terms)
        return query
    left, arrow, right = _divided(text)
    for group in _items(left):
        if len(group) > 1:
            query.any.append(group)
        elif re.match(r"-\s*\S|not\s+\S", group[0], re.I):
            query.without.append(re.sub(r"^(-|not\s)\s*", "", group[0], flags=re.I))
        else:
            query.all.append(group[0])
    if arrow:
        query.then = [term for group in _items(right) for term in group]
    return query


def _divided(text):
    """The text before and after the first arrow that is not inside quotation marks."""
    for match in re.finditer(r'"[^"]*"|(=>|->)', text):
        if match.group(1):
            return text[:match.start()], True, text[match.end():]
    return text, False, ""


def queryOf(value):
    """A :class:`Query` from a text, a dict with the names of the attributes, or a query."""
    if isinstance(value, Query):
        return value
    if isinstance(value, dict):
        unknown = set(value) - set(CONDITIONS)
        if unknown:
            raise ValueError(f"unknown condition {', '.join(sorted(unknown))}; the conditions are {', '.join(CONDITIONS)}")
        given = {name: [terms] if isinstance(terms, str) else list(terms or []) for name, terms in value.items()}
        if given.get("any") and not isinstance(given["any"][0], list):
            given["any"] = [given["any"]]
        return Query(**given)
    return parse(value)


class Patterns:
    """The patterns of a result, ready to be searched.

    Parameters
    ----------
    patterns : list of list of str
        The items of every pattern. A rule has the element ``=>`` between its sides.
    form : str, default='items'
        ``items``, ``rules``, ``sequence`` (an element is an itemset, written as its items joined by a space) or
        ``windows``, as :func:`PAMI.agent._execute.form` gives it.
    fuzzy : bool, default=False
        Whether an item ends with the name of a region, as in ``bread.high``; the term ``bread`` then finds it.
    """

    def __init__(self, patterns, form="items", fuzzy=False):
        self.form, self.fuzzy = form, fuzzy
        self.elements = [self._elements(items) for items in patterns]
        self.sets = [frozenset(item for element in elements for item in element) for elements in self.elements]
        self.vocabulary = sorted(frozenset().union(*self.sets)) if self.sets else []
        self._names = {}
        for item in self.vocabulary:
            self._names.setdefault(normal(item), []).append(item)
            if fuzzy:
                self._names.setdefault(normal(base(item)), []).append(item)

    def _elements(self, items):
        if self.form == "rules" and "=>" in items:
            arrow = list(items).index("=>")
            return [items[:arrow], items[arrow + 1:]]
        if self.form == "sequence":
            return [item.split() for item in items]
        return [[item for item in items if not (self.form == "windows" and item.startswith("window "))]]

    def read(self, term, meanings=None):
        """``(items, how)``: the items of the result for which a term stands, and how it was read."""
        literal, term = term.startswith('"'), term.removeprefix('"').strip()
        wanted, meanings = normal(term), meanings or {}
        if wanted in self._names:
            return self._names[wanted], "name"
        if literal:
            return [], "nothing"
        fields = {item: [normal(value) for value in values] for item, values in meanings.items()}
        found = [item for item in self.vocabulary if wanted in fields.get(item, ())]
        if found:
            return found, "meaning"
        if any(sign in term for sign in "*?"):
            pattern = _wild(wanted)
            found = [item for item in self.vocabulary if any(
                pattern.fullmatch(value) for value in (normal(item), *fields.get(item, ())))]
            return found, "beginning or part" if found else "nothing"
        if wanted:
            found = [item for item in self.vocabulary
                     if wanted in normal(item) or any(wanted in value for value in fields.get(item, ()))]
        return found, "part" if found else "nothing"

    def search(self, query, meanings=None):
        """The positions of the patterns that satisfy a query, and how its terms were read.

        Parameters
        ----------
        query : Query, str or dict
            The conditions.
        meanings : dict or None
            ``{item: [text, ...]}``: what the user's files say about the items.

        Returns
        -------
        tuple of (list of int, list of dict)
            The positions, and for every term its ``term``, the ``items`` for which it stands, ``readAs`` (``name``,
            ``meaning``, ``part``, ``beginning or part`` or ``nothing``) and, if it stands for nothing, ``similar``
            names.
        """
        query, notes, known = queryOf(query), [], {}
        if query.then and self.form not in ("rules", "sequence"):
            raise ValueError("an order of items (=>) can be searched only in rules and in sequences")

        def items(term):
            if term not in known:
                found, how = self.read(term, meanings)
                known[term] = frozenset(found)
                note = {"term": term.removeprefix('"'), "items": list(found), "readAs": how}
                if not found:
                    note["similar"] = [self._names[name][0] for name in
                                       difflib.get_close_matches(normal(term.removeprefix('"')), self._names, 3, 0.6)]
                notes.append(note)
            return known[term]

        def words(terms):
            """The terms, of which one with spaces that names no item is read as several items."""
            for term in terms:
                parts = term.split()
                if len(parts) > 1 and not term.startswith('"') and not self.read(term, meanings)[0] \
                        and all(self.read(part, meanings)[0] for part in parts):
                    yield from parts
                else:
                    yield term

        needed = [items(term) for term in words(query.all)]
        needed += [frozenset().union(*(items(term) for term in group)) for group in query.any]
        after = [items(term) for term in words(query.then)]
        refused = frozenset().union(*(items(term) for term in query.without))
        exact = [items(term) for term in words(query.exactly)]
        allowed = frozenset().union(*(items(term) for term in words(query.only)), *exact)
        found = []
        for position, held in enumerate(self.sets):
            if held & refused or not all(held & group for group in needed + exact):
                continue
            if (query.only or exact) and not held <= allowed or exact and len(held) != len(exact):
                continue
            if after and not self._ordered(self.elements[position], needed, after):
                continue
            found.append(position)
        return found, notes

    def _ordered(self, elements, before, after):
        """Whether a rule or a sequence can be cut so that ``before`` holds on the left and ``after`` on the right."""
        for cut in range(1, len(elements)):
            left = {item for element in elements[:cut] for item in element}
            right = {item for element in elements[cut:] for item in element}
            if all(left & group for group in before) and all(right & group for group in after):
                return True
        return False


def describe(notes, meanings=None):
    """One line for every term that was not simply the name of an item."""
    lines = []
    for note in notes:
        if note["readAs"] == "nothing":
            lines.append(f"No pattern of this result has an item like {note['term']!r}" + (
                f"; similar: {', '.join(note['similar'])}" if note["similar"] else ""))
        elif note["readAs"] != "name":
            names = [item + (f" ({meanings[item][0]})" if meanings and meanings.get(item) else "")
                     for item in note["items"][:8]]
            lines.append(f"{note['term']!r} was read as {', '.join(names)}"
                         + (f" and {len(note['items']) - 8} more" if len(note["items"]) > 8 else ""))
    return lines
