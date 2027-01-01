"""The lessons: five topics of pattern mining, each from the motivation to the discussion of the results.

The explanations are written by people. Every number, table and tree is computed from the data of the lesson, and the
patterns of the shown steps are compared with those of the algorithm of PAMI, so that a lesson needs no language model.
"""

import ast
import json
import math
import tempfile
from pathlib import Path

from PAMI.agent import _execute
from PAMI.agent.teaching import _steps
from PAMI.agent.teaching._steps import TeachingError, name, sequenceName, table

LEVELS = ("beginner", "intermediate", "advanced")

_SHOP = [["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"], ["bread", "milk", "jam"],
         ["bread", "butter", "milk"]]
_CAMP = "tent lamp:stove:fuel\ntent:stove:fuel\ntent lamp:stove\nlamp:stove:fuel"

#: Each topic: title, kind of database, thresholds, taught algorithms (the first is the default), the algorithms of
#: PAMI that run, the example, and the texts.
TOPICS = {
    "frequent": {
        "title": "Frequent patterns", "database": "transactional", "thresholds": ("minSup",),
        "algorithms": {"FPGrowth": "PAMI.frequentPattern.basic.FPGrowth.FPGrowth",
                       "Apriori": "PAMI.frequentPattern.basic.Apriori.Apriori",
                       "ECLAT": "PAMI.frequentPattern.basic.ECLAT.ECLAT"},
        "rows": _SHOP, "values": {"minSup": 3},
        "why": "A shop keeps thousands of receipts. Which products are bought together? The answer decides what stands "
               "side by side on a shelf, what is offered as a bundle, and what is recommended online. The same question "
               "appears elsewhere: which symptoms occur together, which words, which sensors?",
        "definitions": [
            ("Item", "one thing that can occur, such as a product"),
            ("Transaction", "a set of items that belong together, such as one receipt"),
            ("Pattern (or itemset)", "a set of items"),
            ("Support", "the number of transactions that hold all items of the pattern"),
            ("minSup", "the smallest support that you accept; you choose it"),
            ("Frequent pattern", "a pattern whose support is at least minSup")],
        "formal": "Let $I$ be a set of items and $D = (T_1, ..., T_n)$ a database with $T_i ⊆ I$. The support of "
                  "$X ⊆ I$ is $sup(X) = |{i : X ⊆ T_i}|$, and $X$ is frequent if $sup(X) ≥ minSup$.\n\n**Theorem "
                  "(anti-monotonicity).** If $X ⊆ Y$, then $sup(X) ≥ sup(Y)$. *Proof.* Every transaction that contains "
                  "$Y$ contains $X$, so that the transactions counted for $Y$ are among those counted for $X$. ∎\n\n"
                  "Hence no superset of an infrequent pattern is frequent. With $m$ items there are $2^m - 1$ possible "
                  "patterns; this theorem is what makes the search feasible.",
        "idea": "**The key idea:** a pattern cannot occur more often than its parts. If {jam} is rare, every pattern with "
                "jam is rare, and the algorithm never looks at it.",
        "limits": ["A frequent pattern is not automatically interesting. If almost everybody buys bread, bread is "
                   "frequent with everything.",
                   "A low minSup can return millions of patterns; a high one hides rare but valuable ones.",
                   "Occurring together does not mean that one product causes the purchase of the other."]},
    "closed": {
        "title": "Closed and maximal patterns", "database": "transactional", "thresholds": ("minSup",),
        "algorithms": {"CHARM": "PAMI.frequentPattern.closed.CHARM.CHARM"},
        "rows": _SHOP, "values": {"minSup": 2},
        "why": "One frequent pattern with 20 items has more than a million frequent parts, and an ordinary algorithm "
               "lists them all. Most of them say nothing new. Closed and maximal patterns are two ways to say the same "
               "with fewer patterns.",
        "definitions": [
            ("Frequent pattern", "a set of items that occurs in at least minSup transactions"),
            ("Superset", "a larger pattern that holds all items of the smaller one"),
            ("Closed pattern", "a frequent pattern without a superset of the **same support**"),
            ("Maximal pattern", "a frequent pattern without any **frequent superset**")],
        "formal": "Let $F$ be the frequent patterns. $C = {X ∈ F : ∄ Y ⊃ X, sup(Y) = sup(X)}$ are the closed and "
                  "$M = {X ∈ F : ∄ Y ⊃ X, Y ∈ F}$ the maximal ones.\n\n**Theorem.** $M ⊆ C ⊆ F$. *Proof.* If $X ∈ M$ had a "
                  "superset $Y$ with $sup(Y) = sup(X) ≥ minSup$, then $Y ∈ F$, a contradiction. ∎\n\n**Theorem.** For "
                  "every $X ∈ F$, $sup(X) = max{sup(C') : C' ∈ C, X ⊆ C'}$. *Proof.* The intersection of all transactions "
                  "that contain $X$ is closed, contains $X$ and has the same support, and no superset of $X$ has a "
                  "larger one. ∎",
        "idea": "**The key idea:** keep a pattern only if it tells you something that no larger pattern tells you.",
        "limits": ["Maximal patterns lose the supports of the smaller ones. Use closed patterns if you need these "
                   "numbers, for example for rules.",
                   "On data in which hardly any items belong together, almost every pattern is closed, and little is "
                   "saved.",
                   "A small change of the data, such as one new receipt, can turn many patterns from not closed into "
                   "closed."]},
    "periodic": {
        "title": "Periodic-frequent patterns", "database": "temporal", "thresholds": ("minSup", "maxPer"),
        "algorithms": {"PFPGrowthPlus": "PAMI.periodicFrequentPattern.basic.PFPGrowthPlus.PFPGrowthPlus"},
        "rows": [(1, ["bread", "milk"]), (2, ["bread", "butter", "milk"]), (3, ["bread", "butter"]),
                 (4, ["bread", "milk", "jam"]), (6, ["bread", "butter", "milk"])],
        "values": {"minSup": 3, "maxPer": 2},
        "why": "Two products are both sold 50 times a year. One is sold every week, the other only in December. Their "
               "support is the same, but for the stock they are very different. Periodic-frequent patterns ask not only "
               "how often something occurs, but how **regularly**.",
        "definitions": [
            ("Timestamp", "when a transaction happened"),
            ("Support", "the number of transactions that hold the pattern"),
            ("Gap (or period)", "the time between two occurrences in a row, also from time 0 to the first and from the "
                                "last one to the end of the data"),
            ("Periodicity", "the **largest** gap of the pattern"),
            ("maxPer", "the largest gap that you accept"),
            ("Periodic-frequent pattern", "support at least minSup **and** periodicity at most maxPer")],
        "formal": "Let $ts_1 < ... < ts_k$ be the timestamps of $X$ and $ts_{fin}$ the last timestamp of the database. "
                  "With $ts_0 = 0$ and $ts_{k+1} = ts_{fin}$, $per(X) = max_i (ts_{i+1} - ts_i)$ for $0 ≤ i ≤ k$.\n\n"
                  "**Theorem.** If $X ⊆ Y$, then $per(X) ≤ per(Y)$. *Proof.* The timestamps of $Y$ are among those of $X$. "
                  "Removing a timestamp joins two neighbouring gaps into one that is at least as large as each of them. "
                  "∎\n\nTogether with the anti-monotonicity of the support, a branch ends as soon as one of the two "
                  "conditions fails.",
        "idea": "**The key idea:** a longer pattern has fewer occurrences, so that its gaps can only become longer. An "
                "item that is not regular cannot be part of a regular pattern.",
        "limits": ["A single long gap, such as a holiday, excludes a pattern. Partial periodic patterns allow exceptions.",
                   "maxPer has the unit of the timestamps: 7 means seven days only if a timestamp is a day.",
                   "A pattern that began late is excluded, since the time before its first occurrence counts."]},
    "utility": {
        "title": "High-utility patterns", "database": "utility", "thresholds": ("minUtil",),
        "algorithms": {"EFIM": "PAMI.highUtilityPattern.basic.EFIM.EFIM"},
        "rows": [(["bread", "milk"], [3, 2]), (["bread", "butter", "milk"], [1, 8, 4]), (["bread", "butter"], [2, 4]),
                 (["bread", "milk", "jam"], [1, 2, 10]), (["bread", "butter", "milk"], [2, 4, 6])],
        "values": {"minUtil": 20},
        "why": "Bread is sold every day and earns little; a coffee machine is sold rarely and earns much. Counting "
               "receipts treats both alike. High-utility patterns ask which products together bring the most **value**: "
               "profit, quantity, time or anything else that can be added up.",
        "definitions": [
            ("Utility of an item in a transaction", "its value there, such as quantity times profit"),
            ("Utility of a pattern", "the values of its items, added up over all transactions that hold the pattern"),
            ("minUtil", "the smallest utility that you accept"),
            ("Transaction utility", "the value of a whole transaction"),
            ("TWU", "the transaction utilities added up over all transactions that hold the pattern"),
            ("High-utility pattern", "a pattern whose utility is at least minUtil")],
        "formal": "$u(X) = Σ_{T ⊇ X} Σ_{i ∈ X} u(i, T)$, $tu(T) = Σ_{i ∈ T} u(i, T)$ and $twu(X) = Σ_{T ⊇ X} tu(T)$.\n\n"
                  "The utility is neither monotone nor anti-monotone: adding an item loses transactions but gains value."
                  "\n\n**Theorem.** If the utilities are not negative and $X ⊆ Y$, then $u(Y) ≤ twu(Y) ≤ twu(X)$. *Proof.* "
                  "In every transaction that contains $Y$, the items of $Y$ are a part of the whole, which gives the first "
                  "inequality. The transactions that contain $Y$ are among those that contain $X$, which gives the second. "
                  "∎\n\nHence a branch with $twu(X) < minUtil$ can be left out without losing a pattern.",
        "idea": "**The key idea:** the utility may rise when an item is added, so that it cannot stop the search. The TWU "
                "can: it is never too small, and it never rises.",
        "limits": ["Long patterns add up more values and are favoured; compare patterns of the same length.",
                   "One very expensive purchase can create a high-utility pattern that occurs only once.",
                   "The TWU is a generous bound. Newer algorithms, such as EFIM, use tighter ones and test fewer "
                   "candidates."]},
    "sequential": {
        "title": "Sequential patterns", "database": "sequence", "thresholds": ("minSup",),
        "algorithms": {"PrefixSpan": "PAMI.sequentialPattern.basic.PrefixSpan.PrefixSpan"},
        "rows": [[itemset.split() for itemset in line.split(":")] for line in _CAMP.split("\n")],
        "values": {"minSup": 3},
        "why": "First a tent, weeks later a stove, and then fuel: in the history of a customer the **order** matters. "
               "Sequential patterns find what typically follows what, in purchases, visited web pages, treatments or "
               "the events of a machine before it fails.",
        "definitions": [
            ("Event (or itemset)", "what happens at the same time, such as one purchase"),
            ("Sequence", "the events of one customer in their order; <{lamp, tent} {stove}> means lamp and tent "
                         "together, and a stove later"),
            ("To contain", "a sequence contains a pattern if the events of the pattern occur in this order; other events "
                           "may lie between them"),
            ("Support", "the number of sequences that contain the pattern; each sequence counts once"),
            ("Sequential pattern", "a pattern whose support is at least minSup")],
        "formal": "$⟨a_1 ... a_n⟩$ is contained in $⟨b_1 ... b_m⟩$ if there are $j_1 < ... < j_n$ with $a_i ⊆ b_{j_i}$ for "
                  "every $i$.\n\n**Theorem.** If the pattern $P$ is contained in $Q$, then $sup(P) ≥ sup(Q)$. *Proof.* "
                  "Containment is transitive, so that every sequence that contains $Q$ contains $P$. ∎\n\nPrefixSpan "
                  "extends a pattern in two ways: an item joins the last event (I-extension) or begins a new one "
                  "(S-extension). Since the items of an event are sorted, each pattern is produced exactly once.",
        "idea": "**The key idea:** if a beginning is rare, everything that starts with it is rare. PrefixSpan looks only at "
                "what follows a frequent beginning, so that the data shrinks with every step.",
        "limits": ["The support does not say how much time passes between two events.",
                   "The number of possible sequences is far larger than that of sets; long sequences need a higher minSup.",
                   "First A and then B does not mean that A causes B."]},
}

_ALIASES = {"frequent": ("frequentpattern", "apriori", "eclat", "fpgrowth", "itemset"),
            "closed": ("maximal", "closedandmaximal", "charm", "closedpattern", "maximalpattern"),
            "periodic": ("periodicfrequent", "periodicfrequentpattern", "pfpgrowth", "pfpgrowthplus", "temporal"),
            "utility": ("highutility", "highutilitypattern", "efim"),
            "sequential": ("sequence", "sequentialpattern", "prefixspan")}


def topicOf(text):
    """The topic that a user names, such as ``'frequent'``, ``'Periodic-frequent patterns'`` or ``'FP-growth'``."""
    wanted = "".join(letter for letter in str(text).lower() if letter.isalnum())
    for key, topic in TOPICS.items():
        title = "".join(letter for letter in topic["title"].lower() if letter.isalnum())
        names = (key, title, title.removesuffix("patterns"), *_ALIASES[key])
        if wanted in names or wanted.removesuffix("s") in names:
            return key
    raise TeachingError(f"there is no lesson on {str(text)[:60]!r}; the topics are " + ", ".join(TOPICS))


def levelOf(level):
    if level not in LEVELS:
        raise TeachingError(f"the level is {', '.join(LEVELS[:-1])} or {LEVELS[-1]}, not {str(level)[:40]!r}")
    return level


# ---- the data of a lesson

def readRows(path, kind, sep="\t", limit=_steps.MAX_ROWS):
    """The first ``limit`` transactions of a file in the format of PAMI, and whether there are more."""
    rows, more = [], False
    with open(path, encoding="utf-8-sig", errors="replace") as file:
        for line in file:
            line = line.strip("\r\n")
            if not line.strip():
                continue
            if len(rows) == limit:
                more = True
                break
            try:
                if kind == "utility":
                    items, _, values = line.split(":")
                    items, values = items.split(sep), [_number(value) for value in values.split(sep)]
                    if len(items) != len(values) or min(values) < 0:
                        raise ValueError
                    rows.append((items, values))
                elif kind == "sequence":
                    rows.append([[item for item in part.split(sep) if item] for part in line.split(":") if part.strip()])
                else:
                    items = [item.strip() for item in line.split(sep) if item.strip()]
                    rows.append((int(items[0]), list(dict.fromkeys(items[1:]))) if kind == "temporal" else
                                list(dict.fromkeys(items)))
            except (ValueError, IndexError):
                raise TeachingError(f"line {len(rows) + 1} is not in the format of a {kind} database") from None
    if not rows:
        raise TeachingError("the data is empty")
    return rows, more


def _number(text):
    value = float(text)
    return int(value) if value.is_integer() else value


def _line(row, kind):
    if kind == "utility":
        return "\t".join(row[0]) + f":{sum(row[1])}:" + "\t".join(map(str, row[1]))
    if kind == "sequence":
        return ":".join("\t".join(itemset) for itemset in row)
    return "\t".join(map(str, [row[0], *row[1]] if kind == "temporal" else row))


def _shown(rows, kind):
    if kind == "utility":
        return table(["No.", "Items with their value"], [
            [number, ", ".join(f"{item} {value}" for item, value in zip(*row))] for number, row in enumerate(rows, 1)])
    if kind == "sequence":
        return table(["Customer", "Events in their order"], [[number, sequenceName(row)]
                                                             for number, row in enumerate(rows, 1)])
    if kind == "temporal":
        return table(["Timestamp", "Items"], [[row[0], ", ".join(row[1])] for row in rows])
    return table(["No.", "Items"], [[number, ", ".join(row)] for number, row in enumerate(rows, 1)])


# ---- computing a lesson

def _taught(topic, algorithm, rows, values):
    if topic == "frequent":
        return {"FPGrowth": _steps.fpgrowth, "Apriori": _steps.apriori, "ECLAT": _steps.eclat}[algorithm](
            rows, values["minSup"])
    if topic == "closed":
        steps, found = _steps.condensed(rows, values["minSup"])
        return steps, found["closed"]
    if topic == "periodic":
        return _steps.periodic(rows, values["minSup"], values["maxPer"])
    if topic == "utility":
        return _steps.utility(rows, values["minUtil"])
    return _steps.sequences(rows, values["minSup"])


def _advised(topic, algorithm, rows):
    """Thresholds that give a readable number of patterns for the user's own data."""
    best = None
    if topic == "utility":
        total = sum(sum(values) for _, values in rows)
        options = [{"minUtil": max(1, math.ceil(total * share / 100))} for share in range(95, 4, -5)]
    elif topic == "periodic":
        last = max(timestamp for timestamp, _ in rows)
        options = [{"minSup": minSup, "maxPer": max(1, math.ceil(last / part))}
                   for part in (5, 4, 3, 2) for minSup in range(max(2, len(rows) // 2), 1, -1)]
    else:
        options = [{"minSup": minSup} for minSup in range(len(rows), min(len(rows), 2) - 1, -1)]
    for values in options:
        try:
            count = len(_taught(topic, algorithm, rows, values)[1])
        except TeachingError:
            break
        if count and (best is None or count <= 15):
            best = values
        if count >= 8:
            break
    if best is None:
        raise TeachingError("this data has no pattern that a lesson could show; choose other data or thresholds")
    return best


def _sequence(key):
    """A pattern of PrefixSpan, written as ``"['a', 'b', ':', 'c', ':']"``, in the form of the steps."""
    pattern, current = [], []
    for item in ast.literal_eval(key) if isinstance(key, str) else key:
        if item == ":":
            pattern.append(tuple(sorted(current)))
            current = []
        else:
            current.append(item)
    return tuple(pattern)


def minedByPAMI(topic, algorithm, rows, values):
    """{pattern: measure or tuple of measures} that the algorithm of PAMI finds in the data of a lesson."""
    entry = TOPICS[topic]["algorithms"][algorithm]
    with tempfile.TemporaryDirectory(prefix="pami-lesson-") as folder:
        database, output = Path(folder) / "database.txt", Path(folder) / "patterns.jsonl"
        database.write_text("".join(_line(row, TOPICS[topic]["database"]) + "\n" for row in rows), encoding="utf-8")
        # the key tells {a, b} from a followed by b, whereas the list of the items does not
        result = _execute.run(entry, database, values, output, timeout=60, keepKeys=True)
        if result["status"] != "ok":
            raise TeachingError(f"{algorithm} of PAMI has not finished: {result.get('message') or result['status']}")
        with open(output, encoding="utf-8") as file:
            found = [json.loads(line) for line in file]
    return {_sequence(row["key"]) if topic == "sequential" else frozenset(row["items"]):
            tuple(row["values"]) if len(row["values"]) > 1 else row["values"][0] for row in found}


def _named(pattern, topic):
    return sequenceName(pattern) if topic == "sequential" else name(pattern)


def _discussion(topic, rows, values, patterns, limits):
    """Sentences on the patterns of this lesson; every number is computed here."""
    size = lambda p: sum(map(len, p)) if topic == "sequential" else len(p)
    longer = [p for p in patterns if size(p) > 1]
    lines = [f"There are {len(patterns)} patterns, {len(longer)} of them with two or more items."]
    if topic in ("frequent", "closed") and longer:
        sets, total = [set(row) for row in rows], len(rows)
        support = lambda p: sum(set(p) <= row for row in sets)
        pair = max((p for p in longer), key=lambda p: (patterns[p], -len(p), sorted(p)))
        expected = total * math.prod(support([item]) / total for item in pair)
        ratio = support(pair) / expected
        lines.append(f"The most frequent combination is {name(pair)}, in {patterns[pair]} of {total} transactions. If the "
                     f"items were independent, one would expect {expected:.2f}. The ratio of the two numbers, the "
                     f"**lift**, is {ratio:.2f}: " + (
                         "they occur together about as often as by chance, so that this frequent pattern is not a "
                         "discovery." if 0.9 <= ratio <= 1.1 else "they occur together more often than by chance." if ratio > 1
                         else "they occur together less often than by chance, although the pattern is frequent!"))
    elif topic == "periodic" and patterns:
        best = min(patterns, key=lambda p: (patterns[p][1], -patterns[p][0], sorted(p)))
        lines.append(f"The most regular pattern is {name(best)}: it occurs {patterns[best][0]} times and never stays "
                     f"away for more than {patterns[best][1]} units of time.")
        often = {item for _, items in rows for item in items if sum(item in row for _, row in rows) >= values["minSup"]}
        lost = sorted(item for item in often if frozenset([item]) not in patterns)
        if lost:
            lines.append(f"{', '.join(lost)} would be frequent, but not regular. An algorithm for frequent patterns would "
                         "not have told you the difference.")
    elif topic == "utility" and patterns:
        best = max(patterns, key=lambda p: (patterns[p], sorted(p)))
        times = sum(best <= set(items) for items, _ in rows)
        lines.append(f"The most valuable pattern is {name(best)} with a utility of {patterns[best]}, although it occurs in "
                     f"only {times} of {len(rows)} transactions.")
        low = [p for p in patterns if len(p) > 1 and all(frozenset([item]) not in patterns for item in p)]
        if low:
            lines.append(f"No single item of {name(low[0])} reaches {values['minUtil']}, but together they do. This is why "
                         "the search may not stop at a low utility.")
    elif topic == "sequential":
        ordered = [p for p in patterns if len(p) > 1]
        if ordered:
            best = max(ordered, key=lambda p: (patterns[p], len(p), p))
            turned = tuple(reversed(best))
            backwards = sum(_steps._end(row, turned) is not None for row in rows)
            lines.append(f"{sequenceName(best)} occurs in {patterns[best]} of {len(rows)} sequences, and the reverse order "
                         f"{sequenceName(turned)} in {backwards}. A set of items would hide this difference.")
    return "\n\n".join(lines) + "\n\n**Be careful:**\n\n" + "\n".join(f"- {limit}" for limit in limits)


class Lesson(dict):
    """A lesson: ``title``, ``topic``, ``level``, ``algorithm``, ``values`` (the thresholds), ``agrees`` (whether PAMI
    finds the patterns of the shown steps) and ``steps``, a list of ``{'title', 'text'}`` in Markdown."""

    def markdown(self):
        """The whole lesson as Markdown."""
        return f"# {self['title']}\n\n" + "\n\n".join(f"## {number}. {step['title']}\n\n{step['text']}"
                                                         for number, step in enumerate(self["steps"], 1)) + "\n"

    def save(self, path):
        """Write the lesson to a file; its suffix gives the format: ``.md``, ``.docx``, ``.html`` or ``.ipynb``."""
        from PAMI.agent.teaching._export import save

        return save(path, self.markdown(), code=self["code"], title=self["title"])


def teach(topic, level="beginner", database=None, sep="\t", algorithm=None, **thresholds):
    """Make a lesson on one of five topics, with every step computed on a small database.

    Parameters
    ----------
    topic : str
        ``'frequent'``, ``'closed'``, ``'periodic'``, ``'utility'`` or ``'sequential'``.
    level : str, default='beginner'
        ``'beginner'``, ``'intermediate'`` (the reason why the search is complete) or ``'advanced'`` (definitions and
        proofs).
    database : str or None, default=None
        The user's own data in the format of PAMI for this topic; its first 20 transactions are used. None takes the
        example of the lesson.
    sep : str, default=tab
        The separator of the items in ``database``.
    algorithm : str or None, default=None
        For frequent patterns ``'FPGrowth'`` (the default), ``'Apriori'`` or ``'ECLAT'``.
    **thresholds : int or float
        ``minSup``, ``maxPer`` or ``minUtil``. Without them, a value is chosen that gives a readable number of patterns.

    Returns
    -------
    Lesson
        The lesson; ``print(lesson.markdown())`` shows it, and ``lesson.save('lesson.docx')`` writes a handout.

    Raises
    ------
    TeachingError
        If the topic, the level, the data or a threshold does not suit a lesson.

    Examples
    --------
    >>> from PAMI.agent import teach
    >>> lesson = teach("periodic", level="intermediate")
    >>> lesson["title"], lesson["values"], lesson["agrees"]
    ('Periodic-frequent patterns', {'minSup': 3, 'maxPer': 2}, True)
    >>> [step["title"] for step in lesson["steps"]][3:5]
    ['Note when every item occurs', 'Combine the regular items']
    """
    key = topicOf(topic)
    facts, level = TOPICS[key], levelOf(level)
    short = {"".join(c for c in known.lower() if c.isalnum()): known for known in facts["algorithms"]}
    wanted = "".join(c for c in str(algorithm or next(iter(short))).lower() if c.isalnum())
    if wanted not in short:
        raise TeachingError(f"the lesson on {key} patterns shows {' or '.join(facts['algorithms'])}, not {algorithm!r}")
    algorithm, kind = short[wanted], facts["database"]
    unknown = sorted(set(thresholds) - set(facts["thresholds"]))
    if unknown:
        raise TeachingError(f"{', '.join(unknown)} is no threshold of this lesson; it has {', '.join(facts['thresholds'])}")
    rows, more = (facts["rows"], False) if database is None else readRows(database, kind, sep)
    values = dict(facts["values"] if database is None else {}, **thresholds)
    if len(values) < len(facts["thresholds"]):
        values = dict(_advised(key, algorithm, rows), **values)
    for threshold, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0 or (
                threshold in ("minSup", "maxPer") and not isinstance(value, int)):
            raise TeachingError(f"{threshold} must be a {'whole ' if threshold in ('minSup', 'maxPer') else ''}number above 0")
    steps, patterns = _taught(key, algorithm, rows, values)
    found = minedByPAMI(key, algorithm, rows, values)
    agrees = found == patterns

    definitions = "\n".join(f"- **{term}:** {text}." for term, text in facts["definitions"])
    if level != "beginner":
        definitions += "\n\n" + facts["idea"]
    if level == "advanced":
        definitions += "\n\n" + facts["formal"]
    given = ", ".join(f"{threshold} = {value}" for threshold, value in values.items())
    code = (f"from {facts['algorithms'][algorithm].rsplit('.', 1)[0]} import {algorithm}\n\n"
            f"rows = {[_line(row, kind) for row in rows]!r}\n"
            "with open('database.txt', 'w', encoding='utf-8') as file:\n    file.write('\\n'.join(rows) + '\\n')\n\n"
            f"miner = {algorithm}('database.txt', {', '.join(f'{k}={v}' for k, v in values.items())}, sep='\\t')\n"
            "miner.mine()\nprint(miner.getPatternsAsDataFrame())")
    measures = {"periodic": ["Support", "Periodicity"], "utility": ["Utility"]}.get(key, ["Support"])
    listed = table(["Pattern", *measures], [
        [_named(p, key), *(m if isinstance(m, tuple) else [m])] for p, m in sorted(found.items(), key=lambda pair: (
            sum(map(len, pair[0])) if key == "sequential" else len(pair[0]), _named(pair[0], key)))]) if found else \
        "No pattern satisfies the thresholds."
    kinds = "closed patterns" if key == "closed" else "patterns"
    verdict = (f"PAMI's {algorithm} finds the same {len(found)} {kinds} as the steps above, with the same numbers."
               if agrees else f"**Attention:** PAMI's {algorithm} does not find the same patterns as the steps above. Do "
               "not rely on this lesson, and please report the data at https://github.com/UdayLab/PAMI/issues.")
    lesson = Lesson(topic=key, title=facts["title"], level=level, algorithm=algorithm, values=values, agrees=agrees,
                    code=code)
    lesson["steps"] = [
        {"title": "Why does it matter?", "text": facts["why"]},
        {"title": "The words you need", "text": definitions},
        {"title": "The data", "text": ("" if database is None else f"This is your data{', its first ' + str(len(rows)) + ' transactions' if more else ''}. ")
         + f"We look for patterns with {given}.\n\n" + _shown(rows, kind)
         + "\n\nTry it with a pencil first: which patterns do you see?"},
        *steps,
        {"title": "Run it with PAMI", "text": f"```python\n{code}\n```\n\n{listed}\n\n{verdict}"},
        {"title": "What does the result say?", "text": _discussion(key, rows, values, found, facts["limits"])}]
    return lesson
