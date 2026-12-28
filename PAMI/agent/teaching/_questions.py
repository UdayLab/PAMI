"""Questions and answers in nine formats, made and marked by PAMI, or written by a language model and checked by PAMI.

The questions on the five topics are computed from small random databases, so that their answers are right and new ones
can be made at any time. A question that a language model writes from a document must quote the place that supports its
answer; PAMI accepts it only if the document really holds the quotation.
"""

import random
import re
import unicodedata
from fractions import Fraction

from PAMI.agent._providers import validate
from PAMI.agent.teaching import _steps
from PAMI.agent.teaching._lessons import LEVELS, TOPICS, levelOf, topicOf
from PAMI.agent.teaching._steps import TeachingError, name, sequenceName, table

#: The formats: the name for the reader and what the answer is.
KINDS = {
    "choice": ("Multiple choice, one answer", "the index of the right option, from 0"),
    "choices": ("Multiple choice, several answers", "the list of the indices of all right options, from 0"),
    "truefalse": ("True or false", "true or false"),
    "blank": ("Fill in the blank", "the list of accepted words for the gap, which is written ___ in the prompt"),
    "match": ("Match the following", "for every entry of left, the index of its partner in right"),
    "order": ("Put in order", "the indices of the options in the right order"),
    "number": ("Calculate", "a number"),
    "short": ("Short answer", "the list of accepted short answers"),
    "open": ("Question and answer", "a model answer in one to five sentences")}

SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["kind", "prompt", "answer", "explanation"],
    "properties": {
        "kind": {"type": "string", "enum": list(KINDS)}, "prompt": {"type": "string"},
        "options": {"type": "array", "items": {"type": "string"}, "description": "For choice, choices and order."},
        "left": {"type": "array", "items": {"type": "string"}, "description": "For match."},
        "right": {"type": "array", "items": {"type": "string"}, "description": "For match."},
        "answer": {"description": "; ".join(f"{kind}: {what}" for kind, (_, what) in KINDS.items())},
        "explanation": {"type": "string", "description": "Why the answer is right, in one or two sentences."},
        "concept": {"type": "string", "description": "What it practises, in one to four words, such as 'support'."},
        "source": {"type": "object", "additionalProperties": False, "required": ["document", "quote"], "properties": {
            "document": {"type": "string", "description": "The id of the document, such as B1."},
            "quote": {"type": "string", "description": "The words of the document that support the answer, copied "
                                                       "exactly: one sentence or a part of it."}}}}}

_ITEMS = ("bread", "milk", "butter", "jam", "tea", "eggs")


# ---- computed questions

def _listed(numbers):
    return ", ".join(map(str, numbers)) or "none"


class _Maker:
    """Questions on one topic from fresh small databases. Every method returns the fields of a question."""

    def __init__(self, topic, level, rng):
        self.topic, self.level, self.rng = topic, LEVELS.index(level), rng
        self.items = list(_ITEMS[:4 + (self.level > 0)])

    def _rows(self, count=None):
        rng, count = self.rng, count or 5 + self.level
        weights = [0.85, 0.65, 0.5, 0.35, 0.3]
        rows = []
        while len(rows) < count:
            row = [item for item, weight in zip(self.items, weights) if rng.random() < weight]
            if row:
                rows.append(row)
        return rows

    def _data(self):
        """A database with at least three patterns: (data as text, patterns, thresholds as text, rows, values)."""
        rng = self.rng
        for _ in range(500):
            rows, values = self._rows(), {"minSup": rng.choice([2, 3])}
            if self.topic in ("frequent", "closed"):
                found = _steps.frequentSets(rows, values["minSup"])
                shown = table(["No.", "Items"], [[n, ", ".join(row)] for n, row in enumerate(rows, 1)])
            elif self.topic == "periodic":
                moments = sorted(rng.sample(range(1, len(rows) + 4), len(rows)))
                rows, values["maxPer"] = list(zip(moments, rows)), rng.choice([2, 3])
                found = _steps.periodic(rows, values["minSup"], values["maxPer"])[1]
                shown = table(["Timestamp", "Items"], [[t, ", ".join(row)] for t, row in rows])
            elif self.topic == "utility":
                rows = [(row, [rng.randint(1, 9) for _ in row]) for row in rows]
                values = {"minUtil": rng.choice([20, 25, 30])}
                found = _steps.utility(rows, values["minUtil"])[1]
                shown = table(["No.", "Items with their value"], [
                    [n, ", ".join(f"{i} {v}" for i, v in zip(*row))] for n, row in enumerate(rows, 1)])
            else:
                rows = [[sorted(rng.sample(self.items[:4], rng.choice([1, 1, 2]))) for _ in range(rng.choice([2, 3]))]
                        for _ in range(4 + self.level)]
                found = _steps.sequences(rows, values["minSup"])[1]
                shown = table(["Customer", "Events in their order"], [[n, sequenceName(row)]
                                                                     for n, row in enumerate(rows, 1)])
            if 3 <= len(found) <= 25 and any(self._size(p) > 1 for p in found):
                return shown, found, ", ".join(f"{k} = {v}" for k, v in values.items()), rows, values
        raise TeachingError("no suitable example was found")

    def _size(self, pattern):
        return sum(map(len, pattern)) if self.topic == "sequential" else len(pattern)

    def _name(self, pattern):
        return sequenceName(pattern) if self.topic == "sequential" else name(pattern)

    def _measure(self, rows, pattern):
        """The measure that is asked for, its name and how it is found."""
        if self.topic == "periodic":
            times = [t for t, row in rows if pattern <= set(row)]
            gaps = _steps.periods(times, rows[-1][0])
            return max(gaps), "periodicity", f"it occurs at {_listed(times)}, which gives the gaps {_listed(gaps)}; the largest is {max(gaps)}"
        if self.topic == "utility":
            parts = [sum(v for i, v in zip(*row) if i in pattern) for row in rows if pattern <= set(row[0])]
            return sum(parts), "utility", f"its values in the transactions that hold it are {_listed(parts)}, together {sum(parts)}"
        held = [n for n, row in enumerate(rows, 1) if (
            _steps._end(row, pattern) is not None if self.topic == "sequential" else pattern <= set(row))]
        kind = "sequences" if self.topic == "sequential" else "transactions"
        return len(held), "support", f"the {kind} that hold it are {_listed(held)}"

    def number(self):
        shown, found, _, rows, _ = self._data()
        pattern = self.rng.choice([p for p in found if self._size(p) == 2] or [p for p in found if self._size(p) > 1])
        value, measure, why = self._measure(rows, pattern)
        return dict(prompt=f"What is the {measure} of {self._name(pattern)}?\n\n{shown}", answer=value,
                    explanation=f"The {measure} is {value}: {why}.", concept=measure)

    def choice(self):
        shown, found, given, rows, _ = self._data()
        rng, title = self.rng, TOPICS[self.topic]["title"].lower().removesuffix("s")
        if self.topic == "closed":
            closed = [p for p in found if not any(p < q and found[p] == found[q] for q in found)]
            others = [p for p in found if p not in closed]
            if len(others) < 2:
                return self.choice()
            right, wrong = rng.choice(closed), rng.sample(others, min(3, len(others)))
            question, why = f"Which pattern is **closed**, with {given}?", "no larger pattern has the same support"
        else:
            candidates = self._candidates(rows)
            wrong = [p for p in candidates if p not in found]
            if len(wrong) < 2:
                return self.choice()
            right, wrong = rng.choice([p for p in found if self._size(p) > 1]), rng.sample(wrong, min(3, len(wrong)))
            question = f"Which one is a {title}, with {given}?"
            value, measure, _ = self._measure(rows, right)
            why = f"its {measure} is {value}" + (", and it occurs often enough" if self.topic == "periodic" else "")
        options = [right, *wrong]
        rng.shuffle(options)
        return dict(prompt=f"{question}\n\n{shown}", options=[self._name(p) for p in options], answer=options.index(right),
                    explanation=f"{self._name(right)} is right: {why}.", concept=title)

    def _candidates(self, rows):
        from itertools import combinations

        if self.topic == "sequential":
            return [((a,), (b,)) for a in self.items[:4] for b in self.items[:4] if a != b]
        return [frozenset(c) for size in (1, 2, 3) for c in combinations(self.items, size)]

    def choices(self):
        shown, found, given, rows, _ = self._data()
        size = 1 if self.topic == "sequential" else 2
        pool = [p for p in self._candidates(rows) if self._size(p) == max(2, size)]
        options = self.rng.sample(pool, min(5, len(pool)))
        right = [index for index, p in enumerate(options) if p in found]
        if not right or len(right) == len(options):
            return self.choices()
        title = "frequent patterns" if self.topic == "closed" else TOPICS[self.topic]["title"].lower()
        listed = ", ".join(self._name(options[index]) for index in right)
        return dict(prompt=f"Which of these are {title}, with {given}? Mark all.\n\n{shown}",
                    options=[self._name(p) for p in options], answer=right,
                    explanation=f"These satisfy the thresholds: {listed}.", concept=title.removesuffix("s"))

    def match(self):
        shown, found, _, rows, _ = self._data()
        chosen, values = [], []
        for pattern in self.rng.sample(sorted(found, key=self._name), len(found)):
            value, measure, _ = self._measure(rows, pattern)
            if value not in values and len(chosen) < 4:
                chosen.append(pattern)
                values.append(value)
        if len(chosen) < 2:
            return self.match()
        right = sorted(values)
        return dict(prompt=f"Match every pattern with its {measure}.\n\n{shown}", left=[self._name(p) for p in chosen],
                    right=[str(value) for value in right], answer=[right.index(value) for value in values],
                    explanation="; ".join(f"{self._name(p)}: {v}" for p, v in zip(chosen, values)) + ".", concept=measure)

    def matchTerms(self):
        definitions = [(term, text) for term, text in TOPICS[self.topic]["definitions"] if term != "Superset"]
        chosen = self.rng.sample(definitions, min(4, len(definitions)))
        right = [text.replace("**", "") for _, text in chosen]
        self.rng.shuffle(right)
        return dict(prompt="Match every term with its meaning.", left=[term for term, _ in chosen], right=right,
                    answer=[right.index(text.replace("**", "")) for _, text in chosen],
                    explanation="These are the definitions of the lesson.", concept="definitions")

    def written(self, kind):
        """A question of the fixed collection of the topic."""
        known = [item for item in _WRITTEN[self.topic] if item[0] == kind and item[1] <= self.level]
        _, _, concept, prompt, answer, explanation, *options = self.rng.choice(known)
        question = dict(prompt=prompt, answer=answer, explanation=explanation, concept=concept)
        if kind == "order":
            right = list(options[0])
            shuffled = self.rng.sample(right, len(right))
            if shuffled == right:
                shuffled.reverse()
            question.update(options=shuffled, answer=[shuffled.index(step) for step in right])
        return question

    def make(self, kind):
        if kind == "match" and self.rng.random() < 0.5:
            question = self.matchTerms()
        elif kind in ("number", "choice", "choices", "match"):
            question = getattr(self, kind)()
        else:
            question = self.written(kind)
        return dict({"kind": kind, "topic": self.topic, "computed": True}, **question)


# (format, least level, concept, prompt, answer, explanation[, steps in their order])
_WRITTEN = {
    "frequent": [
        ("truefalse", 0, "anti-monotonicity", "A pattern can have a higher support than one of its parts.", False,
         "Every transaction that holds the pattern also holds its parts, so that a part occurs at least as often."),
        ("truefalse", 0, "minSup", "Lowering minSup can only add patterns, never remove one.", True,
         "Every pattern that reached the higher threshold also reaches the lower one."),
        ("truefalse", 0, "interpretation", "If {bread, milk} is frequent, buying bread causes people to buy milk.", False,
         "The support says that they occur together. It says nothing about the cause."),
        ("truefalse", 1, "lift", "A pattern with a high support always has a lift above 1.", False,
         "If each item is in almost every transaction, the items occur together often by chance alone."),
        ("blank", 0, "support", "The number of transactions that hold all items of a pattern is its ___.",
         ["support", "support count", "frequency"], "This is the definition of the support."),
        ("blank", 0, "minSup", "A pattern is frequent if its support is at least ___.",
         ["minSup", "minimum support", "the minimum support"], "minSup is the threshold that the user chooses."),
        ("blank", 1, "FP-growth", "FP-growth stores the transactions in a ___, in which equal beginnings share a branch.",
         ["tree", "FP-tree", "prefix tree", "prefix-tree"], "The FP-tree is a prefix tree with a count in every node."),
        ("short", 0, "ECLAT", "Which algorithm notes for every item the list of its transactions and intersects these lists?",
         ["ECLAT"], "ECLAT uses this vertical form of the data."),
        ("short", 1, "Apriori", "Which algorithm reads the whole data once for every pattern length?", ["Apriori"],
         "Apriori counts the candidates with one item, then those with two items, and so on."),
        ("order", 0, "FP-growth", "Put the steps of FP-growth in the right order.", None,
         "The order of the items must be known before the tree is built, and the tree before it is searched.",
         ["Count the items", "Remove the rare items and sort the others", "Build the tree", "Search the tree from the "
          "least frequent item upwards"]),
        ("order", 0, "Apriori", "Put the steps of one round of Apriori in the right order.", None,
         "Candidates are checked by their parts first, since this needs no reading of the data.",
         ["Join the frequent patterns of the last round", "Remove candidates with an infrequent part",
          "Count the remaining candidates in the data", "Keep those that reach minSup"]),
        ("open", 0, "anti-monotonicity", "Why does an algorithm never look at a pattern that has an infrequent part?",
         "A pattern occurs only where all its parts occur, so that its support is at most that of every part. If a part is "
         "below minSup, the pattern is below it too.", "This property is called anti-monotonicity."),
        ("open", 0, "interpretation", "Bread is in 95 of 100 receipts. Why is the frequent pattern {bread, milk} perhaps not "
         "interesting?", "Bread is with nearly every product, so that it is with milk often by chance alone. One should "
         "compare the support with the value expected for independent items, for example by the lift.",
         "Frequent and interesting are two different things.")],
    "closed": [
        ("truefalse", 0, "maximal", "Every maximal pattern is closed.", True,
         "It has no frequent superset at all, and so none with the same support."),
        ("truefalse", 0, "closed", "Every closed pattern is maximal.", False,
         "A closed pattern may have a frequent superset, as long as the support of that one is smaller."),
        ("truefalse", 1, "recovery", "From the closed patterns one can recover the support of every frequent pattern.", True,
         "It is the largest support among the closed patterns that contain it."),
        ("truefalse", 1, "recovery", "From the maximal patterns one can recover the support of every frequent pattern.", False,
         "They only tell which patterns are frequent."),
        ("blank", 0, "closed", "A frequent pattern without a superset of the same support is called ___.",
         ["closed", "a closed pattern", "closed pattern"], "This is the definition."),
        ("blank", 0, "maximal", "A frequent pattern without any frequent superset is called ___.",
         ["maximal", "a maximal pattern", "maximal pattern"], "This is the definition."),
        ("short", 0, "size", "Which set is never larger: the closed or the maximal patterns?",
         ["maximal", "the maximal", "maximal patterns", "the maximal patterns"], "Every maximal pattern is closed."),
        ("order", 0, "size", "Order these sets of patterns from the largest to the smallest.", None,
         "Every maximal pattern is closed, and every closed pattern is frequent.",
         ["all frequent patterns", "closed frequent patterns", "maximal frequent patterns"]),
        ("open", 0, "choice of patterns", "When would you use closed instead of maximal patterns?",
         "When the supports of the smaller patterns are needed, for example to compute rules, since the closed patterns "
         "keep them and the maximal patterns lose them.", "Maximal patterns are shorter to read but keep less.")],
    "periodic": [
        ("truefalse", 0, "periodicity", "Two patterns with the same support always have the same periodicity.", False,
         "The support counts the occurrences; the periodicity looks at the gaps between them."),
        ("truefalse", 0, "anti-monotonicity", "Adding an item to a pattern can make its periodicity smaller.", False,
         "The longer pattern occurs at some of the timestamps only, so that its gaps can only grow."),
        ("truefalse", 0, "maxPer", "A larger maxPer can only add patterns.", True,
         "Every pattern whose largest gap was accepted before is still accepted."),
        ("blank", 0, "periodicity", "The periodicity of a pattern is its ___ gap.", ["largest", "longest", "maximum",
         "maximal", "biggest"], "One single long gap decides."),
        ("blank", 0, "maxPer", "The largest gap that the user accepts is called ___.", ["maxPer", "maximum periodicity",
         "the maximum periodicity"], "This is the second threshold beside minSup."),
        ("short", 0, "data", "What must be known for every transaction, beside its items?", ["timestamp", "time", "the time",
         "the timestamp", "its time", "its timestamp", "when it happened"], "Without the time there are no gaps."),
        ("order", 0, "computation", "Put the steps for the periodicity of a pattern in the right order.", None,
         "The gaps follow from the timestamps, and the periodicity from the gaps.",
         ["Find the timestamps of the pattern", "Add time 0 and the last timestamp of the data", "Compute the gaps between "
          "neighbours", "Take the largest gap"]),
        ("open", 0, "interpretation", "Give an example of a pattern that is frequent but not periodic, and say why a shop "
         "should know the difference.", "Christmas decorations are sold often, but only in December. They need stock for a "
         "few weeks, whereas a product that is sold regularly needs stock all year.",
         "Any pattern with many occurrences in a short time is an example.")],
    "utility": [
        ("truefalse", 0, "utility", "A pattern that occurs only once can be a high-utility pattern.", True,
         "The utility adds up values. One valuable transaction can be enough."),
        ("truefalse", 0, "anti-monotonicity", "Adding an item to a pattern always lowers its utility.", False,
         "The pattern may occur less often, but each occurrence is worth more."),
        ("truefalse", 0, "TWU", "The TWU of a pattern is never smaller than its utility.", True,
         "It counts the whole transactions, of which the pattern is a part."),
        ("blank", 1, "TWU", "A branch of the search may be left out if its ___ is smaller than minUtil.",
         ["TWU", "transaction-weighted utility", "transaction weighted utility"], "The utility itself gives no such right."),
        ("blank", 0, "minUtil", "The smallest utility that the user accepts is called ___.", ["minUtil", "minimum utility",
         "the minimum utility"], "It takes the place of minSup."),
        ("short", 0, "measure", "Which measure replaces the support when items have different values?", ["utility",
         "the utility"], "The utility adds up values instead of counting transactions."),
        ("order", 0, "search", "Put the steps in the right order.", None,
         "The bound needs the transaction utilities, and the search needs the bound.",
         ["Add up the value of every transaction", "Compute the TWU of every item", "Remove items whose TWU is below "
          "minUtil", "Compute the exact utility of the remaining patterns"]),
        ("open", 0, "anti-monotonicity", "Why can the search not simply stop when the utility of a pattern is below minUtil?",
         "Because the utility can rise when an item is added. A longer pattern may still reach minUtil. An upper bound that "
         "never rises, such as the TWU, is needed.", "The lesson shows items that are too small alone but not together.")],
    "sequential": [
        ("truefalse", 0, "order", "<{tent} {stove}> and <{stove} {tent}> always have the same support.", False,
         "The order of the events matters."),
        ("truefalse", 0, "containment", "A pattern is contained in a sequence only if its events follow each other directly.",
         False, "Other events may lie between them."),
        ("truefalse", 0, "support", "If a customer repeats a pattern three times, this customer adds 3 to its support.", False,
         "Every sequence counts once."),
        ("blank", 0, "order", "In contrast to a frequent itemset, a sequential pattern takes the ___ of the events into "
         "account.", ["order", "sequence", "time order", "chronological order"], "First a tent and then a stove is not the "
         "reverse."),
        ("blank", 1, "PrefixSpan", "What follows a prefix in all sequences is called its ___ database.",
         ["projected", "projection"], "PrefixSpan searches only there."),
        ("short", 0, "PrefixSpan", "Which algorithm of the lesson extends a pattern by what comes after it?", ["PrefixSpan"],
         "It extends prefixes."),
        ("order", 0, "PrefixSpan", "Put the steps of PrefixSpan in the right order.", None,
         "Each frequent beginning is followed into its own, smaller data.",
         ["Count the items", "Take a frequent item as the beginning", "Keep only what follows it in every sequence",
          "Search for frequent continuations there"]),
        ("open", 0, "interpretation", "Name a question that sequential patterns can answer and frequent itemsets cannot.",
         "Any question about the order, for example what customers typically buy after a tent, or which alarms come before a "
         "machine fails.", "Itemsets do not know what came first.")]}


class Quiz(dict):
    """A quiz: ``title`` and ``questions``. A question has ``kind``, ``prompt``, ``answer``, ``explanation`` and
    ``concept``, and, depending on its format, ``options`` or ``left`` and ``right``."""

    def markdown(self, solutions=False):
        """The questions as Markdown, or the solutions."""
        lines = [f"# {self['title']}" + (": solutions" if solutions else "")]
        for number, question in enumerate(self["questions"], 1):
            head = f"## Question {number} ({KINDS[question['kind']][0].lower()})"
            lines.append(f"{head}\n\n" + (solution(question) if solutions else asked(question)))
        return "\n\n".join(lines) + "\n"

    def save(self, path, solutions=False):
        """Write the questions, or with ``solutions`` the solutions, to ``.md``, ``.docx``, ``.html`` or ``.ipynb``; the
        format ``.gift`` holds both and can be imported into Moodle and other learning platforms."""
        from PAMI.agent.teaching._export import gift, save

        if str(path).lower().endswith(".gift"):
            from pathlib import Path

            Path(path).write_text(gift(self), encoding="utf-8")
            return Path(path)
        return save(path, self.markdown(solutions), title=self["title"])

    def grade(self, answers):
        """Mark a list of answers, one for each question, None for one that is left out; see :func:`mark`."""
        if len(answers) != len(self["questions"]):
            raise TeachingError(f"the quiz has {len(self['questions'])} questions, not {len(answers)}")
        return [mark(question, answer) for question, answer in zip(self["questions"], answers)]


def _letter(index):
    return chr(ord("a") + index)


def asked(question):
    """A question for paper: the prompt, the options with letters, and room for the answer."""
    text, kind = question["prompt"], question["kind"]
    if kind == "match":
        rows = max(len(question["left"]), len(question["right"]))
        cells = [[f"{i + 1}. {question['left'][i]}" if i < len(question["left"]) else "",
                  f"{_letter(i)}) {question['right'][i]}" if i < len(question["right"]) else ""] for i in range(rows)]
        return f"{text}\n\n" + table(["Left", "Right"], cells)
    if kind == "truefalse":
        return f"{text}\n\n- a) True\n- b) False"
    return text + ("\n\n" + "\n".join(f"- {_letter(i)}) {option}" for i, option in enumerate(question["options"]))
                   if question.get("options") else "")


def answerText(question):
    """The right answer in words."""
    kind, answer = question["kind"], question["answer"]
    if kind == "choice":
        return f"{_letter(answer)}) {question['options'][answer]}"
    if kind == "choices":
        return "; ".join(f"{_letter(i)}) {question['options'][i]}" for i in answer)
    if kind == "truefalse":
        return "True" if answer else "False"
    if kind == "match":
        return "; ".join(f"{i + 1}{_letter(j)}: {question['left'][i]} - {question['right'][j]}"
                         for i, j in enumerate(answer))
    if kind == "order":
        return " → ".join(f"{_letter(i)}) {question['options'][i]}" for i in answer)
    if kind in ("blank", "short"):
        return answer[0] + (f" (also: {', '.join(answer[1:])})" if answer[1:] else "")
    return str(answer)


def solution(question):
    """The right answer, the explanation and, if there is one, the place in the document."""
    source = question.get("source")
    return (f"**Answer:** {answerText(question)}\n\n{question['explanation']}"
            + (f"\n\nSource: {source.get('name', source['document'])}, {source['place']}: \"{source['quote']}\""
               if source else "")).strip()


def quiz(topic, questions=5, formats=None, level="beginner", seed=None, focus=()):
    """Make a quiz on one of the five topics, with computed answers.

    Parameters
    ----------
    topic : str
        The topic, as in :func:`teach`.
    questions : int, default=5
        How many questions, at most 50.
    formats : list of str or None, default=None
        Which formats, in turn: ``'choice'``, ``'choices'``, ``'truefalse'``, ``'blank'``, ``'match'``, ``'order'``,
        ``'number'``, ``'short'`` and ``'open'``. None mixes all of them.
    level : str, default='beginner'
        ``'beginner'``, ``'intermediate'`` or ``'advanced'``: larger data and harder ideas.
    seed : int or None, default=None
        The same seed gives the same quiz; None gives a new one each time.
    focus : iterable of str, default=()
        Concepts to practise first, such as those that a learner has got wrong.

    Returns
    -------
    Quiz
        The quiz. ``quiz.save('quiz.docx')`` writes the questions, ``quiz.save('solutions.docx', solutions=True)`` the
        solutions, and ``quiz.save('quiz.gift')`` a file for Moodle.

    Raises
    ------
    TeachingError
        If the topic, a format, the level or the number is unknown or out of range.

    Examples
    --------
    >>> from PAMI.agent import quiz
    >>> test = quiz("frequent", questions=3, formats=["number", "truefalse", "blank"], seed=1)
    >>> [question["kind"] for question in test["questions"]]
    ['number', 'truefalse', 'blank']
    >>> [result["right"] for result in test.grade([test["questions"][0]["answer"], None, "SUPPORT"])][:2]
    [True, False]
    """
    key, level = topicOf(topic), levelOf(level)
    formats = checkFormats(formats)
    if isinstance(questions, bool) or not isinstance(questions, int) or not 1 <= questions <= 50:
        raise TeachingError("a quiz has 1 to 50 questions")
    rng = random.Random(seed)
    maker, made, seen = _Maker(key, level, rng), [], set()
    if formats is None:
        kinds = []
        while len(kinds) < questions:
            kinds += rng.sample(list(KINDS), len(KINDS))
    else:
        kinds = [formats[index % len(formats)] for index in range(questions)]
    for kind in kinds[:questions]:
        fallback = None
        for attempt in range(40):
            question = maker.make(kind)
            if question["prompt"] in seen:
                continue
            fallback = question
            if attempt > 15 or not focus or question["concept"] in focus:
                break
        if fallback is None:                                           # every written question of this format is used
            fallback = next((q for q in (maker.make(k) for k in ("number", "choice", "match") * 20)
                             if q["prompt"] not in seen), None)
        if fallback is None:
            break
        seen.add(fallback["prompt"])
        made.append(fallback)
    return Quiz(title=f"Quiz: {TOPICS[key]['title']}", topic=key, level=level, questions=made)


def checkFormats(formats):
    if not formats:
        return None
    formats = [formats] if isinstance(formats, str) else list(formats)
    names = {"mcq": "choice", "multiplechoice": "choice", "true/false": "truefalse", "qa": "open", "q&a": "open",
             "fill": "blank", "fillintheblanks": "blank", "matching": "match", "calculate": "number"}
    formats = [names.get(str(kind).lower(), str(kind).lower()) for kind in formats]
    unknown = [kind for kind in formats if kind not in KINDS]
    if unknown:
        raise TeachingError(f"there is no format {', '.join(unknown)[:60]!r}; the formats are {', '.join(KINDS)}")
    return formats


# ---- questions of a language model

def checked(questions, library=None):
    """Check questions that a language model has written.

    Returns
    -------
    tuple of (list of dict, list of str)
        The questions that can be used, and the reasons why the others cannot. If there are documents in ``library``,
        every question must quote one of them, and the quotation must be there.
    """
    good, problems = [], []
    for number, question in enumerate(questions, 1):
        found = validate(question, SCHEMA) or _problems(question)
        source = question.get("source") if isinstance(question, dict) else None
        if not found and library is not None and library.documents:
            if not source:
                found = ["the source is missing: name the document and quote the words that support the answer"]
            else:
                place = library.holds(source["document"], source["quote"])
                if place is None:
                    found = [f"document {source['document'][:20]} does not hold the quotation; copy one sentence exactly"]
                else:
                    source = dict(source, place=place, name=library.documents[source["document"]]["name"])
        elif not found:
            source = None
        if found:
            problems.append(f"question {number}: " + "; ".join(found))
        else:
            good.append(dict({"concept": "document"}, **{k: v for k, v in question.items() if k != "source"},
                             computed=False, **({"source": source} if source else {})))
    return good, problems


def _index(value, items):
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(items)


def _repeated(options):
    return len({" ".join(option.split()).casefold() for option in options}) < len(options)


def _problems(question):
    kind, answer = question["kind"], question["answer"]
    options, left, right = (question.get(key) or [] for key in ("options", "left", "right"))
    if not question["prompt"].strip():
        return ["the prompt is empty"]
    if kind in ("choice", "choices", "order"):
        if not 2 <= len(options) <= 10 or _repeated(options):
            return ["it needs 2 to 10 different options"]
        if kind == "choice":
            return [] if _index(answer, options) else ["answer must be the index of one option"]
        if not isinstance(answer, list) or not answer or not all(_index(i, options) for i in answer) or \
                len(set(answer)) < len(answer) or kind == "order" and len(answer) < len(options):
            return ["answer must list the indices of " + ("all options in the right order" if kind == "order" else
                                                          "all right options")]
    elif kind == "truefalse":
        return [] if isinstance(answer, bool) else ["answer must be true or false"]
    elif kind == "match":
        if not 2 <= len(left) <= 10 or len(right) < len(left) or _repeated(right):
            return ["it needs 2 to 10 entries in left and at least as many different ones in right"]
        if not isinstance(answer, list) or len(answer) != len(left) or not all(_index(i, right) for i in answer) \
                or len(set(answer)) < len(answer):
            return ["answer must name one entry of right for every entry of left, each once"]
    elif kind in ("blank", "short"):
        if kind == "blank" and question["prompt"].count("___") != 1:
            return ["the prompt must hold one gap, written ___"]
        if not isinstance(answer, list) or not answer or not all(isinstance(a, str) and _plain(a) for a in answer):
            return ["answer must be a list of accepted answers"]
    elif kind == "number":
        return [] if isinstance(answer, (int, float)) and not isinstance(answer, bool) else ["answer must be a number"]
    elif not isinstance(answer, str) or not answer.strip():
        return ["answer must be a model answer"]
    return []


# ---- marking

def _plain(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return re.sub(r"^(?:the|an?) ", "", " ".join(re.sub(r"[^\w.+-]|-", " ", text).split()).strip(" ."))


def mark(question, answer):
    """Mark an answer.

    Returns
    -------
    dict
        ``right`` (True, False, or None for an open question, which the learner compares with the model answer),
        ``points`` between 0 and 1, and ``solution``, the right answer with its explanation.
    """
    kind, wanted = question["kind"], question["answer"]
    points = 0.0
    if answer is None or answer == "" or answer == []:
        points = 0.0
    elif kind == "open":
        return {"right": None, "points": None, "solution": solution(question)}
    elif kind in ("blank", "short"):
        points = float(_plain(answer) in {_plain(option) for option in wanted})
    elif kind == "number":
        try:
            given = float(Fraction(str(answer).strip().replace(",", ".")))
            points = float(abs(given - wanted) <= (0 if float(wanted).is_integer() else max(0.005, abs(wanted) * 0.005)))
        except (ValueError, ZeroDivisionError, OverflowError):
            points = 0.0
    elif kind == "choices" and isinstance(answer, list):
        given, right = set(answer), set(wanted)
        points = max(0.0, (len(given & right) - len(given - right)) / len(right))
    elif kind in ("match", "order") and isinstance(answer, list):
        points = sum(a == b for a, b in zip(answer, wanted)) / len(wanted) if len(answer) == len(wanted) else 0.0
    elif kind == "truefalse":
        points = float(isinstance(answer, bool) and answer == wanted)
    else:
        points = float(not isinstance(answer, bool) and answer == wanted)
    return {"right": points == 1.0, "points": round(points, 3), "solution": solution(question)}
