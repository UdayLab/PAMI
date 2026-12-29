"""Check the numbers in an explanation against the output of PAMI.

A language model that explains patterns can state a number that no run produced. :func:`checkExplanation` finds every
number of a text and looks for the value of PAMI that it can come from. No language model takes part in the check.

A number is compared only with the values that its sentence is about, since a wrong support of one pattern is often the
right support of another one:

- a sentence that names items is about the patterns of these items: their measures, the share of the transactions, and
  the confidence, the lift and the differences that follow from their supports. Items listed next to each other
  (``bread and butter``) are one pattern. A sentence without items continues with those of the sentence before it;
- a number of patterns (``12 patterns``) must be one of the counts of patterns;
- any other number must be a statistic of the run or of the database: the number of transactions and items, a parameter,
  the runtime, the smallest or the largest value of a measure, and the like.

A number is compared at the precision at which it is written: 28% stands for 27.5% to 28.5%. Words such as *about* or
*more than* widen the comparison. Three kinds of numbers state nothing about the result and are not checked: the
numbers of lists and of runs, values proposed for a parameter, and dates.

The check finds invented and mistyped numbers. It does not judge the words: a right number with a wrong interpretation,
or attached to the wrong measure of the right pattern, passes.
"""

import json
import math
import re
import unicodedata
from collections import Counter

from PAMI.agent import _execute
from PAMI.agent._registry import registry

# Chinese, Japanese and Korean characters, between which no space separates the words
_CJK = r"\u3005\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af"
# with re.A a letter of another script next to a number, as in Japanese, is no part of it; "3x" and "1.5k" are numbers
_NUMBER = re.compile(r"(?<![\w.,])[-+\u2212]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+|k(?!\w))?"
                     r"(?!(?!x\b)\w|[.,]\d)", re.A)
_WORDS = {word: value for value, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split())}
_WORDS.update({word: 10 * value for value, word in enumerate(
    "thirty forty fifty sixty seventy eighty ninety".split(), 3)})
_FRACTIONS = {"half": 50, "a third": 100 / 3, "one third": 100 / 3, "a quarter": 25, "one quarter": 25,
              "two thirds": 200 / 3, "three quarters": 75}
_ROWS = r"(?:transactions?|baskets?|receipts?|purchases|orders|rows|records|customers|visits)\b"
_CLAIM = re.compile(r"\s*(?:%|(?:times|percent|per cent|occurrences|patterns?)\b|" + _ROWS + r"|\u56de|\u4ef6)", re.I)
# the words around the number of all transactions, by which it differs from a wrong support
_ALL_BEFORE = re.compile(r"(?:\b(?:of|among|all|out of|from|total(?: of)?)(?:\s+(?:the|all|these|those|its|only))*"
                         r"|\b(?:database|dataset|data|file)\s+(?:has|contains|holds|with)"
                         r"|\d[^.]*\bin(?: the| all)?|^\W*in"
                         r"|\b(?:the|these|those)|/)\s*$", re.I)
_ALL_AFTER = re.compile(r"\s*(?:" + _ROWS + r"\s+(?:in total|in all|of the (?:database|dataset|file))|\u4ef6?\u4e2d"
                        r"|\u4ef6?\u306e(?:\u30c8\u30e9\u30f3\u30b6\u30af\u30b7\u30e7\u30f3\u306e)?\u3046\u3061)", re.I)
_NOT = re.compile(r"\b(?:not|without|no|never|neither|nor|lacks?|cannot|\w+n't)\b", re.I)
_EITHER = re.compile(r"\b(?:or|either|at least one)\b", re.I)
_COMPARED = re.compile(r"\b(?:more|fewer|less|than|difference|differ|as|ratio|compared|versus|vs)\b", re.I)
_REST = re.compile(r"\b(?:only|alone|rest|remaining|other|lose|lost|drops?|falls?)\b", re.I)
_EXPECTED = re.compile(r"\b(?:expect\w*|chance|independen\w*|random\w*|would)\b", re.I)
_PATTERNS = r"(?:\w+[- ]){0,3}?(?:patterns?|itemsets?|combinations?|subgraphs?|rules?|associations?)\b"
_NOT_CLAIMS = [re.compile(expression, re.I | re.M) for expression in (
    r"^\s*(?:#+\s*)?\(?\d+[.)](?:\s|$)",                                                        # the number of a list
    r"^\s*\|\s*\d+\s*\|(?=.*[^\W\d])",                                                    # the first cell of a row
    r"\b(?:No\.?|Nos\.?|number|pattern|run|dataset|step|example|figure|table)\s*#?\d+(?:(?:,\s*|\s+and\s+)\d+)*",
    r"#\d+", r"\b[A-Z]\d+\b", r"\b\d{4}-\d\d(?:-\d\d)?\b", r"\b\d{1,2}:\d\d\b",
    r"\b(?:top|first|last|next)[ -]\d+\b", r"\b\d+\s+(?:most|selected|examples?)\b",
    r"\b(?:these|those|following|other)[ -]\d+\b(?!\s+" + _ROWS + ")",
    r"\bPython\s+[\d.]+")]
_ABOUT = re.compile(r"(?:\babout|\baround|\broughly|\bapproximately|\bapprox\.?|\bcirca|\bsome|~|\u2248)\s*$", re.I)
_MORE = re.compile(r"(?:\bmore than|\bover|\babove|\bexceed(?:s|ing)?|>)\s*$", re.I)
_LESS = re.compile(r"(?:\bless than|\bfewer than|\bunder|\bbelow|\balmost|\bnearly|<)\s*$", re.I)
_SEPARATELY = re.compile(r"\b(?:respectively|each|items|products|individually|alone|separately)\b", re.I)
_TOGETHER = re.compile(r"\b(?:together|both|pair|combination|combined|jointly|all three)\b", re.I)
_BETWEEN = re.compile(r"(?:[\s,;&+*_`'\"{}()\[\]|/<>=\u2192-]|[\u3068\u3084\u30fb\u3001]|"
                      r"\b(?:and|with|plus|then|followed by)\b)*", re.I)


def _normal(text):
    return re.sub(r"[\s_\-]+", " ", unicodedata.normalize("NFKC", text).lower()).strip()


class Facts:
    """The values of one run that an explanation may state.

    Parameters
    ----------
    patterns : list of tuple
        ``(items, values)`` of every pattern.
    transactions : int or None
        The number of transactions, for shares and for the lift.
    values : dict
        Further statistics by their description, such as ``{"distinct items": 6}``.
    counts : dict
        Further numbers of patterns by their description, such as ``{"significant patterns": 4}``.
    parameters : dict
        The parameters of the run.
    sequences : bool
        Whether an element of a pattern is an itemset, written as its items joined by a space.
    """

    def __init__(self, patterns, transactions=None, values=None, counts=None, parameters=None, sequences=False):
        self.transactions, self.values = transactions, dict(values or {})
        self.parameters, self.sequences = dict(parameters or {}), sequences
        self.patterns, self.items = {}, {}
        lengths = Counter()
        for items, measures in patterns:
            atoms = self._atoms(items)
            lengths[len(items)] += 1
            self.patterns.setdefault(atoms, []).append(measures)
            for atom in atoms:
                self.items.setdefault(_normal(atom), atom)
        self.first = {}                                                # the items by their first word, longest first
        for name in sorted(self.items, key=len, reverse=True):
            if name:
                self.first.setdefault(name.split()[0], []).append(name)
        total = sum(lengths.values())
        self.counts = {"the number of patterns": total, **(counts or {})}
        for length in lengths:
            self.counts[f"patterns of {length} items"] = lengths[length]
            self.counts[f"patterns of {length} or more items"] = sum(n for k, n in lengths.items() if k >= length)
            self.counts[f"patterns of at most {length} items"] = sum(n for k, n in lengths.items() if k <= length)
        self.lengths = set(lengths)
        columns = {}
        for found in self.patterns.values():
            for measures in found:
                for index, value in enumerate(measures):
                    if isinstance(value, (int, float)):
                        columns.setdefault(index, []).append(value)
        for index, column in columns.items():
            self.values[f"the smallest value of measure {index + 1}"] = min(column)
            self.values[f"the largest value of measure {index + 1}"] = max(column)
            self.values[f"the mean of measure {index + 1}"] = sum(column) / len(column)
        if transactions:
            self.values["the number of transactions"] = transactions

    def addNames(self, names):
        """Let a text name an item in another way: ``names`` is ``{item: name}``, such as the names in a price list."""
        known = {atom for atom in self.items.values()}
        for item, name in names.items():
            other = _normal(name)
            if item in known and other and other not in self.items:
                self.items[other] = item
                self.first.setdefault(other.split()[0], []).append(other)
                self.first[other.split()[0]].sort(key=len, reverse=True)

    def _atoms(self, items):
        """The single items of a pattern: a sequence holds itemsets, a rule an arrow and a stream pattern a window."""
        return frozenset(atom for item in items if item != "=>" and not item.startswith("window ")
                         for atom in (item.split() if self.sequences else [item]))

    def measures(self, items):
        """{description: value} of the pattern of exactly these items; empty if no run reported it."""
        name = "{" + ", ".join(sorted(items)) + "}"
        found = {}
        for measures in self.patterns.get(frozenset(items), ()):
            for index, value in enumerate(measures):
                if isinstance(value, (int, float)):
                    found.setdefault(f"measure {index + 1} of {name}", []).append(value)
        return found

    def support(self, items):
        found = self.patterns.get(frozenset(items))
        value = found[0][0] if found and len(found) == 1 and found[0] else None
        return value if isinstance(value, (int, float)) and value > 0 else None

    def about(self, groups, separately, sentence=""):
        """What a ``sentence`` on these groups of items may state: ``(plain values, ratios, counts of patterns)``. The
        complement of a support, the support of one item or another, and the comparison of two supports are possible
        only if the words of the sentence speak of them."""
        sets = [frozenset(group) for group in groups]
        union = frozenset().union(*sets)
        sets = list(dict.fromkeys([*sets, union]))
        if separately:
            sets += [frozenset([item]) for item in union if frozenset([item]) not in sets]
        plain, ratios = [], []
        for items in sets:
            plain += [(source, value) for source, values in self.measures(items).items() for value in values]
            support = self.support(items)
            if support is not None and self.transactions:
                ratios.append((f"the share of the transactions with {{{', '.join(sorted(items))}}}",
                               support / self.transactions))
        for whole in sets:
            support = self.support(whole)
            if support is None or len(whole) < 2:
                continue
            name = "{" + ", ".join(sorted(whole)) + "}"
            parts = {part for part in sets if part < whole} | {frozenset([item]) for item in whole}
            for part in parts:
                alone = self.support(part)
                if alone:
                    ratios.append((f"the share of {{{', '.join(sorted(part))}}} that contains {name}", support / alone))
                    if _COMPARED.search(sentence) or _NOT.search(sentence) or _REST.search(sentence):
                        plain.append((f"the difference between {{{', '.join(sorted(part))}}} and {name}", alone - support))
            for split in [part for part in parts if self.support(part) and self.support(whole - part)]:
                if self.transactions:
                    expected = self.support(split) * self.support(whole - split) / self.transactions
                    plain += [(f"the lift of {name}", support / expected)] + (
                        [(f"the expected support of {name}", expected)] if _EXPECTED.search(sentence) else [])
            singles = [self.support([item]) for item in whole]
            if self.transactions and all(singles):
                expected = math.prod(singles) / self.transactions ** (len(singles) - 1)
                plain += [(f"the lift of {name}", support / expected)] + (
                    [(f"the expected support of {name}", expected)] if _EXPECTED.search(sentence) else [])
        counts = [(f"the number of patterns with {{{', '.join(sorted(items))}}}",
                   sum(len(found) for other, found in self.patterns.items() if items <= other)) for items in sets]
        self._compared(sentence, union, sets, plain, ratios)
        return plain, ratios, counts


    def _compared(self, sentence, union, sets, plain, ratios):
        """Add what the words ``not``, ``or`` and ``than`` of a sentence make of the supports."""
        sets = list(dict.fromkeys([*sets, *(frozenset([item]) for item in union)]))
        known = [(", ".join(sorted(items)), self.support(items), items) for items in sets if self.support(items)]
        found = []
        if _NOT.search(sentence) and self.transactions:
            found += [(f"the transactions without {{{name}}}", self.transactions - support)
                      for name, support, _ in known]
        pairs = [(a, b) for index, a in enumerate(known) for b in known[index + 1:]][:200]
        for (one, first, a), (two, second, b) in pairs:
            both = self.support(a | b)
            if both and _EITHER.search(sentence) and not a & b:
                found.append((f"the transactions with {{{one}}} or {{{two}}}", first + second - both))
            if _COMPARED.search(sentence):
                plain.append((f"the difference between {{{one}}} and {{{two}}}", abs(first - second)))
                plain.append((f"the ratio of {{{one}}} and {{{two}}}", max(first, second) / min(first, second)))
        plain += found
        if self.transactions:
            ratios += [(f"the share of {source}", value / self.transactions) for source, value in found]


def _mentions(text, facts):
    """[(start, end, item)] of the items that a text names; the longest name wins."""
    written = []                                                       # names in a script without spaces
    lowered = text.lower()
    for name in sorted((name for name in facts.items if re.search(f"[{_CJK}]", name)), key=len, reverse=True):
        for match in re.finditer(re.escape(name), lowered if len(lowered) == len(text) else text):
            written.append((match.start(), match.end(), facts.items[name]))
            lowered = lowered[:match.start()] + "\n" * len(match.group()) + lowered[match.end():]
    if written and len(lowered) == len(text):
        text = "".join(" " if mark == "\n" else char for char, mark in zip(text, lowered))
    return sorted([*written, *_spacedMentions(text, facts)])


def _spacedMentions(text, facts):
    words = [(match.start(), match.end(), match.group().lower()) for match in re.finditer(
        rf"(?:(?![{_CJK}])[^\W_])+|[{_CJK}]+|[^\w\s]", text)]
    joined = [_normal(word) for _, _, word in words]
    found, position = [], 0
    while position < len(words):
        chosen = None
        singular = [joined[position]] + [joined[position][:-len(end)] for end in ("s", "es")
                                         if joined[position].endswith(end) and len(joined[position]) > 3]
        for first in singular:
            for name in facts.first.get(first, ()) if first else ():
                size = len(name.split())
                if name == first or " ".join(joined[position:position + size]) in (name, name + "s", name + "es"):
                    chosen = (position + size, name)
                    break
            if chosen:
                break
        if chosen is None:                                             # a name with punctuation, such as i3.low
            for size in range(min(12, len(words) - position), 1, -1):
                name = _normal(text[words[position][0]:words[position + size - 1][1]])
                if name in facts.items:
                    chosen = (position + size, name)
                    break
        if chosen is None:
            position += 1
            continue
        found.append((words[position][0], words[chosen[0] - 1][1], facts.items[chosen[1]]))
        position = chosen[0]
    return found


def _groups(text, mentions):
    """The items in groups: names with nothing but commas, ``and`` and the like between them are one pattern."""
    groups = []
    for index, (start, _, item) in enumerate(mentions):
        if index and _BETWEEN.fullmatch(text[mentions[index - 1][1]:start]):
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


def _sentences(text):
    """The sentences of a text; a line of a list or a row of a table is a sentence of its own."""
    for line in text.splitlines():
        start = 0
        for match in re.finditer(r"(?<!\bNo)(?<!\bapprox)[.!?;](?=\s+[^a-z\d]|\s*$|[" + _CJK + r"])"
                                 "|\u3002", line):
            yield line[start:match.end()]
            start = match.end()
        if line[start:].strip():
            yield line[start:]


def _close(stated, value, precision, before):
    """Whether a stated number stands for a value of PAMI, given its precision and the words before it."""
    if abs(stated - value) <= precision / 2 * (1 + 1e-6) + 1e-12 * abs(value):
        return True
    if _ABOUT.search(before):
        return abs(stated - value) <= 0.05 * abs(value) + precision / 2
    if _MORE.search(before):
        return stated < value <= stated * 1.15 + precision
    if _LESS.search(before):
        return stated * 0.85 - precision <= value < stated
    return False


def _precision(token):
    """The unit of the last digit that is written."""
    mantissa, _, exponent = token.lower().partition("e")
    return 10.0 ** (int(exponent or 0) - len(mantissa.partition(".")[2]))


def _numbers(sentence):
    """The numbers of a sentence that state something: ``(start, end, text, value, precision,
    whether it is a share in percent)``."""
    masked = sentence
    for expression in _NOT_CLAIMS:
        masked = expression.sub(lambda match: " " * len(match.group()), masked)
    for match in _NUMBER.finditer(masked):
        token, unit = match.group().replace(",", "").replace("\u2212", "-"), 1
        if token.endswith("k"):
            token, unit = token[:-1], 1000
        yield match.start(), match.end(), match.group(), unit * float(token), unit * _precision(token), False
    for match in re.finditer(r"\b(" + "|".join(_WORDS) + r")\b(?=\s+" + _PATTERNS + r"|\s+(?:times|percent)\b|\s+"
                             + _ROWS + ")", masked, re.I):
        yield match.start(), match.end(), match.group(), float(_WORDS[match.group().lower()]), 1.0, False
    for match in re.finditer(r"\b(?:" + "|".join(_FRACTIONS) + r")(?=\s+(?:of|the)\b)", masked, re.I):
        yield match.start(), match.end(), match.group(), _FRACTIONS[match.group().lower()], 10.0, True


def _parameter(sentence, start, facts):
    """The parameter to which a number is given (``minSup = 0.1``, ``a minSup of 5``), or None."""
    match = re.search(r"([A-Za-z]\w*)\W{0,3}\s*(?:=|:|of|to|at|is|was|from)?\s*(?:\w+\s+)?$", sentence[:start])
    known = {name.lower(): name for name in facts.parameters}
    if match is None:
        return None
    name = match.group(1).lower()
    if name in known:
        return known[name]
    return match.group(1) if re.fullmatch(r"(?:min|max)[A-Z]\w*", match.group(1)) else None


def _judge(sentence, number, groups, allFacts):
    """``(status, source or reason)`` of one number."""
    start, end, token, stated, precision, share = number
    before, after = sentence[:start], sentence[end:]
    percent = share or re.match(r"\s*(?:%|percent\b|per cent\b)", after, re.I) is not None
    separately = bool(groups) and not _TOGETHER.search(sentence) and (
        _SEPARATELY.search(sentence) is not None or
        len(list(_numbers(sentence))) >= max(len(group) for group in groups) > 1)
    named = "the patterns named in the sentence" if groups else "the statistics of the run"
    for facts in allFacts:
        parameter = _parameter(sentence, start, facts)
        if parameter is not None:
            for name, value in facts.parameters.items():
                if name == parameter and isinstance(value, (int, float)) and (
                        _close(stated, value, precision, before) or percent and _close(stated, 100 * value, precision,
                                                                                       before)):
                    return "supported", f"the parameter {name}"
            continue
        plain, ratios, counts = facts.about(groups, separately, sentence) if groups else ([], [], [])
        counts += facts.counts.items()
        if re.match(r"\s+" + _PATTERNS, after, re.I) and not percent:
            candidates = [(source, value) for source, value in counts]
            candidates += [(f"patterns of {length} items", length) for length in facts.lengths
                           if re.match(r"[\s-]+items?\b", after)]
            named = "the numbers of patterns"
        else:
            general = [*facts.values.items(), *((f"the parameter {name}", value) for name, value in
                                                facts.parameters.items() if isinstance(value, (int, float)))]
            if groups:                         # a statistic of the run is not one of the patterns that are named here
                bound = re.search(r"\b(?:at least|minimum|threshold)\b", before, re.I)
                unit = re.match(r"\s*(?:s|ms|sec|seconds?|MB|megabytes?)\b", after)
                whole = _ALL_BEFORE.search(before) or _ALL_AFTER.match(after)
                general = [(source, value) for source, value in general if
                           whole and source == "the number of transactions"
                           or unit and source in ("the runtime", "the peak memory")
                           or bound and source.startswith("the parameter")]
            elif not re.search(r"\b(?:average|mean)\b", sentence, re.I):
                general = [(source, value) for source, value in general if not source.startswith("the mean")]
            if re.match(r"[\s-]+(?:or (?:more|fewer) )?(?:items?|products?)\b", after, re.I):
                general += [("the length of a pattern", length) for length in facts.lengths]
                general += [("the number of items named", sum(map(len, groups)))] if groups else []
            if percent:
                shares = ratios + [(source, value) for source, value in general if 0 <= value <= 1]
                if not groups and facts.transactions:
                    shares += [(f"{source}, as a share", value / facts.transactions) for source, value in
                               facts.values.items() if "measure 1" in source]
                shares += [(source, value) for source, value in plain if 0 <= value <= 1]
                candidates = [(source, 100 * value) for source, value in shares]
            else:
                candidates = plain + ratios + general + (
                    [] if re.match(r"\s*" + _ROWS, after, re.I) or groups and
                    not re.match(r"\s+(?:\w+\s+)?sequences?\b", after, re.I) else list(counts))
        for source, value in candidates:
            if _close(stated, value, precision, before):
                return "supported", source
        if not percent:                                                # "3 in 10", "2 out of 3"
            whole = re.match(r"\s*(?:in|out of(?: every)?|of every)\s+(\d+)\b", after)
            part = re.search(r"\b(\d+)\s*(?:in|out of(?: every)?|of every)\s*$", before)
            if whole or part:
                top, bottom = (stated, float(whole.group(1))) if whole else (float(part.group(1)), stated)
                for source, value in ratios:
                    # "1 in 3" is the nearest such share, and "3 in 10" the share itself, rounded
                    if 0 < bottom <= 20 and (abs(1 / value - bottom) <= 0.5 if top == 1 else
                                             abs(top / bottom - value) <= 0.05):
                        return "supported", source
    if all(_parameter(sentence, start, facts) for facts in allFacts):
        if re.search(r"\b(?:used|ran|was run|were run|were found|was found)\b", sentence, re.I):
            return "unsupported", "no run has used this value of the parameter"
        return "notChecked", "a value of a parameter that no run has used"
    return "unsupported", f"it is not among {named}"


def check(text, allFacts, alsoKnown=()):
    """Check every number of a text.

    Parameters
    ----------
    text : str
        The explanation.
    allFacts : list of Facts
        The runs that the text may be about; a number is supported if one of them supports it.
    alsoKnown : collections.abc.Iterable of float
        Numbers that PAMI or the user stated elsewhere, such as an advised threshold; they support a number in a
        sentence that is not about a pattern.

    Returns
    -------
    dict
        ``status`` (``supported``, ``unsupported``, or ``noNumbers`` if there was nothing to check), ``checked``, the
        number of checked numbers, and ``numbers``, a list with the ``number`` as it is written, its ``sentence``, its
        ``status`` (``supported``, ``unsupported`` or ``notChecked``) and the ``source`` or the ``reason``.
    """
    known, results, last = list(alsoKnown), [], []
    code = re.compile(r"```.*?```", re.S)
    for sentence in _sentences(unicodedata.normalize("NFKC", code.sub(" ", text))):
        mentions = max((_mentions(sentence, facts) for facts in allFacts), key=len, default=[])
        # the 5 in "5 times" is no item, even if an item is named 5
        mentions = [(start, end, item) for start, end, item in mentions if not (
            _NUMBER.fullmatch(sentence[start:end]) and _CLAIM.match(sentence[end:]))]
        covered = [(start, end) for start, end, _ in mentions]
        groups = _groups(sentence, mentions)
        if groups:
            last = groups
        for number in _numbers(sentence):
            if any(start <= number[0] < end and not (start, end) == (number[0], number[1]) for start, end in covered):
                continue                                               # a part of the name of an item
            others = [group for group in groups if group != [number[2]]]
            isItem = (number[0], number[1]) in covered
            status, source = _judge(sentence, number, others or last if not isItem else others, allFacts)
            if status == "unsupported" and isItem:                     # an item whose name is a number
                status, source = "notChecked", "the name of an item"
            if status == "unsupported" and not groups:
                if last:                                               # the sentence may be about the run again
                    status, source = _judge(sentence, number, [], allFacts)
                if status == "unsupported" and any(_close(number[3], value, number[4], "") for value in known):
                    status, source = "supported", "stated earlier by PAMI or by the user"
            results.append({"number": sentence[number[0]:number[1]], "sentence": sentence.strip(), "status": status,
                            "source" if status == "supported" else "reason": source})
    checked = sum(result["status"] != "notChecked" for result in results)
    wrong = any(result["status"] == "unsupported" for result in results)
    return {"status": "unsupported" if wrong else "supported" if checked else "noNumbers", "checked": checked,
            "numbers": results}


def factsOf(result):
    """The :class:`Facts` of a :class:`PAMI.agent.Result`."""
    profile = next((entry["result"] for entry in reversed(result.experiment.ledger.entries)
                    if entry["action"] == "profile"), {})
    values = {"the number of distinct items": profile.get("items"), "the runtime": result.run.get("seconds"),
              "the peak memory": result.run.get("peakMemoryMB"), "the average length": profile.get("averageLength"),
              "the shortest transaction": profile.get("minLength"), "the longest transaction": profile.get("maxLength"),
              "the density": profile.get("density")}
    significance, counts = result.extra.get("significance"), {}
    if significance:
        counts = {"the number of all patterns": significance["reported"], "tested patterns": significance["tested"],
                  "significant patterns": significance["significant"]}
        values["alpha"] = significance["alpha"]
    return Facts(result.getPatterns().items(), profile.get("transactions"),
                 {name: value for name, value in values.items() if isinstance(value, (int, float))}, counts,
                 result.parameters, _execute.form(registry()[result.algorithm]) == "sequence")


def checkExplanation(text, result):
    """Check every number of an explanation against the result that it explains.

    Parameters
    ----------
    text : str
        The explanation, for example the answer of a language model.
    result : Result
        The result of :meth:`PAMIAgent.run`.

    Returns
    -------
    dict
        ``status``: ``supported`` if every number comes from the result, ``unsupported`` if one does not, or
        ``noNumbers``; ``checked``, how many numbers were checked; and ``numbers``, every number with its ``sentence``,
        its ``status`` and the ``source`` or the ``reason``.

    Raises
    ------
    ValueError
        If the experiment has no result.

    Examples
    --------
    >>> checkExplanation("Bread and butter occur together 14 times.", result)["status"]  # doctest: +SKIP
    'unsupported'
    """
    if not result.patterns:
        raise ValueError("the experiment has no patterns that an explanation could describe")
    return check(text, [factsOf(result)])


def numbersIn(value):
    """The numbers in the output of a tool (JSON) or in a message."""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return [float(match.replace(",", "")) for match in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?", text)]


def describe(outcome):
    """The outcome in words, or an empty string if nothing was checked."""
    wrong = [item for item in outcome["numbers"] if item["status"] == "unsupported"]
    if not outcome["checked"]:
        return ""
    if not wrong:
        return ("The number agrees" if outcome["checked"] == 1 else f"All {outcome['checked']} numbers agree") + \
            " with the output of PAMI."
    listed = "; ".join(f"{item['number']} in \"{item['sentence'][:120]}\"" for item in wrong[:5])
    return f"{len(wrong)} of {outcome['checked']} numbers do not come from the output of PAMI: {listed}"
