"""The steps of the taught algorithms on a small database, computed and not described from memory.

Every function returns the steps, each a dict with a ``title`` and a ``text`` in Markdown, and the patterns that the
steps lead to. The programs are written to be read and shown, not to be fast; the lesson compares their patterns with
those of the algorithm of PAMI.
"""

from collections import Counter, defaultdict
from itertools import combinations

MAX_ROWS, MAX_PATTERNS = 20, 60


class TeachingError(ValueError):
    """A lesson or a quiz cannot be made as requested; the message says why."""


def name(items):
    """A set of items for the reader: ``{bread, milk}``."""
    return "{" + ", ".join(sorted(items)) + "}"


def sequenceName(pattern):
    """A sequence for the reader: ``<{lamp, tent} {stove}>``."""
    return "<" + " ".join(name(itemset) for itemset in pattern) + ">"


def cell(value):
    return str(value).replace("|", "/").replace("\n", " ")


def table(header, rows):
    lines = ["| " + " | ".join(map(cell, header)) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(cell, row)) + " |" for row in rows])


def _numbers(values):
    return ", ".join(map(str, sorted(values))) or "none"


def _limited(patterns):
    if len(patterns) > MAX_PATTERNS:
        raise TeachingError(f"more than {MAX_PATTERNS} patterns are too many for a lesson; choose a higher threshold")


def _positions(rows):
    found = defaultdict(set)
    for number, row in enumerate(rows, 1):
        for item in row:
            found[item].add(number)
    return found


def frequentSets(rows, minSup):
    """{frozenset: support} of all frequent patterns, by plain depth-first search on lists of receipt numbers."""
    lists = _positions(rows)
    items = sorted(item for item in lists if len(lists[item]) >= minSup)
    found = {}

    def grow(prefix, numbers, rest):
        for index, item in enumerate(rest):
            common = lists[item] if numbers is None else numbers & lists[item]
            if len(common) >= minSup:
                found[prefix | {item}] = len(common)
                _limited(found)
                grow(prefix | {item}, common, rest[index + 1:])

    grow(frozenset(), None, items)
    return found


# ---- frequent patterns

def apriori(rows, minSup):
    rows = [frozenset(row) for row in rows]
    candidates = [frozenset([item]) for item in sorted(set().union(*rows))]
    steps, patterns, size = [], {}, 1
    while candidates:
        supports = {candidate: sum(candidate <= row for row in rows) for candidate in candidates}
        frequent = [candidate for candidate in candidates if supports[candidate] >= minSup]
        patterns.update((candidate, supports[candidate]) for candidate in frequent)
        _limited(patterns)
        text = (f"The data is read once to count {'every item' if size == 1 else f'the candidates with {size} items'}. "
                f"A candidate stays if it occurs in at least {minSup} transactions.\n\n" + table(
                    ["Candidate", "Support", f"At least {minSup}?"],
                    [[name(c), supports[c], "yes" if supports[c] >= minSup else "no, removed"] for c in candidates]))
        level, joined = set(frequent), sorted({a | b for a, b in combinations(frequent, 2) if len(a | b) == size + 1},
                                              key=sorted)
        candidates = [c for c in joined if all(c - {item} in level for item in c)]
        pruned = [c for c in joined if c not in candidates]
        if pruned:
            text += ("\n\n**Removed without counting:** " + ", ".join(map(name, pruned)) + ". Each of them has a part "
                     "that is not frequent, so that it cannot be frequent itself.")
        text += f"\n\nThe next candidates are {', '.join(map(name, candidates))}." if candidates else \
            "\n\nNo longer candidate can be formed, so that the search ends."
        steps.append({"title": f"Apriori, scan {size}: patterns with {size} item{'s' if size > 1 else ''}",
                      "text": text})
        size += 1
    return steps, patterns


def eclat(rows, minSup):
    lists = _positions(rows)
    order = sorted(lists)
    frequent = [item for item in order if len(lists[item]) >= minSup]
    steps = [{"title": "ECLAT: turn the table around", "text":
              "The data is read once. For every item, ECLAT notes the numbers of the transactions that hold it. The "
              "length of the list is the support.\n\n" + table(
                  ["Item", "Transactions", "Support", f"At least {minSup}?"],
                  [[item, _numbers(lists[item]), len(lists[item]), "yes" if item in frequent else "no, removed"]
                   for item in order])}]
    patterns = {frozenset([item]): len(lists[item]) for item in frequent}

    def grow(prefix, numbers, rest, lines):
        for index, item in enumerate(rest):
            common = numbers & lists[item]
            kept = len(common) >= minSup
            lines.append([name(prefix), item, _numbers(common), len(common), "yes" if kept else "no, stop here"])
            if kept:
                patterns[prefix | {item}] = len(common)
                _limited(patterns)
                grow(prefix | {item}, common, rest[index + 1:], lines)

    for index, item in enumerate(frequent):
        lines = []
        grow(frozenset([item]), lists[item], frequent[index + 1:], lines)
        if lines:
            steps.append({"title": f"ECLAT: patterns that begin with {item}", "text":
                          "The list of a longer pattern is what the two lists have in common. The data is not read "
                          "again.\n\n" + table(["Pattern so far", "New item", "Common transactions", "Support",
                                                "Frequent?"], lines)})
    return steps, patterns


class _Node:
    def __init__(self, item=None, parent=None):
        self.item, self.parent, self.count, self.children = item, parent, 0, {}


def _tree(rows, minSup):
    """The FP-tree of [(items, count)]: root, nodes by item, supports, and the order of the items."""
    supports = Counter()
    for items, count in rows:
        for item in items:
            supports[item] += count
    order = sorted((item for item in supports if supports[item] >= minSup), key=lambda i: (-supports[i], i))
    root, nodes = _Node(), defaultdict(list)
    for items, count in rows:
        node = root
        for item in [i for i in order if i in items]:
            if item not in node.children:
                node.children[item] = _Node(item, node)
                nodes[item].append(node.children[item])
            node = node.children[item]
            node.count += count
    return root, nodes, supports, order


def _drawn(root):
    lines = ["root"]

    def draw(node, indent):
        children = list(node.children.values())
        for index, child in enumerate(children):
            last = index == len(children) - 1
            lines.append(f"{indent}{'└─ ' if last else '├─ '}{child.item}: {child.count}")
            draw(child, indent + ("   " if last else "│  "))

    draw(root, "")
    return "```\n" + "\n".join(lines) + "\n```"


def _base(nodes):
    base = []
    for node in nodes:
        path, parent = [], node.parent
        while parent.item is not None:
            path.append(parent.item)
            parent = parent.parent
        if path:
            base.append((path[::-1], node.count))
    return base


def fpgrowth(rows, minSup):
    root, nodes, supports, order = _tree([(set(row), 1) for row in rows], minSup)
    steps = [
        {"title": "FP-growth: count and sort the items", "text":
         f"The first scan counts the items. Items with a support below {minSup} are removed, and the others are sorted "
         "from the most to the least frequent.\n\n" + table(["Item", "Support", "Kept?"], [
             [item, supports[item], "yes" if item in order else "no, removed"]
             for item in sorted(supports, key=lambda i: (-supports[i], i))])
         + "\n\n" + table(["No.", "Transaction", "Sorted, frequent items only"], [
             [number, ", ".join(row), ", ".join(i for i in order if i in row) or "(empty)"]
             for number, row in enumerate(rows, 1)])},
        {"title": "FP-growth: build the tree", "text":
         "The second scan puts every sorted transaction into a tree. Transactions with the same beginning share a "
         "branch, and each node counts how many transactions pass through it.\n\n" + _drawn(root)}]
    patterns = {}

    def mine(tree, suffix, found):
        _, itsNodes, itsSupports, itsOrder = tree
        for item in reversed(itsOrder):
            pattern = suffix | {item}
            patterns[pattern] = found[pattern] = itsSupports[item]
            _limited(patterns)
            mine(_tree(_base(itsNodes[item]), minSup), pattern, found)

    for item in reversed(order):
        found = {frozenset([item]): supports[item]}
        base = _base(nodes[item])
        conditional = _tree(base, minSup)
        patterns.update(found)
        mine(conditional, frozenset([item]), found)
        text = f"Follow every node of {item} upwards to the root. These paths are its **conditional pattern base**.\n\n"
        text += table(["Path above " + item, "Count"], [[", ".join(path), count] for path, count in base]) if base \
            else f"There is nothing above {item}."
        if conditional[3]:
            text += f"\n\nThe items that are frequent in these paths form the **conditional tree** of {item}:\n\n" + \
                _drawn(conditional[0])
        elif base:
            text += "\n\nNo item is frequent in these paths, so that the branch ends."
        text += "\n\n**Patterns found:** " + ", ".join(f"{name(p)} ({s})" for p, s in found.items()) + "."
        steps.append({"title": f"FP-growth: patterns that end with {item}", "text": text})
    return steps, patterns


# ---- closed and maximal patterns

def condensed(rows, minSup):
    """The steps, and {"closed": {...}, "maximal": {...}}."""
    found = frequentSets(rows, minSup)
    order = sorted(found, key=lambda p: (len(p), sorted(p)))
    same = {p: next((q for q in order if p < q and found[q] == found[p]), None) for p in order}
    larger = {p: next((q for q in order if p < q), None) for p in order}
    result = {"closed": {p: found[p] for p in order if same[p] is None},
              "maximal": {p: found[p] for p in order if larger[p] is None}}
    steps = [
        {"title": "All frequent patterns", "text": f"With minSup = {minSup} there are {len(found)} frequent patterns. "
         "Do we need all of them?\n\n" + table(["Pattern", "Support"], [[name(p), found[p]] for p in order])},
        {"title": "Which patterns are closed?", "text": "A pattern is **closed** if no larger pattern has the same "
         "support. Look for a larger pattern with the same number.\n\n" + table(
             ["Pattern", "Support", "Larger pattern with the same support", "Closed?"],
             [[name(p), found[p], name(same[p]) if same[p] else "none", "no" if same[p] else "yes"] for p in order])},
        {"title": "Which patterns are maximal?", "text": "A pattern is **maximal** if no larger pattern is frequent at "
         "all.\n\n" + table(["Pattern", "Support", "Larger frequent pattern", "Maximal?"],
                            [[name(p), found[p], name(larger[p]) if larger[p] else "none", "no" if larger[p] else "yes"]
                             for p in order])},
        {"title": "What is saved, and what is lost?", "text": table(["Set of patterns", "Number", "What you can recover"], [
            ["all frequent", len(found), "everything"],
            ["closed", len(result["closed"]), "every frequent pattern and its exact support"],
            ["maximal", len(result["maximal"]), "every frequent pattern, but not its support"]])
         + "\n\nThe support of a pattern that is not closed is the largest support among the closed patterns that "
           "contain it."}]
    return steps, result


# ---- periodic-frequent patterns

def periods(timestamps, last):
    """The gaps between occurrences, with the time before the first and after the last one."""
    moments = [0, *sorted(timestamps), last]
    return [b - a for a, b in zip(moments, moments[1:])]


def periodic(rows, minSup, maxPer):
    """``rows`` is [(timestamp, items)]."""
    lists = defaultdict(set)
    for number, (_, items) in enumerate(rows):                         # several transactions may have the same timestamp
        for item in items:
            lists[item].add(number)
    last = max(timestamp for timestamp, _ in rows)
    patterns = {}

    def times(held):
        return [rows[number][0] for number in held]

    def judged(held):
        gaps = periods(set(times(held)), last)
        reasons = [f"support below {minSup}"] * (len(held) < minSup) + [f"a gap above {maxPer}"] * (max(gaps) > maxPer)
        return gaps, "no: " + " and ".join(reasons) if reasons else "yes"

    lines, kept = [], []
    for item in sorted(lists):
        gaps, verdict = judged(lists[item])
        lines.append([item, _numbers(times(lists[item])), ", ".join(map(str, gaps)), len(lists[item]), max(gaps), verdict])
        if verdict == "yes":
            kept.append(item)
            patterns[frozenset([item])] = (len(lists[item]), max(gaps))
    header = ["Pattern", "Timestamps", "Gaps", "Support", "Periodicity (largest gap)", "Kept?"]
    steps = [{"title": "Note when every item occurs", "text": "For every item, note its timestamps and the gaps between "
              f"them. The first gap starts at time 0, and the last one ends at the last timestamp of the data, {last}. "
              "The largest gap is the **periodicity**.\n\n" + table(header, lines)}]

    def grow(prefix, held, rest, into):
        for index, item in enumerate(rest):
            common = held & lists[item]
            pattern = prefix | {item}
            if not common:
                into.append([name(pattern), "none", "-", 0, "-", f"no: support below {minSup}"])
                continue
            gaps, verdict = judged(common)
            into.append([name(pattern), _numbers(times(common)), ", ".join(map(str, gaps)), len(common), max(gaps), verdict])
            if verdict == "yes":
                patterns[pattern] = (len(common), max(gaps))
                _limited(patterns)
                grow(pattern, common, rest[index + 1:], into)

    lines = []
    for index, item in enumerate(kept):
        grow(frozenset([item]), lists[item], kept[index + 1:], lines)
    steps.append({"title": "Combine the regular items", "text":
                  "A longer pattern occurs at the timestamps that its parts share. It can only lose occurrences, so "
                  "that its support never rises and its largest gap never shrinks. Therefore only the items kept above "
                  "are combined.\n\n" + (table(header, lines) if lines else "Fewer than two items are left.")})
    return steps, patterns


# ---- high-utility patterns

def utility(rows, minUtil):
    """``rows`` is [(items, utilities)]."""
    values = [dict(zip(items, utilities)) for items, utilities in rows]
    totals = [sum(row.values()) for row in values]

    def measures(pattern):
        held = [index for index, row in enumerate(values) if pattern <= row.keys()]
        return (sum(values[index][item] for index in held for item in pattern), sum(totals[index] for index in held))

    items = sorted(set().union(*values))
    bounds = {item: measures(frozenset([item])) for item in items}
    kept = [item for item in items if bounds[item][1] >= minUtil]
    patterns = {frozenset([item]): bounds[item][0] for item in kept if bounds[item][0] >= minUtil}
    lines = [[name([item]), bounds[item][1], bounds[item][0], "yes" if bounds[item][0] >= minUtil else "no"]
             for item in kept]

    def grow(prefix, rest):
        for index, item in enumerate(rest):
            pattern = prefix | {item}
            own, bound = measures(pattern)
            if bound < minUtil:
                lines.append([name(pattern), bound, "not needed", "no: the bound is too small, stop here"])
                continue
            lines.append([name(pattern), bound, own, "yes" if own >= minUtil else "no"])
            if own >= minUtil:
                patterns[pattern] = own
            if len(lines) > 4 * MAX_PATTERNS:
                raise TeachingError("too many candidates for a lesson; choose a higher minUtil")
            grow(pattern, rest[index + 1:])

    for index, item in enumerate(kept):
        grow(frozenset([item]), kept[index + 1:])
    _limited(patterns)
    steps = [
        {"title": "Add up every transaction", "text": "The **transaction utility** is the value of a whole receipt.\n\n"
         + table(["No.", "Values of the items", "Transaction utility"], [
             [number, ", ".join(f"{item} {value}" for item, value in row.items()), total]
             for number, (row, total) in enumerate(zip(values, totals), 1)])},
        {"title": "A bound that is safe: the TWU", "text": "The utility of a pattern can grow when an item is added, so "
         "that a low utility is no reason to stop. The **transaction-weighted utility (TWU)** adds up the whole receipts "
         "that hold the pattern. It is never smaller than the utility, and it never grows with a longer pattern.\n\n"
         + table(["Item", "TWU", f"At least {minUtil}?"], [
             [item, bounds[item][1], "yes" if item in kept else "no: no pattern with it can reach minUtil"]
             for item in items])},
        {"title": "Search with the bound, decide with the utility", "text": f"A pattern is reported if its **utility** is at "
         f"least {minUtil}. A branch ends only if its **TWU** is smaller.\n\n"
         + table(["Pattern", "TWU", "Utility", "High utility?"], lines)}]
    return steps, patterns


# ---- sequential patterns

def _end(sequence, pattern):
    """The position of the itemset at which the first occurrence of ``pattern`` ends, or None."""
    position = -1
    for itemset in pattern:
        position = next((p for p in range(position + 1, len(sequence)) if set(itemset) <= set(sequence[p])), None)
        if position is None:
            return None
    return position


def sequences(rows, minSup):
    """PrefixSpan; ``rows`` is a list of sequences, each a list of itemsets."""
    def support(pattern):
        return sum(_end(row, pattern) is not None for row in rows)

    items = sorted({item for row in rows for itemset in row for item in itemset})
    counts = {item: support(((item,),)) for item in items}
    frequent = [item for item in items if counts[item] >= minSup]
    steps = [{"title": "PrefixSpan: count the items", "text": "An item counts once per sequence, however often it "
              "occurs in it.\n\n" + table(["Item", "Support", "Kept?"], [
                  [item, counts[item], "yes" if item in frequent else "no, removed"] for item in items])}]
    patterns = {}

    def grow(pattern, lines):
        _limited(patterns)
        longer = [(pattern[:-1] + (pattern[-1] + (item,),), "in the same event") for item in frequent
                  if item > pattern[-1][-1]] + [(pattern + ((item,),), "in a later event") for item in frequent]
        for extended, how in longer:
            found = support(extended)
            if found:
                lines.append([sequenceName(extended), how, found, "yes" if found >= minSup else "no, stop here"])
            if found >= minSup:
                patterns[extended] = found
                grow(extended, lines)

    for item in frequent:
        prefix, lines = ((item,),), []
        patterns[prefix] = counts[item]
        projected = []
        for number, row in enumerate(rows, 1):
            end = _end(row, prefix)
            if end is not None:
                rest = [i for i in sorted(row[end]) if i > item]
                parts = (["{_, " + ", ".join(rest) + "}"] if rest else []) + [name(s) for s in row[end + 1:]]
                projected.append([number, " ".join(parts) or "(nothing)"])
        grow(prefix, lines)
        steps.append({"title": f"PrefixSpan: what comes after {item}", "text":
                      f"Keep only what follows the first {item} in every sequence. This is its **projected database**; "
                      f"an underscore stands for {item} itself, in the same event.\n\n"
                      + table(["Sequence", f"What follows {item}"], projected) + "\n\n"
                      + (table(["Longer pattern", "New item", "Support", "Frequent?"], lines) if lines
                         else "Nothing follows, so that the branch ends.")})
    return steps, patterns
