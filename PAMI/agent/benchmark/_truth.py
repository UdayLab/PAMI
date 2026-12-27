"""The correct answers of the benchmark, by plain enumeration from the definitions.

Nothing here uses a miner of PAMI or its validator: every itemset of the few items of a small database is tested
against the definition of its family. The functions are slow and simple on purpose, so that they can be read and
checked by hand. A database is a list of dicts {item: value}, the value being 1, a utility, a membership degree or a
probability; the timestamps are the line numbers, beginning with 1.
"""

from itertools import combinations, product
from math import prod


def itemsets(database):
    items = sorted({item for row in database for item in row})
    for size in range(1, len(items) + 1):
        for pattern in combinations(items, size):
            covered = [number for number, row in enumerate(database, 1) if all(item in row for item in pattern)]
            if covered:
                yield frozenset(pattern), covered


def frequent(database, minSup):
    return {pattern: [len(covered)] for pattern, covered in itemsets(database) if len(covered) >= minSup}


def maximal(database, minSup):
    found = frequent(database, minSup)
    return {pattern: value for pattern, value in found.items() if not any(pattern < other for other in found)}


def closed(database, minSup):
    found = frequent(database, minSup)
    return {pattern: value for pattern, value in found.items()
            if not any(pattern < other and found[other] == value for other in found)}


def correlated(database, minSup, minAllConf):
    found = frequent(database, minSup)
    highest = lambda pattern: max(found[frozenset([item])][0] for item in pattern)
    return {pattern: [value[0], value[0] / highest(pattern)] for pattern, value in found.items()
            if value[0] / highest(pattern) >= minAllConf}


def periodicFrequent(database, minSup, maxPer):
    found = {}
    for pattern, covered in itemsets(database):
        points = [0, *covered, len(database)]
        period = max(b - a for a, b in zip(points, points[1:]))
        if len(covered) >= minSup and period <= maxPer:
            found[pattern] = [len(covered), period]
    return found


def partialPeriodic(database, minPS, maxPer):
    """The period support is the number of gaps between consecutive occurrences that are at most maxPer."""
    found = {}
    for pattern, covered in itemsets(database):
        support = sum(b - a <= maxPer for a, b in zip(covered, covered[1:]))
        if support >= minPS:
            found[pattern] = [support]
    return found


def highUtility(database, minUtil):
    found = {}
    for pattern, covered in itemsets(database):
        utility = sum(database[number - 1][item] for number in covered for item in pattern)
        if utility >= minUtil:
            found[pattern] = [utility]
    return found


def neighbouring(found, neighbours):
    return {pattern: value for pattern, value in found.items()
            if all(b in neighbours[a] for a in pattern for b in pattern if a != b)}


def fuzzyFrequent(database, minSup):
    found = {}
    for pattern, covered in itemsets(database):
        support = sum(min(database[number - 1][item] for item in pattern) for number in covered)
        if support >= minSup:
            found[pattern] = [support]
    return found


def uncertainFrequent(database, minSup):
    found = {}
    for pattern, covered in itemsets(database):
        support = sum(prod(database[number - 1][item] for item in pattern) for number in covered)
        if support >= minSup:
            found[pattern] = [support]
    return found


def sequential(sequences, minSup, maxLength=6):
    """Sequences of single items: {(item, ...): [support]}; ``sequences`` is a list of lists of items."""
    items, found = sorted({item for row in sequences for item in row}), {}

    def contains(row, pattern):
        rest = iter(row)
        return all(item in rest for item in pattern)

    for length in range(1, maxLength + 1):
        for pattern in product(items, repeat=length):
            support = sum(contains(row, pattern) for row in sequences)
            if support >= minSup:
                found[pattern] = [support]
    return found
