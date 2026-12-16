"""
Tests that compare algorithms with results counted directly from the definition of their patterns.

The databases are small and random, so every itemset can be enumerated. The algorithms covered here are the
ones that used to stop with an error: SHUIM, CUFPTree, SWFPGrowth, HUPMS and SHUGrowth, and HDSHUIM, which
stopped on item names that are not numbers.

Run with:  pytest tests/test_referenceResults.py
"""
import contextlib
import io
import itertools
import random

import pytest

from PAMI.highUtilityPatternsInStreams import HUPMS, SHUGrowth
from PAMI.highUtilitySpatialPattern.basic import HDSHUIM, SHUIM
from PAMI.uncertainFrequentPattern.basic import CUFPTree, PUFGrowth
from PAMI.weightedFrequentNeighbourhoodPattern.basic import SWFPGrowth

SEEDS = [1, 2, 3, 4]
NAMES = {
    'letters': list('abcdefgh'),
    'words': ['i1', 'i2', 'i10', 'i11', 'j1', 'j12', 'k', 'i3'],     # names that share their first characters
}


def quiet(function):
    with contextlib.redirect_stdout(io.StringIO()):
        return function()


def write(path, lines):
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return str(path)


def itemsOf(pattern):
    return frozenset(item for item in (pattern.split('\t') if isinstance(pattern, str) else pattern) if item)


def makeDatabase(seed, names, low, high, size=None):
    """Random transactions, one number for every item of a transaction, and a symmetric relation of neighbours."""
    rng = random.Random(seed)
    items = NAMES[names]
    transactions = [rng.sample(items, rng.randint(2, 5)) for _ in range(size or 40 + 5 * seed)]
    values = [[rng.randint(low, high) for _ in transaction] for transaction in transactions]
    neighbours = {item: set() for item in items}
    for first, second in itertools.combinations(items, 2):
        if rng.random() < 0.6:
            neighbours[first].add(second)
            neighbours[second].add(first)
    return items, transactions, values, neighbours


def itemsets(items, neighbours=None):
    """Every itemset, or every itemset whose items are neighbours of each other."""
    for length in range(1, len(items) + 1):
        for candidate in itertools.combinations(items, length):
            if neighbours is None or all(b in neighbours[a] for a, b in itertools.combinations(candidate, 2)):
                yield candidate


def summed(candidate, transactions, values):
    """Sum of the numbers of the items of the candidate over the transactions that hold the whole candidate."""
    return sum(sum(row[transaction.index(item)] for item in candidate)
               for transaction, row in zip(transactions, values) if set(candidate) <= set(transaction))


def neighbourFile(path, items, neighbours):
    return write(path, ['\t'.join([item] + sorted(neighbours[item])) for item in items])


@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('names', list(NAMES))
def test_spatial_high_utility_itemsets(seed, names, tmp_path):
    items, transactions, utilities, neighbours = makeDatabase(seed, names, 1, 9)
    minUtil = 30
    expected = {}
    for candidate in itemsets(items, neighbours):
        utility = summed(candidate, transactions, utilities)
        if utility >= minUtil:
            expected[frozenset(candidate)] = utility
    nFile = neighbourFile(tmp_path / 'neighbours.txt', items, neighbours)
    rows = ['%s:%d:%s' % ('\t'.join(t), sum(u), '\t'.join(map(str, u))) for t, u in zip(transactions, utilities)]
    plain = write(tmp_path / 'utility.txt', rows)
    # SHUIM reads a fourth section, which holds an upper bound for every item: the utility of the transaction
    bounded = write(tmp_path / 'bounded.txt', ['%s:%s' % (row, '\t'.join(str(sum(u)) for _ in u))
                                               for row, u in zip(rows, utilities)])
    for algorithm, iFile in ((SHUIM.SHUIM, bounded), (HDSHUIM.HDSHUIM, plain)):
        obj = algorithm(iFile, nFile, minUtil)
        quiet(obj.mine)
        assert {itemsOf(k): int(float(v)) for k, v in obj.getPatterns().items()} == expected
    assert len(expected) > 10


@pytest.mark.parametrize('seed', SEEDS)
def test_uncertain_frequent_itemsets(seed, tmp_path):
    rng = random.Random(seed)
    items, transactions, _, _ = makeDatabase(seed, 'letters', 1, 1)
    probabilities = [[round(rng.uniform(0.4, 1.0), 2) for _ in transaction] for transaction in transactions]
    minSup = 4
    expected = {}
    for candidate in itemsets(items):
        support = 0.0
        for transaction, row in zip(transactions, probabilities):
            if set(candidate) <= set(transaction):
                product = 1.0
                for item in candidate:
                    product *= row[transaction.index(item)]
                support += product
        if support >= minSup:
            expected[frozenset(candidate)] = support
    # CUFPTree reads item(probability); PUFGrowth reads the items, then their probabilities
    paired = write(tmp_path / 'paired.txt', ['\t'.join('%s(%s)' % pair for pair in zip(t, p))
                                             for t, p in zip(transactions, probabilities)])
    sections = write(tmp_path / 'sections.txt', ['%s:%s' % ('\t'.join(t), '\t'.join(map(str, p)))
                                                 for t, p in zip(transactions, probabilities)])
    for algorithm, iFile in ((CUFPTree.CUFPTree, paired), (PUFGrowth.PUFGrowth, sections)):
        obj = algorithm(iFile, minSup)
        quiet(obj.mine)
        found = {itemsOf(k): float(v) for k, v in obj.getPatterns().items()}
        assert set(found) == set(expected)
        assert all(found[k] == pytest.approx(expected[k]) for k in expected)
    assert len(expected) > 10


def test_uncertain_tree_can_be_mined_twice(tmp_path):
    """The second run in a process must not be changed by the first one."""
    results = []
    for seed in (1, 2, 1):
        rng = random.Random(seed)
        _, transactions, _, _ = makeDatabase(seed, 'letters', 1, 1)
        iFile = write(tmp_path / ('db%d.txt' % seed), ['\t'.join('%s(%s)' % (item, round(rng.uniform(0.4, 1.0), 2))
                                                                 for item in t) for t in transactions])
        obj = CUFPTree.CUFPTree(iFile, 4)
        quiet(obj.mine)
        results.append(dict(obj.getPatterns()))
    assert results[0] == results[2]


@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('names', list(NAMES))
def test_spatial_weighted_frequent_itemsets(seed, names, tmp_path):
    items, transactions, weights, neighbours = makeDatabase(seed, names, 10, 60)
    nFile = neighbourFile(tmp_path / 'neighbours.txt', items, neighbours)
    iFile = write(tmp_path / 'weighted.txt', ['%s:%s' % ('\t'.join(t), '\t'.join(map(str, w)))
                                              for t, w in zip(transactions, weights)])
    for minWS in (150, 700):
        expected = {}
        for candidate in itemsets(items, neighbours):
            weightedSum = summed(candidate, transactions, weights)
            if weightedSum >= minWS:
                expected[frozenset(candidate)] = weightedSum
        obj = SWFPGrowth.SWFPGrowth(iFile, nFile, minWS)
        quiet(obj.mine)
        assert {itemsOf(k): v for k, v in obj.getPatterns().items()} == expected
        assert len(expected) > 3


@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('names', list(NAMES))
@pytest.mark.parametrize('algorithm', [HUPMS.HUPMS, SHUGrowth.SHUGrowth])
def test_high_utility_itemsets_in_every_window(algorithm, seed, names, tmp_path):
    # 3 more transactions than a whole number of panes: the transactions that do not fill a pane are left out
    items, transactions, utilities, _ = makeDatabase(seed, names, 1, 9, size=43 + 5 * seed)
    minUtil, windowSize, paneSize = 30, 3, 5
    expected = {}
    start, end = 0, windowSize * paneSize
    while end <= len(transactions):
        window = {}
        for candidate in itemsets(items):
            utility = summed(candidate, transactions[start:end], utilities[start:end])
            if utility >= minUtil:
                window[frozenset(candidate)] = utility
        expected[start, end] = window
        start, end = start + paneSize, end + paneSize
    iFile = write(tmp_path / 'stream.txt', ['%s:%d:%s' % ('\t'.join(t), sum(u), '\t'.join(map(str, u)))
                                            for t, u in zip(transactions, utilities)])
    obj = algorithm(iFile, str(tmp_path / 'patterns.txt'), minUtil, windowSize, paneSize, '\t')
    quiet(obj.mine)
    found = {window: {frozenset(pattern): int(utility) for pattern, utility in patterns}
             for window, patterns in obj.getPatterns().items()}
    assert found == expected
    assert len(expected) >= 6
