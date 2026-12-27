"""The closed, maximal, top-k and binary frequent pattern miners must agree with a brute-force search.

The algorithms that mine with transaction identifier sets (CHARM, GenMax, MaxMiner and FAE) store them either as
Python sets or as integer bitsets (see PAMI/frequentPattern/_tidsets.py). Both representations are tested.
"""

import contextlib
import io
import itertools
import random

import numpy as np
import pandas as pd
import pytest

from PAMI.frequentPattern import _tidsets
from PAMI.frequentPattern.binary import BinaryApriori, BinaryECLAT, BinaryFPGrowth, _bitsets
from PAMI.frequentPattern.closed import CHARM
from PAMI.frequentPattern.maximal import GenMax, MaxFPGrowth, MaxMiner
from PAMI.frequentPattern.topk import FAE

ITEMS = ['i%d' % number for number in range(1, 10)]
CASES = [(seed, density) for seed in (1, 2, 3) for density in ('sparse', 'dense')]
# the ratio that makes preferBitsets() choose: the sets always, its own decision, the bitsets always
REPRESENTATIONS = {'sets': 0, 'automatic': _tidsets._bitsetRatio, 'bitsets': 10 ** 12}



@pytest.fixture(autouse=True)
def _keepCandidates(monkeypatch):
    """These tests inspect the candidates themselves, which miners keep only on request (keepCandidates=True)."""
    from PAMI._candidatePatterns import CandidatePatternsMixin
    monkeypatch.setattr(CandidatePatternsMixin, '_keepCandidates', True)

def database(seed, density):
    rng = random.Random(seed)
    sizes = (2, 5) if density == 'sparse' else (5, 8)
    transactions = [rng.sample(ITEMS, rng.randint(*sizes)) for _ in range(50 + 9 * seed)]
    minSup = 5 if density == 'sparse' else int(len(transactions) * 0.4)
    return transactions, minSup


def supports(transactions):
    """The support of every itemset that occurs in the database."""
    rows = [set(transaction) for transaction in transactions]
    found = {}
    for size in range(1, len(ITEMS) + 1):
        for itemset in itertools.combinations(ITEMS, size):
            support = sum(1 for row in rows if row.issuperset(itemset))
            if support:
                found[frozenset(itemset)] = support
    return found


def normalize(patterns):
    return {frozenset(item for item in (key.split('\t') if isinstance(key, str) else key) if item): value
            for key, value in patterns.items()}


def mine(algorithm, source, threshold):
    obj = algorithm(source, threshold)
    with contextlib.redirect_stdout(io.StringIO()):
        obj.mine()
    return obj


def write(tmp_path, transactions):
    path = tmp_path / 'transactions.txt'
    path.write_text(''.join('\t'.join(transaction) + '\n' for transaction in transactions))
    return str(path)


@pytest.fixture(params=sorted(REPRESENTATIONS))
def representation(request, monkeypatch):
    monkeypatch.setattr(_tidsets, '_bitsetRatio', REPRESENTATIONS[request.param])
    return request.param


@pytest.mark.parametrize('seed,density', CASES)
def test_closed_patterns(tmp_path, representation, seed, density):
    transactions, minSup = database(seed, density)
    frequent = {itemset: support for itemset, support in supports(transactions).items() if support >= minSup}
    closed = {itemset: support for itemset, support in frequent.items()
              if not any(itemset < other and frequent[other] == support for other in frequent)}
    obj = mine(CHARM.CHARM, write(tmp_path, transactions), minSup)
    assert normalize(obj.getPatterns()) == closed
    assert len(obj.getPatterns()) == len(closed)
    # every closed pattern was a candidate, and every single item was one too
    candidates = {frozenset(candidate) for candidate in obj.getCandidatePatterns()}
    assert {itemset for itemset in closed if len(itemset) == 2} <= candidates
    assert {frozenset([item]) for transaction in transactions for item in transaction} <= candidates


@pytest.mark.parametrize('algorithm', [GenMax.GenMax, MaxMiner.MaxMiner, MaxFPGrowth.MaxFPGrowth])
@pytest.mark.parametrize('seed,density', CASES)
def test_maximal_patterns(tmp_path, representation, algorithm, seed, density):
    transactions, minSup = database(seed, density)
    frequent = {itemset: support for itemset, support in supports(transactions).items() if support >= minSup}
    maximal = {itemset: support for itemset, support in frequent.items()
               if not any(itemset < other for other in frequent)}
    assert normalize(mine(algorithm, write(tmp_path, transactions), minSup).getPatterns()) == maximal


@pytest.mark.parametrize('k', [1, 5, 20, 60])
@pytest.mark.parametrize('seed,density', CASES)
def test_topk_patterns(tmp_path, representation, k, seed, density):
    # k = 20 and k = 60 are larger than the number of items, so patterns of several items must fill the result
    transactions, _ = database(seed, density)
    allSupports = supports(transactions)
    patterns = normalize(mine(FAE.FAE, write(tmp_path, transactions), k).getPatterns())
    assert len(patterns) == min(k, len(allSupports))
    assert all(allSupports[itemset] == support for itemset, support in patterns.items())
    assert sorted(patterns.values(), reverse=True) == sorted(allSupports.values(), reverse=True)[:k]


def test_topk_with_more_patterns_requested_than_exist(tmp_path):
    transactions = [['a', 'b'], ['a', 'b'], ['a', 'c']]
    patterns = normalize(mine(FAE.FAE, write(tmp_path, transactions), 50).getPatterns())
    assert patterns == {frozenset('a'): 3, frozenset('b'): 2, frozenset('c'): 1, frozenset('ab'): 2, frozenset('ac'): 1}


@pytest.mark.parametrize('algorithm', [BinaryApriori.BinaryApriori, BinaryECLAT.BinaryECLAT,
                                       BinaryFPGrowth.BinaryFPGrowth])
@pytest.mark.parametrize('seed,density', CASES)
def test_binary_patterns(monkeypatch, algorithm, seed, density):
    transactions, minSup = database(seed, density)
    frequent = {itemset: support for itemset, support in supports(transactions).items() if support >= minSup}
    matrix = pd.DataFrame([[int(item in transaction) for item in ITEMS] for transaction in transactions],
                          columns=ITEMS)
    assert normalize(mine(algorithm, matrix, minSup).getPatterns()) == frequent
    # the same result when the candidates of a level are evaluated a few at a time
    monkeypatch.setattr(_bitsets, 'chunkWords', 3)
    assert normalize(mine(algorithm, matrix, minSup).getPatterns()) == frequent


@pytest.mark.parametrize('algorithm,threshold', [(CHARM.CHARM, 99), (GenMax.GenMax, 99), (MaxMiner.MaxMiner, 99),
                                                 (MaxFPGrowth.MaxFPGrowth, 99)])
def test_no_frequent_item(tmp_path, algorithm, threshold):
    assert mine(algorithm, write(tmp_path, [['a', 'b'], ['b', 'c']]), threshold).getPatterns() == {}


def test_bitsets_count_the_transactions_of_every_item():
    rng = np.random.default_rng(5)
    for rows, columns in ((1, 1), (63, 4), (64, 4), (65, 4), (203, 9)):
        matrix = rng.random((rows, columns)) < 0.4
        packed = _bitsets.packItems(matrix)
        assert packed.dtype == np.uint64 and packed.shape[0] == columns
        assert _bitsets.supports(packed).tolist() == matrix.sum(axis=0).tolist()
        for column in range(columns):
            tids = np.nonzero(matrix[:, column])[0].tolist()
            assert _tidsets.bitCount(_tidsets.toBitset(tids, rows)) == len(tids)


def test_prefer_bitsets_for_large_supports_only():
    assert _tidsets.preferBitsets([5000, 6000, 7000], 100000)
    assert not _tidsets.preferBitsets([5, 6, 7], 100000)
    assert not _tidsets.preferBitsets([90000], 100000)
    assert not _tidsets.preferBitsets([], 0)
