from itertools import combinations, product
from random import Random

import pandas as pd

from PAMI.coveragePattern.basic.CMine import CMine
from PAMI.coveragePattern.basic.FuzzyCMine import FuzzyCMine


def frame(rows):
    return pd.DataFrame([(list(row), list(row.values())) for row in rows],
                        columns=['Transactions', 'fuzzyValues'])


def exhaustive(rows, min_rf, min_cs, max_or):
    rows = [row for row in rows if row]                           # a transaction without items is none
    labels = dict.fromkeys(i for row in rows for i in row if row[i] > 0)
    totals = {i: sum(row.get(i, 0) for row in rows) for i in labels}
    order = sorted(labels, key=lambda i: (-totals[i], i))
    results = {}
    for length in range(1, len(order) + 1):
        for pattern in combinations(order, length):
            if any(totals[i] / len(rows) < min_rf for i in pattern):
                continue
            for k, item in enumerate(pattern):
                overlap = sum(min(row.get(item, 0), max(
                    (row.get(i, 0) for i in pattern[:k]), default=0)) for row in rows)
                if overlap / totals[item] > max_or:
                    break
            else:
                mass = sum(max(row.get(i, 0) for i in pattern) for row in rows)
                if mass / len(rows) >= min_cs:
                    results[pattern] = mass
    return results


def test_fuzzy_full_outputs():
    rng = Random(19)
    for _ in range(12):
        rows = [{i: rng.choice([0, .25, .5, .75, 1]) for i in 'CBAD'}
                for _ in range(5)] + [{}]
        for thresholds in product((1e-9, .25), (.25, .75), (1e-9, .5, 1)):      # thresholds must be greater than 0
            miner = FuzzyCMine(frame(rows), *thresholds)
            miner.mine()
            assert miner.getPatterns() == exhaustive(rows, *thresholds)


def test_binary_full_outputs():
    # A precedes B on equal positive mass, although B comes first in the rows. Zero entries are absent in CMine.
    for bits in product((0, 1), repeat=6):
        rows = [dict(zip('BAC', row)) for row in (bits[:3], bits[3:]) if any(row)] + [{}]
        transactions = [[i for i in row if row[i]] for row in rows]
        # CMine reads an int threshold as a number of transactions, so a proportion of 1 is given as a float
        # thresholds must be greater than 0, so 1e-9 stands for "no limit" (minRF, minCS) and "no overlap" (maxOR)
        for min_cs, max_or in ((.5, 1e-9), (1.0, .5), (1e-9, 1)):
            fuzzy = FuzzyCMine(frame(rows), 1e-9, min_cs, max_or)
            crisp = CMine(pd.DataFrame({'Transactions': transactions}), 1e-9, min_cs, max_or)
            fuzzy.mine()
            crisp.mine()
            expected = {tuple(key.split('\t')): count for key, count in crisp.getPatterns().items()
                        if '\t' in key or count / (len(rows) - 1) >= min_cs}
            assert fuzzy.getPatterns() == expected


def test_decimal_thresholds_and_empty_file_rows(tmp_path):
    source = tmp_path / 'transactions.txt'
    source.write_text('B A:0.1 0.3\nB:0.2\n\n')
    miner = FuzzyCMine(source, .1, .1, 1, sep=' ')
    miner.mine()
    assert miner.getPatterns() == {('B',): .3, ('A',): .3, ('A', 'B'): .5}
    source.write_text('')
    miner.mine()
    assert miner.getPatterns() == {}
    assert miner.getCandidatePatterns() == []


def test_synthetic_fuzzy_database(tmp_path):
    from PAMI.extras.syntheticDataGenerator.fuzzyDatabase import FuzzyDatabase

    generator = FuzzyDatabase(databaseSize=100, numItems=6, maxItemsPerTransaction=4, seed=42)
    data = generator.create()
    assert data.equals(generator.create())
    assert len(data) == 100
    for labels, values in data.itertuples(index=False, name=None):
        assert 1 <= len(set(labels)) == len(labels) == len(values) <= 4
        assert all(0 < value <= 1 for value in values)

    path = tmp_path / 'synthetic.txt'
    generator.save(path)
    expected = exhaustive(
        [dict(zip(labels, values)) for labels, values in data.itertuples(index=False, name=None)],
        .1, .4, .5,
    )
    assert expected
    for source in (data, path):
        miner = FuzzyCMine(source, .1, .4, .5)
        miner.mine()
        assert miner.getPatterns().keys() == expected.keys()
        for pattern, mass in miner.getPatterns().items():
            assert abs(mass - expected[pattern]) < 1e-10
