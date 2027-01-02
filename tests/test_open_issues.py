"""The definitions that were confirmed for issue #665."""

import itertools
import random

import pandas as pd
import pytest

from PAMI.agent import _definitions, registry
from PAMI.coveragePattern.basic.CMine import CMine
from PAMI.coveragePattern.basic.CPPG import CPPG
from PAMI.coveragePattern.basic.FuzzyCMine import FuzzyCMine
from PAMI.localPeriodicPattern.basic.LPPGrowth import LPPGrowth
from PAMI.localPeriodicPattern.basic.LPPMBreadth import LPPMBreadth
from PAMI.localPeriodicPattern.basic.LPPMDepth import LPPMDepth


def _items(pattern):
    return frozenset(pattern.split("\t") if isinstance(pattern, str) else pattern)


def _covering(rows, minRF, minCS, maxOR):
    """The coverage patterns by enumeration: every prefix, by descending frequency and then by name, keeps maxOR."""
    where = {i: {t for t, row in enumerate(rows) if i in row} for row in rows for i in row}
    order = sorted((i for i in where if len(where[i]) >= minRF * len(rows)), key=lambda i: (-len(where[i]), i))
    found = set()
    for size in range(1, len(order) + 1):
        for pattern in itertools.combinations(order, size):
            covered = set(where[pattern[0]])
            for item in pattern[1:]:
                if len(covered & where[item]) > maxOR * len(where[item]):
                    break
                covered |= where[item]
            else:
                if len(covered) >= minCS * len(rows):
                    found.add(frozenset(pattern))
    return found


def test_coverage_patterns_do_not_depend_on_the_order_of_the_rows():
    rng = random.Random(1)
    for _ in range(60):
        rows = [rng.sample("abcdef", rng.randint(1, 3)) for _ in range(12)]
        expected = _covering(rows, 0.1, 0.3, 0.5)
        for data in (rows, rows[::-1]):
            for algorithm in (CMine, CPPG):
                miner = algorithm(pd.DataFrame({"Transactions": data}), minRF=0.1, minCS=0.3, maxOR=0.5)
                miner.mine()
                assert set(map(_items, miner.getPatterns())) == expected, algorithm.__name__


def test_fuzzy_coverage_patterns_do_not_depend_on_the_order_of_the_rows(tmp_path):
    rng = random.Random(2)
    for _ in range(40):
        rows = [[(i, rng.choice((0.25, 0.5, 1))) for i in rng.sample("abcde", rng.randint(1, 3))] for _ in range(10)]
        results = []
        for data in (rows, rows[::-1]):
            path = tmp_path / "fuzzy.txt"
            path.write_text("".join("\t".join(i for i, _ in row) + ":" + "\t".join(str(v) for _, v in row) + "\n"
                                    for row in data))
            miner = FuzzyCMine(str(path), minRF=0.1, minCS=0.2, maxOR=0.5)
            miner.mine()
            results.append({_items(pattern): value for pattern, value in miner.getPatterns().items()})
        assert results[0] == results[1]


def test_the_validation_orders_ties_by_name(tmp_path):
    entry, rng = registry()["PAMI.coveragePattern.basic.CMine.CMine"], random.Random(3)
    thresholds = {"minRF": 0.1, "minCS": 0.3, "maxOR": 0.5}
    for number in range(20):
        rows = [rng.sample("abcdef", rng.randint(1, 3)) for _ in range(12)]
        path = tmp_path / f"{number}.txt"
        path.write_text("".join("\t".join(row) + "\n" for row in rows))
        header, records = _definitions.read(entry, path)
        model = _definitions.model(entry, header, records, thresholds, "\t", {})
        accepted = {frozenset(pattern) for size in range(1, 7) for pattern in itertools.combinations("abcdef", size)
                    if (verdict := model.evaluate(pattern)) and verdict.ok}
        assert accepted == _covering(rows, **thresholds)


@pytest.mark.parametrize("algorithm", [LPPGrowth, LPPMBreadth, LPPMDepth])
def test_local_periodic_patterns_follow_the_published_definition(tmp_path, algorithm):
    path = tmp_path / "temporal.txt"

    def mined(rows, **thresholds):
        path.write_text("".join("\t".join(map(str, row)) + "\n" for row in rows))
        miner = algorithm(str(path), **thresholds)
        miner.mine()
        return {_items(pattern): {tuple(interval) for interval in intervals}
                for pattern, intervals in miner.getPatterns().items()}

    # the example in the documentation of the original implementation (SPMF)
    rows = [(6, 1, 2, 3, 5), (7, 1, 2, 3, 4), (9, 1, 2, 5), (10, 3, 5), (12, 2, 4, 5), (15, 2, 3, 5),
            (18, 2, 3, 4, 5), (22, 1, 3), (23, 1, 2, 4), (25, 2)]
    assert mined(rows, maxPer=3, maxSoPer=2, minDur=7) == {
        frozenset("2"): {(6, 25)}, frozenset("25"): {(6, 18)}, frozenset("3"): {(6, 18)}, frozenset("5"): {(6, 18)}}
    # an interval that opens with a period of exactly maxPer starts with the spillover maxSoPer, so that the period of
    # 4 ends it; with a spillover of 0 at the start, it would go on to 11
    assert mined([(1, "a"), (4, "a"), (8, "a"), (11, "a")], maxPer=3, maxSoPer=2, minDur=3) == {
        frozenset("a"): {(1, 4), (8, 11)}}
