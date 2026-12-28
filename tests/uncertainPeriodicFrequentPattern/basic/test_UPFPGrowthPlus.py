"""Tests of UPFPGrowthPlus and its bound, the cutoff expected support (CES) of Definitions 3 and 4 in P. Likhitha et al.,
"UPFP-growth++", ICONIP 2022, https://doi.org/10.1007/978-981-99-1642-9_16"""
import random
from itertools import combinations
from math import prod

import pandas as pd
import pytest

from PAMI.uncertainPeriodicFrequentPattern.basic.UPFPGrowth import UPFPGrowth
from PAMI.uncertainPeriodicFrequentPattern.basic.UPFPGrowthPlus import UPFPGrowthPlus

# Table 1 of the paper
PAPER = [(1, dict(p=0.5, q=0.6, r=0.3, s=0.4)), (2, dict(p=0.3, q=0.5, r=0.4)), (3, dict(r=0.54, s=0.7, t=0.3)),
         (4, dict(q=0.4, t=0.4, u=0.8)), (5, dict(p=0.2, q=0.7, r=0.45, s=0.7)), (6, dict(s=0.4, t=0.6)),
         (7, dict(p=0.2, q=0.8, r=0.6, u=0.7)), (8, dict(r=0.6, s=0.4, t=0.2)), (9, dict(p=0.5, q=0.4, r=0.34)),
         (10, dict(s=0.46, t=0.7, u=0.3))]


def write(database, path):
    path.write_text("".join("\t".join([str(ts), *t]) + ":" + "\t".join(map(str, t.values())) + "\n" for ts, t in database))
    return str(path)


def mine(algorithm, *arguments):
    miner = algorithm(*arguments)
    miner.mine()
    return miner


def found(miner):
    return {frozenset(key.split()): tuple(value) for key, value in miner.getPatterns().items()}


def measures(database, pattern):
    """The expected support and the periodicity by their definitions; None for a pattern that never occurs."""
    rows = [(ts, prod(t[i] for i in pattern)) for ts, t in database if all(i in t for i in pattern)]
    if not rows:
        return None
    stamps = [0] + [ts for ts, _ in rows] + [max(ts for ts, _ in database)]
    return sum(p for _, p in rows), max(b - a for a, b in zip(stamps, stamps[1:]))


def enumerated(database, minSup, maxPer):
    items = sorted({i for _, t in database for i in t})
    answer = {}
    for size in range(1, len(items) + 1):
        for pattern in combinations(items, size):
            m = measures(database, pattern)
            if m and m[0] >= minSup - 1e-9 and m[1] <= maxPer:
                answer[frozenset(pattern)] = m
    return answer


def same(patterns, answer):
    return patterns.keys() == answer.keys() and all(
        patterns[x][0] == pytest.approx(answer[x][0], abs=1e-9) and patterns[x][1] == answer[x][1] for x in answer)


def randomDatabase(seed):
    rng = random.Random(seed)
    low, ts, database = rng.choice([0.05, 0.6]), 0, []
    for _ in range(rng.randint(8, 30)):
        ts += rng.randint(1, 2)                                                      # timestamps with gaps
        t = {f"i{i}": round(rng.uniform(low, 1), 2) for i in range(7) if rng.random() < 0.75}
        if t:
            database.append((ts, t))
    return database, rng.randint(1, 3), rng.randint(3, 12)


def test_example_of_the_paper(tmp_path):
    """Example 2: {p, q, r} has the expected support 0.377 (from rounded products) and the periodicity 3."""
    support, periodicity = found(mine(UPFPGrowthPlus, write(PAPER, tmp_path / "d"), 0.03, 3))[frozenset("pqr")]
    assert support == pytest.approx(0.09 + 0.06 + 0.063 + 0.096 + 0.068) and periodicity == 3


def test_pair_at_a_deep_node_is_found(tmp_path):
    """An earlier version raised the largest probability of an item to a power given by the depth of its node: here
    4.5 * 0.5 ** 3 = 0.56 for e, so that all pairs with e, whose expected support is 4.5, were lost."""
    database = [(ts, dict(a=0.9, b=0.9, c=0.9, d=0.9, e=0.5)) for ts in range(1, 11)]
    patterns = found(mine(UPFPGrowthPlus, write(database, tmp_path / "d"), 4, 2))
    for other in "abcd":
        assert patterns[frozenset((other, "e"))] == (pytest.approx(4.5), 1)
    assert same(patterns, enumerated(database, 4, 2))


@pytest.mark.parametrize("seed", range(60))
def test_complete_and_bounded(seed, tmp_path):
    """The result equals the enumeration; every bound is at least the expected support and at most that of UPFPGrowth."""
    database, minSup, maxPer = randomDatabase(seed)
    path = write(database, tmp_path / "d")
    plus, cap = mine(UPFPGrowthPlus, path, minSup, maxPer), mine(UPFPGrowth, path, minSup, maxPer)
    assert same(found(plus), enumerated(database, minSup, maxPer))
    bounds = {frozenset(k): v[0] for k, v in plus._periodic.items() if len(k) > 1}
    looser = {frozenset(k): v[0] for k, v in cap._periodic.items() if len(k) > 1}
    assert bounds.keys() <= looser.keys()
    for pattern, bound in bounds.items():
        assert measures(database, pattern)[0] <= bound + 1e-9
    assert plus.getNumberOfCandidates() <= cap.getNumberOfCandidates()


def test_fewer_candidates_than_UPFPGrowth(tmp_path):
    """The bound prunes: 21 instead of 25 candidates for the same 18 patterns of the database of the paper."""
    path = write(PAPER, tmp_path / "d")
    plus, cap = mine(UPFPGrowthPlus, path, 0.03, 10), mine(UPFPGrowth, path, 0.03, 10)
    assert found(plus).keys() == found(cap).keys() and len(found(plus)) == 18
    assert (plus.getNumberOfCandidates(), cap.getNumberOfCandidates()) == (21, 25)


def test_file_dataframe_and_second_call_agree(tmp_path):
    frame = pd.DataFrame({"TS": [ts for ts, _ in PAPER], "Transactions": [list(t) for _, t in PAPER],
                          "uncertain": [list(t.values()) for _, t in PAPER]})
    miner = mine(UPFPGrowthPlus, write(PAPER, tmp_path / "d"), 0.05, 5)
    first = found(miner)
    miner.mine()
    assert first and same(found(miner), first) and same(found(mine(UPFPGrowthPlus, frame, 0.05, 5)), first)


def test_no_pattern_for_a_high_threshold(tmp_path):
    assert found(mine(UPFPGrowthPlus, write(PAPER, tmp_path / "d"), 9, 10)) == {}
