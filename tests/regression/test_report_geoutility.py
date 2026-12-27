"""Regression tests for the entries of the bug report of 2026-12-25 on the geo-referenced and the utility families that
were fixed only in part.

* Entry 7 of the geo-referenced group: a data frame whose items are not str (e.g. sensor numbers) was accepted by
  GPFPMiner and STEclat, but every two items were taken as neighbours.
* Entry 26 of the utility group: HUPMS and SHUGrowth sorted the lists of items of the user's data frame in place, so
  that the items lost their utilities and a second call of mine(), or another miner, returned wrong utilities.
"""

import contextlib
import copy
import io
import itertools
import random

import pandas as pd
import pytest

from PAMI.geoReferencedPeriodicFrequentPattern.basic.GPFPMiner import GPFPMiner
from PAMI.georeferencedPartialPeriodicPattern.basic.STEclat import STEclat
from PAMI.highUtilityPatternsInStreams.HUPMS import HUPMS
from PAMI.highUtilityPatternsInStreams.SHUGrowth import SHUGrowth


def mined(miner):
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    return miner.getPatterns()


def occurrences(database):
    """Every itemset that occurs, with the numbers of the transactions that contain it."""
    found = {}
    for number, transaction in enumerate(database):
        for size in range(1, len(transaction) + 1):
            for itemset in itertools.combinations(sorted(transaction), size):
                found.setdefault(frozenset(itemset), []).append(number)
    return found


def periodicity(stamps, last):
    return max(b - a for a, b in zip([0] + stamps, stamps + [last]))


def periodicSupport(stamps, maxPer):
    return sum(b - a <= maxPer for a, b in zip(stamps, stamps[1:]))


# ------------------------------------------------------------------------------- geo-referenced group, entry 7

def test_geo07_int_items_that_are_not_neighbours_form_no_pattern():
    db = pd.DataFrame({"TS": [1, 2, 3], "Transactions": [[1, 2, 3], [1, 2, 3], [1, 2, 3]]})
    nb = pd.DataFrame({"Neighbours": [[1, 2], [2, 1], [3]]})  # 3 has no neighbour
    expected = {frozenset("1"), frozenset("2"), frozenset("3"), frozenset("12")}          # the items are read as str
    assert {frozenset(p) for p in mined(GPFPMiner(db, nb, 2, 2))} == expected
    assert {frozenset(p) for p in mined(STEclat(db, nb, 1, 2))} == expected


def test_geo07_int_items_equal_brute_force_on_random_data_frames():
    rng = random.Random(7)
    for _ in range(12):
        items = rng.sample(range(1, 20), 5)
        near = {i: {j for j in items if j != i and rng.random() < 0.7} for i in items}
        database = [rng.sample(items, rng.randint(1, 5)) for _ in range(8)]
        stamps = sorted(rng.sample(range(1, 30), 8))
        db = pd.DataFrame({"TS": stamps, "Transactions": database})
        nb = pd.DataFrame({"Neighbours": [[i] + sorted(near[i]) for i in items]})
        times = {frozenset(map(str, p)): [stamps[n] for n in numbers] for p, numbers in occurrences(database).items()
                 if all(a in near[b] and b in near[a] for a, b in itertools.combinations(p, 2))}
        minSup, maxPer = rng.randint(1, 3), rng.randint(3, 15)
        found = {frozenset(p): tuple(v) for p, v in mined(GPFPMiner(db, nb, minSup, maxPer)).items()}
        assert found == {p: (len(t), periodicity(t, stamps[-1])) for p, t in times.items()
                         if len(t) >= minSup and periodicity(t, stamps[-1]) <= maxPer}
        found = {frozenset(p): v for p, v in mined(STEclat(db, nb, minSup, maxPer)).items()}
        assert found == {p: periodicSupport(t, maxPer) for p, t in times.items()
                         if periodicSupport(t, maxPer) >= minSup}


# ------------------------------------------------------------------------------------- utility group, entry 26

@pytest.mark.parametrize("cls", [HUPMS, SHUGrowth])
def test_utility26_stream_miners_leave_the_data_frame_unchanged(cls, tmp_path):
    rng = random.Random(26)
    for _ in range(4):
        items = ["d", "b", "a", "c"]
        database = [rng.sample(items, rng.randint(1, 4)) for _ in range(7)]
        utilities = [[rng.randint(1, 9) for _ in transaction] for transaction in database]
        db = pd.DataFrame({"Transactions": copy.deepcopy(database), "Utilities": copy.deepcopy(utilities),
                           "UtilitySum": [sum(u) for u in utilities]})
        expected = {}
        for start in range(0, 7 - 4 + 1, 2):  # windows of two panes of two transactions
            window = range(start, start + 4)
            found = {}
            for itemset, numbers in occurrences([database[n] for n in window]).items():
                utility = sum(utilities[start + n][database[start + n].index(i)] for n in numbers for i in itemset)
                if utility >= 10:
                    found[itemset] = utility
            expected[(start, start + 4)] = found
        miner = cls(db, str(tmp_path / "out.txt"), 10, 2, 2)
        for _ in range(2):
            patterns = mined(miner)
            assert {w: {frozenset(p): u for p, u in found} for w, found in patterns.items()} == expected
        assert db["Transactions"].tolist() == database
        assert db["Utilities"].tolist() == utilities
