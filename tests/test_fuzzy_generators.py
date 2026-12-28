"""The generators of fuzzy databases: their properties, their files, and the miners that read them."""
import contextlib
import doctest
import importlib
import io
import json
from itertools import combinations
from pathlib import Path

import pytest

from PAMI.extras.syntheticDataGenerator.fuzzyDatabase import FuzzyDatabase
from PAMI.extras.syntheticDataGenerator.fuzzyGeoReferentialTemporalDatabase import FuzzyGeoReferentialTemporalDatabase
from PAMI.extras.syntheticDataGenerator.fuzzyGeoReferentialTransactionalDatabase import (
    FuzzyGeoReferentialTransactionalDatabase)
from PAMI.extras.syntheticDataGenerator.fuzzyTemporalDatabase import FuzzyTemporalDatabase

AREA = (-5, -3, 7, 4)                                                                    # x1, y1, x2, y2
SAME, SKIP = "occurrenceProbabilityOfSameTimestamp", "occurrenceProbabilityToSkipSubsequentTimestamp"
GENERATORS = {FuzzyDatabase: (), FuzzyTemporalDatabase: (), FuzzyGeoReferentialTransactionalDatabase: AREA,
              FuzzyGeoReferentialTemporalDatabase: AREA}
TEMPORAL = (FuzzyTemporalDatabase, FuzzyGeoReferentialTemporalDatabase)
PLACES = (FuzzyGeoReferentialTransactionalDatabase, FuzzyGeoReferentialTemporalDatabase)


def made(kind, size=200, items=12, most=5, seed=3, **options):
    generator = kind(size, items, most, *GENERATORS[kind], seed=seed, **options)
    return generator, generator.create()


def mined(path, name, *arguments):
    miner = getattr(importlib.import_module(f"PAMI.{path}.basic.{name}"), name)(*arguments)
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    return {frozenset(key.split("\t") if isinstance(key, str) else key): value for key, value in miner.getPatterns().items()}


@pytest.mark.parametrize("kind", GENERATORS)
def test_transactions_and_file(kind, tmp_path):
    generator, database = made(kind)
    assert list(database.columns) == ["TS"] * (kind in TEMPORAL) + ["Transactions", "fuzzyValues"]
    assert len(database) == 200
    for items, degrees in zip(database["Transactions"], database["fuzzyValues"]):
        assert 1 <= len(items) == len(degrees) <= 5 and len(set(items)) == len(items)
        assert all(0 < degree <= 1 for degree in degrees)
    generator.save(tmp_path / "db.txt")
    rows = []
    for line in (tmp_path / "db.txt").read_text().splitlines():
        labels, degrees = line.split(":")
        labels = labels.split("\t")
        rows.append((*map(int, labels[:kind in TEMPORAL]), labels[kind in TEMPORAL:], [float(x) for x in degrees.split("\t")]))
    assert rows == list(database.itertuples(index=False, name=None))


@pytest.mark.parametrize("kind", GENERATORS)
def test_seed_and_empty_database(kind):
    assert made(kind)[1].equals(made(kind)[1])
    assert not made(kind)[1].equals(made(kind, seed=4)[1])
    generator, first = made(kind)
    assert first.equals(generator.create())
    assert made(kind, size=0)[1].empty


def test_the_same_seed_gives_related_databases():
    databases = {kind: made(kind) for kind in GENERATORS}
    plain = databases[FuzzyDatabase][1]
    for generator, database in databases.values():
        assert database["fuzzyValues"].equals(plain["fuzzyValues"])
    assert databases[FuzzyTemporalDatabase][1]["Transactions"].equals(plain["Transactions"])
    places, inTime = (databases[kind] for kind in PLACES)
    assert places[0].itemPoint == inTime[0].itemPoint and places[1]["Transactions"].equals(inTime[1]["Transactions"])
    assert databases[FuzzyTemporalDatabase][1]["TS"].equals(inTime[1]["TS"])
    names = places[0].itemPoint
    assert [[str(names[item]) for item in row] for row in plain["Transactions"]] == places[1]["Transactions"].tolist()


@pytest.mark.parametrize("kind", TEMPORAL)
def test_timestamps(kind):
    def steps(**options):
        times = made(kind, size=4000, **options)[1]["TS"].tolist()
        assert times[0] == 1
        return [b - a for a, b in zip(times, times[1:])]
    assert set(steps(**{SAME: 0, SKIP: 0})) == {1}
    assert set(steps(**{SAME: 1, SKIP: 0})) == {0}
    assert set(steps(**{SAME: 0, SKIP: 1})) == {2}
    drawn = steps(**{SAME: .3, SKIP: .2})
    assert drawn.count(0) / 3999 == pytest.approx(.3, abs=.04)
    assert drawn.count(2) / 3999 == pytest.approx(.7 * .2, abs=.03)
    assert set(drawn) == {0, 1, 2}


@pytest.mark.parametrize("kind", PLACES)
def test_places_and_neighbours(kind, tmp_path):
    generator, database = made(kind)
    points = generator.itemPoint
    assert list(points) == [str(item) for item in range(1, 13)] and len(set(points.values())) == 12
    assert all(-5 <= x < 7 and -3 <= y < 4 for x, y in points.values())
    assert {place for row in database["Transactions"] for place in row} <= set(map(str, points.values()))
    for distance in (0, 2.5, 5, 100):                                    # 5 is reached exactly by (3, 4)
        near = generator.createNeighbours(distance)
        expected = {str(p): {str(q) for q in points.values() if p != q and abs(complex(*p) - complex(*q)) <= distance + 1e-9}
                    for p in points.values()}
        assert {item: set(row) for item, row in near.itertuples(index=False, name=None)} == expected
        generator.saveNeighbours(tmp_path / "near.txt", distance)
        lines = [line.split("\t") for line in (tmp_path / "near.txt").read_text().splitlines()]
        assert lines == [[item, *row] for item, row in near.itertuples(index=False, name=None)]
    whole = kind(1, 6, 2, 0, 0, 3, 2, seed=1)                            # every grid point is used once
    whole.create()
    assert set(whole.itemPoint.values()) == {(x, y) for x in range(3) for y in range(2)}


def brute(database, minSup, maxPer=None, near=None):
    """The patterns by their definition: {items: fuzzy support}."""
    rows = [dict(zip(*row)) for row in zip(database["Transactions"], database["fuzzyValues"])]
    items = sorted({item for row in rows for item in row})
    found = {}
    for size in range(1, 6):
        for pattern in combinations(items, size):
            if near is not None and any(b not in near[a] for a, b in combinations(pattern, 2)):
                continue
            hit = [k for k, row in enumerate(rows) if all(item in row for item in pattern)]
            support = sum(min(rows[k][item] for item in pattern) for k in hit)
            if not hit or support < minSup:
                continue
            if maxPer is not None:
                times = [0, *(database["TS"][k] for k in hit), database["TS"].max()]
                if max(b - a for a, b in zip(times, times[1:])) > maxPer:
                    continue
            found[frozenset(pattern)] = support
    return found


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("kind, path, name, limits", [
    (FuzzyTemporalDatabase, "fuzzyPeriodicFrequentPattern", "FPFPMiner", (4, 40)),
    (FuzzyGeoReferentialTransactionalDatabase, "fuzzyGeoreferencedFrequentPattern", "FFSPMiner", (4,)),
    (FuzzyGeoReferentialTemporalDatabase, "fuzzyGeoreferencedPeriodicFrequentPattern", "FGPFPMiner", (4, 40)),
], ids=lambda value: value if isinstance(value, str) else "")
def test_miners_find_the_patterns_of_the_definition(kind, path, name, limits, seed, tmp_path):
    generator, database = made(kind, seed=seed)
    generator.save(str(tmp_path / "db.txt"))
    near, frames, files = None, [database], [str(tmp_path / "db.txt")]
    if kind in PLACES:
        frames.append(generator.createNeighbours(5))
        generator.saveNeighbours(str(tmp_path / "near.txt"), 5)
        files.append(str(tmp_path / "near.txt"))
        near = dict(zip(frames[1]["items"], map(set, frames[1]["Neighbours"])))
    expected = brute(database, *limits, near=near)
    assert any(len(pattern) > 1 for pattern in expected) and len(expected) < 200
    for inputs in (frames, files):
        found = mined(path, name, *inputs, *limits)
        assert found.keys() == expected.keys()
        for pattern, value in found.items():
            assert float(value[0] if isinstance(value, (list, tuple)) else value) == pytest.approx(expected[pattern])


def test_partial_periodic_miner_reads_the_file_and_the_data_frame(tmp_path):
    generator, database = made(FuzzyTemporalDatabase, **{SAME: 0})             # it allows one transaction per timestamp
    generator.save(str(tmp_path / "db.txt"))
    path, name, limits = "fuzzyPartialPeriodicFrequentPattern", "FPPFPMiner", (4, 20, 1)
    found = mined(path, name, database, *limits)
    assert found and found == mined(path, name, str(tmp_path / "db.txt"), *limits)


@pytest.mark.parametrize("kind", GENERATORS)
def test_wrong_arguments(kind, tmp_path):
    area = GENERATORS[kind]
    for size, items, most in ((-1, 5, 2), (5, 5, 0), (5, 5, 6)):
        with pytest.raises(ValueError):
            kind(size, items, most, *area)
    with pytest.raises(ValueError, match="create"):
        kind(5, 5, 2, *area).save(tmp_path / "db.txt")
    if kind in TEMPORAL:
        for name in (SAME, SKIP):
            for value in (-.1, 1.1, float("nan")):
                with pytest.raises(ValueError, match=name):
                    kind(5, 5, 2, *area, **{name: value})
    if kind in PLACES:
        for small in ((0, 0, 2, 2), (3, 0, 0, 3), (3, 3, 0, 0)):
            with pytest.raises(ValueError, match="grid points"):
                kind(5, 5, 2, *small)
        with pytest.raises(TypeError):
            kind(5, 5, 2, 0, 0, 5.5, 5)
        with pytest.raises(ValueError, match="create"):
            kind(5, 5, 2, *area).createNeighbours(1)
        with pytest.raises(ValueError, match="maxDist"):
            made(kind)[0].saveNeighbours(tmp_path / "near.txt", -1)


@pytest.mark.parametrize("kind", GENERATORS)
def test_examples_of_the_docstrings(kind, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = doctest.testmod(importlib.import_module(kind.__module__), optionflags=doctest.NORMALIZE_WHITESPACE)
    assert result.attempted and not result.failed


def test_the_notebook_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "notebooks/extras/syntheticDataGenerators/fuzzyDatabases.ipynb").read_text(encoding="utf-8"))
    code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code[0].startswith("%pip install")
    printed, names = io.StringIO(), {}
    with contextlib.redirect_stdout(printed):
        for source in code[1:]:
            exec(source, names)
    assert "['(3, 0)', '(2, 1)'] 1.25" in printed.getvalue()
