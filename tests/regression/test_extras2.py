"""Regression tests for the synthetic database generators.

They cover PAMI/extras/generateDatabase and PAMI/extras/syntheticDataGenerator (bug lists extras C and D). Every test
is named after the bug it covers; tests that used to hang are guarded by an alarm.
"""
import contextlib
import os
import random
import signal
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@contextlib.contextmanager
def deadline(seconds=20):
    """Fail instead of hanging (the old generateArray loops forever on some inputs)."""
    def stop(signum, frame):
        raise TimeoutError("the generator did not terminate")
    old = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def runModule(module, *args, cwd):
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONPATH=os.pathsep.join([ROOT] + sys.path))
    return subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=120)


def lines(path):
    with open(path) as f:
        return f.read().splitlines()


def mineUncertain(path, minSup=2):
    from PAMI.uncertainFrequentPattern.basic.PUFGrowth import PUFGrowth
    miner = PUFGrowth(str(path), minSup, "\t")
    miner.mine()
    return miner.getPatterns()


# ---------------------------------------------------------------- generateDatabase (bug list C)

def test_C1_generateTransactionalDatabase_create(tmp_path):
    from PAMI.extras.generateDatabase.generateTransactionalDatabase import generateTransactionalDatabase
    np.random.seed(0)
    generator = generateTransactionalDatabase(5, 3, 8)
    generator.create()
    generator.create()  # a second call replaces the transactions
    generator.save("\t", str(tmp_path / "t.txt"))
    rows = [line.split("\t") for line in lines(tmp_path / "t.txt")]
    assert len(rows) == 5 and sum(map(len, rows)) == 15
    assert all(len(set(row)) == len(row) and set(row) <= {str(i) for i in range(1, 9)} for row in rows)


def test_C2_generateTemporalDatabase_createTemporalFile(tmp_path):
    from PAMI.extras.generateDatabase.generateTemporalDatabase import generateTemporalDatabase
    np.random.seed(0)
    out = tmp_path / "temporal.txt"
    generator = generateTemporalDatabase(20, 3, 8, str(out), percentage=60)
    with deadline():
        generator.createTemporalFile()
    frame = generator.getDatabaseAsDataFrame()
    assert frame.shape == (20, 2)
    written = [line.split("\t") for line in lines(out)]
    assert written and all(row[1:] == sorted(row[1:], key=int) for row in written)
    assert [int(row[0]) for row in written] == sorted(int(row[0]) for row in written)


@pytest.mark.parametrize("module, cls", [
    ("PAMI.extras.generateDatabase.generateTemporalDatabase", "generateTemporalDatabase"),
    ("PAMI.extras.generateDatabase.generateSpatioTemporalDatabase", "generateTemporalDatabase"),
    ("PAMI.extras.syntheticDataGenerator.generateTemporal", "generateTemporal"),
    ("PAMI.extras.syntheticDataGenerator.generateSpatioTemporal", "generateSpatioTemporal"),
])
def test_C3_D17_temporal_average_over_nonempty_transactions(tmp_path, module, cls):
    import importlib
    generatorClass = getattr(importlib.import_module(module), cls)
    spatial = "Spatio" in module
    args = (0, 0, 10, 10) if spatial else ()
    np.random.seed(1)
    # 6 items per non-empty transaction out of 10 used to need 12 per transaction at 50 %: it hung
    generator = generatorClass(40, 6, 10, str(tmp_path / "o.txt"), *args, percentage=50)
    with deadline():
        generator.createTemporalFile()
    frame = generator.getTransactions() if hasattr(generator, "getTransactions") else generator.getDatabaseAsDataFrame()
    cells = [cell for cell in frame["Transactions"] if cell is not None and len(cell) > 0]
    sizes = [len(cell.split("\t")) for cell in cells]
    assert sizes and sum(sizes) == 6 * len(sizes)
    # an int percentage is a percentage: 1 means 1 %, not 100 %
    assert generatorClass(5, 1, 10, "x", *args, percentage=1).percentage == 0.01
    assert generatorClass(5, 1, 10, "x", *args, percentage=1.0).percentage == 1.0
    assert generatorClass(5, 1, 10, "x", *args, percentage=0.3).percentage == 0.3


SPATIAL = [
    ("PAMI.extras.generateDatabase.generateSpatioTransactionalDatabase", "generateSpatioTransactionalDatabase",
     (4, 2, 5, 0, 0, 3, 3)),
    ("PAMI.extras.generateDatabase.generateSpatioTemporalDatabase", "generateTemporalDatabase",
     (4, 2, 5, "o.txt", 0, 0, 3, 3)),
    ("PAMI.extras.syntheticDataGenerator.generateSpatioTransactional", "generateSpatioTransactional",
     (4, 2, 5, 0, 0, 3, 3)),
    ("PAMI.extras.syntheticDataGenerator.generateSpatioTemporal", "generateSpatioTemporal",
     (4, 2, 5, "o.txt", 0, 0, 3, 3)),
    ("PAMI.extras.syntheticDataGenerator.geoReferentialTransactionalDatabase", "geoReferentialTransactionalDatabase",
     (4, 2, 5, 0, 0, 3, 3)),
    ("PAMI.extras.syntheticDataGenerator.geoReferentialTemporalDatabase", "geoReferentialTemporalDatabase",
     (4, 2, 5, 0, 0, 3, 3)),
    ("PAMI.extras.syntheticDataGenerator.GeoReferentialSequentialDatabase", "GeoReferentialSequentialDatabase",
     (4, 2, 2, 5, 0, 0, 3, 3)),
]


@pytest.mark.parametrize("module, cls, args", SPATIAL)
def test_C5_D6_distinct_points_for_distinct_items(module, cls, args):
    import importlib
    generatorClass = getattr(importlib.import_module(module), cls)
    for seed in range(20):
        np.random.seed(seed)
        points = list(generatorClass(*args).itemPoint.values())
        assert len(set(points)) == len(points) == 5
    with pytest.raises(ValueError, match="grid points"):
        position = 3 if cls == "GeoReferentialSequentialDatabase" else 2  # the position of numItems
        generatorClass(*args[:position], 10, *args[position + 1:])


def test_C6_spatioTransactional_save_separates_points_by_sep(tmp_path):
    from PAMI.extras.generateDatabase.generateSpatioTransactionalDatabase import generateSpatioTransactionalDatabase
    np.random.seed(0)
    generator = generateSpatioTransactionalDatabase(5, 2, 4, 0, 0, 5, 5)
    generator.create()
    generator.save(str(tmp_path / "s.txt"))
    points = {str(point) for point in generator.itemPoint.values()}
    rows = [line.split("\t") for line in lines(tmp_path / "s.txt")]
    assert sum(map(len, rows)) == 10 and all(set(row) <= points for row in rows)
    assert rows == [cell.split("\t") for cell in generator.getTransactions()[0]]


def test_C7_D16_terminal_programs(tmp_path):
    checks = [
        ("PAMI.extras.generateDatabase.generateSpatioTransactionalDatabase", (5, 2, 4, 0, 0, 5, 5, "a.txt"), "a.txt", 5),
        ("PAMI.extras.generateDatabase.generateTransactionalDatabase", (5, 2, 4, "b.txt", "\t"), "b.txt", 5),
        ("PAMI.extras.generateDatabase.generateTemporalDatabase", (6, 2, 4, "c.txt", 100), "c.txt", 6),
        ("PAMI.extras.generateDatabase.generateSpatioTemporalDatabase", (6, 2, 4, "d.txt", 0, 0, 5, 5, 100), "d.txt", 6),
        ("PAMI.extras.syntheticDataGenerator.generateTransactional", (5, 2, 4, "e.txt"), "e.txt", 5),
        ("PAMI.extras.syntheticDataGenerator.generateTemporal", (6, 2, 4, "f.txt", 100), "f.txt", 6),
        ("PAMI.extras.syntheticDataGenerator.generateSpatioTransactional", (5, 2, 4, 0, 0, 5, 5, "g.txt"), "g.txt", 5),
        ("PAMI.extras.syntheticDataGenerator.generateSpatioTemporal", (6, 2, 4, "h.txt", 0, 0, 5, 5, 100), "h.txt", 6),
        ("PAMI.extras.syntheticDataGenerator.TemporalDatabase", (6, 2, 4, "i.txt", 0.1, 0.1, "\t"), "i.txt", 6),
        ("PAMI.extras.syntheticDataGenerator.UtilityDatabase", (6, 5, 2, 1, 5, 1, 9, "j.txt"), "j.txt", 6),
        ("PAMI.extras.syntheticDataGenerator.syntheticUtilityDatabase", (6, 5, 9, 2, "k.txt"), "k.txt", 6),
        ("PAMI.extras.syntheticDataGenerator.generateUncertainTemporal", (6, 5, 2, "l.txt"), "l.txt", 6),
        ("PAMI.extras.syntheticDataGenerator.generateUtilityTransactional", (6, 5, 2, 1, 9, 1, 3, "m.txt"), "m.txt", 6),
        ("PAMI.extras.syntheticDataGenerator.createSyntheticTransactions", (6, 5, 2, "n.txt"), "n.txt", 6),
        ("PAMI.extras.syntheticDataGenerator.GeoReferentialSequentialDatabase", (4, 2, 2, 5, "o.txt"), "o.txt", 4),
    ]
    for module, args, out, count in checks:
        result = runModule(module, *args, cwd=tmp_path)
        assert result.returncode == 0, (module, result.stderr[-500:])
        assert len(lines(tmp_path / out)) == count, module
        assert sorted(os.listdir(tmp_path)) == sorted(c[2] for c in checks[:checks.index((module, args, out, count)) + 1])
    for module, *_ in checks:
        result = runModule(module, cwd=tmp_path)
        assert result.returncode == 1 and "Usage" in result.stdout, module
    assert sorted(os.listdir(tmp_path)) == sorted(c[2] for c in checks)  # no demonstration files


@pytest.mark.parametrize("module, cls, call", [
    ("PAMI.extras.generateDatabase.generateTransactionalDatabase", "generateTransactionalDatabase", lambda g: g.generateArray(5, 8, 8)),
    ("PAMI.extras.generateDatabase.generateSpatioTransactionalDatabase", "generateSpatioTransactionalDatabase", lambda g: g.generateArray(5, 8, 8)),
    ("PAMI.extras.generateDatabase.generateTemporalDatabase", "generateTemporalDatabase", lambda g: g.generateArray(5, 8, 40)),
    ("PAMI.extras.syntheticDataGenerator.generateTransactional", "generateTransactional", lambda g: g.generateArray(5, 8, 8)),
    ("PAMI.extras.syntheticDataGenerator.geoReferentialTransactionalDatabase", "geoReferentialTransactionalDatabase", lambda g: g.generateArray(5, 8, 8)),
    ("PAMI.extras.syntheticDataGenerator.GeoReferentialSequentialDatabase", "GeoReferentialSequentialDatabase", lambda g: g.generateArray(5, 8, 8)),
])
def test_C8_generateArray_respects_bounds_and_terminates(module, cls, call):
    import importlib
    generatorClass = getattr(importlib.import_module(module), cls)
    args = {"generateTransactionalDatabase": (5, 3, 8), "generateSpatioTransactionalDatabase": (5, 3, 8, 0, 0, 5, 5),
            "generateTemporalDatabase": (5, 3, 8, "o.txt"), "generateTransactional": (5, 3, 8),
            "geoReferentialTransactionalDatabase": (5, 3, 8, 0, 0, 5, 5),
            "GeoReferentialSequentialDatabase": (5, 3, 3, 8, 0, 0, 5, 5)}[cls]
    for seed in range(5):
        np.random.seed(seed)
        generator = generatorClass(*args)
        with deadline():
            values = call(generator)
        assert values.tolist() == [8] * 5
    with pytest.raises(ValueError):
        generator.generateArray(5, 8, 45) if cls == "generateTemporalDatabase" else generator.generateArray(5, 9, 8)


# ---------------------------------------------------------------- syntheticDataGenerator main classes (bug list C)

def test_C9_TransactionalDatabase_clips_lengths_and_resets(tmp_path):
    from PAMI.extras.syntheticDataGenerator.TransactionalDatabase import TransactionalDatabase
    np.random.seed(0)
    generator = TransactionalDatabase(3, 10, 4)
    generator.create()
    generator.create()
    assert len(generator.db) == 3 and all(1 <= len(t) <= 4 for t in generator.db)


def test_C10_TemporalDatabase_no_empty_transactions(tmp_path):
    from PAMI.extras.syntheticDataGenerator.TemporalDatabase import TemporalDatabase
    for seed in range(30):
        np.random.seed(seed)
        generator = TemporalDatabase(20, 1, 3)
        generator.create()
        assert all(len(line) >= 2 for line in generator.db)
        assert sum(len(line) - 1 for line in generator.db) == 20


def test_C11_C12_UtilityDatabase(tmp_path):
    from PAMI.extras.syntheticDataGenerator.UtilityDatabase import UtilityDatabase
    from PAMI.highUtilityPattern.basic.EFIM import EFIM
    np.random.seed(0); random.seed(0)
    generator = UtilityDatabase(200, 12, 3, 1, 5, 2, 7)
    assert all(2 <= value <= 7 for value in generator.ExternalUtilityData.values())
    generator.create()
    generator.create()
    assert len(generator.entries) == 200
    lengths = [int((entry > 0).sum()) for entry, _ in generator.entries]
    assert abs(np.mean(lengths) - 3) < 0.5 and max(lengths) <= 5
    path = tmp_path / "u.txt"
    generator.save(str(path))
    for line, (entry, _) in zip(lines(path), generator.entries):
        items, total, utilities = line.split(":")
        items, utilities = list(map(int, items.split("\t"))), list(map(int, utilities.split("\t")))
        assert utilities == [entry[i - 1] * generator.ExternalUtilityData[f"item{i}"] for i in items]
        assert int(total) == sum(utilities)
    miner = EFIM(str(path), 100, "\t")
    miner.mine()
    assert len(miner.getPatterns()) > 0
    external = generator.GetExternalUtilityData()
    assert all(generator.ExternalUtilityData[item] == value
               for item, value in zip(external["Item"], external["External Utility Value"]))
    internal = generator.GetInternalUtilityData()
    totals = sum(entry for entry, _ in generator.entries)
    assert all(totals[item - 1] == value for item, value in zip(internal["Item"], internal["Internal Utility Value"]))


def test_C13_syntheticUtilityDatabase(tmp_path):
    from PAMI.extras.syntheticDataGenerator.syntheticUtilityDatabase import syntheticUtilityDatabase
    from PAMI.highUtilityPattern.basic.EFIM import EFIM
    random.seed(0)
    generator = syntheticUtilityDatabase(300, 20, 9, 4)
    path = tmp_path / "u.txt"
    generator.createSyntheticUtilityDatabase(str(path))
    rows = lines(path)
    lengths = []
    for line in rows:
        assert line == line.strip()
        items, total, utilities = line.split(":")
        items, utilities = items.split("\t"), list(map(int, utilities.split("\t")))
        assert len(items) == len(set(items)) == len(utilities) and int(total) == sum(utilities)
        lengths.append(len(items))
    assert abs(np.mean(lengths) - 4) < 0.5
    generator.save(str(tmp_path / "again.txt"))
    assert lines(tmp_path / "again.txt") == rows
    miner = EFIM(str(path), 50, "\t")
    miner.mine()
    assert len(miner.getPatterns()) > 0


def test_C14_memory_recorded_by_create():
    from PAMI.extras.syntheticDataGenerator.BinaryDatabase import BinaryDatabase
    from PAMI.extras.syntheticDataGenerator.TransactionalDatabase import TransactionalDatabase
    from PAMI.extras.syntheticDataGenerator.UtilityDatabase import UtilityDatabase
    for generator in [BinaryDatabase(5, 2, 4), TransactionalDatabase(5, 2, 4), UtilityDatabase(5, 4, 2, 1, 3, 1, 3)]:
        generator.create()
        assert generator._memoryRSS > 0 and generator._memoryUSS > 0  # measured at the end of create
        assert generator.getMemoryRSS() == generator._memoryRSS


def test_C15_UncertainTransactionalDatabase_positive_probabilities_and_mineable(tmp_path):
    from PAMI.extras.syntheticDataGenerator.UncertainTransactionalDatabase import UncertainTransactionalDatabase
    np.random.seed(0)
    generator = UncertainTransactionalDatabase(3000, 3, 6)
    generator.create()
    probabilities = [float(p) for line in generator.getTransactions()["transaction"]
                     for p in line.split(":")[1].split("\t")]
    assert min(probabilities) > 0
    generator.save(str(tmp_path / "u.txt"))
    assert len(mineUncertain(tmp_path / "u.txt", 100)) > 0


# ---------------------------------------------------------------- syntheticDataGenerator (bug list D)

def test_D1_generateTransactional_create(tmp_path):
    from PAMI.extras.syntheticDataGenerator.generateTransactional import generateTransactional
    np.random.seed(0)
    generator = generateTransactional(5, 2, 5)
    generator.create()
    generator.create()
    assert generator.getTransactions().shape == (5, 1)
    assert sum(len(t) for t in generator.db) == 10


def test_D2_GeoReferentialTemporalDatabaseByTriangle(tmp_path):
    from PAMI.extras.syntheticDataGenerator.GeoReferentialTemporalDatabaseByTriangle import \
        GeoReferentialTemporalDatabaseByTriangle
    random.seed(0); np.random.seed(0)
    generator = GeoReferentialTemporalDatabaseByTriangle(6, 2, 5, maxDis=8)
    with deadline():
        generator.create()
    generator.save(str(tmp_path / "t.txt"))
    rows = [line.split("\t") for line in lines(tmp_path / "t.txt")]
    assert [int(row[0]) for row in rows] == [1, 2, 3, 4, 5, 6]
    assert sum(len(row) - 1 for row in rows) == 12


def test_D3_GeoReferentialSequentialDatabase_create(tmp_path):
    from PAMI.extras.syntheticDataGenerator.GeoReferentialSequentialDatabase import GeoReferentialSequentialDatabase
    np.random.seed(0)
    generator = GeoReferentialSequentialDatabase(3, 3, 2, 10)
    with deadline():
        generator.create()
    points = {str(point) for point in generator.itemPoint.values()}
    assert len(generator.db) == 3
    for sequence in generator.db:
        itemsets = " ".join(map(str, sequence)).split(" -1 ")
        assert sum(1 for token in sequence if token == "-1") + 1 == len(itemsets)
        assert all(str(token) in points for token in sequence if token != "-1")
    assert sum(sum(1 for token in s if token == "-1") + 1 for s in generator.db) == 9


@pytest.mark.parametrize("make", [
    lambda: __import__("PAMI.extras.syntheticDataGenerator.geoReferentialTransactionalDatabase",
                       fromlist=["x"]).geoReferentialTransactionalDatabase(4, 3, 5, 0, 0, 10, 10),
    lambda: __import__("PAMI.extras.syntheticDataGenerator.geoReferentialTemporalDatabase",
                       fromlist=["x"]).geoReferentialTemporalDatabase(4, 3, 5, 0, 0, 10, 10),
    lambda: __import__("PAMI.extras.syntheticDataGenerator.GeoReferentialTransactionalDatabaseByTriangle",
                       fromlist=["x"]).GeoReferentialTransactionalDatabaseByTriangle(4, 2, 5, maxDis=8),
])
def test_D4_geo_generateArray_terminates_for_small_averages(make):
    for seed in range(5):
        random.seed(seed); np.random.seed(seed)
        generator = make()
        with deadline(10):
            generator.create()
        generator.create()  # a second call replaces the database
        assert len(generator.db) == 4


def test_D7_generateUtility_external_quantities_match(tmp_path):
    from PAMI.extras.syntheticDataGenerator.generateUtilityTransactional import generateUtilityTransactional
    random.seed(0)
    generator = generateUtilityTransactional(30, 6, 3, 1, 10, 1, 9)
    generator.generate()
    generator.save(str(tmp_path / "u.txt"))
    generator.save(str(tmp_path / "unit.txt"), utilityType="internal")
    generator.save(str(tmp_path / "q.txt"), utilityType="external")
    unit = {int(i): int(u) for i, u in (line.split("\t") for line in lines(tmp_path / "unit.txt"))}
    for line, quantities in zip(lines(tmp_path / "u.txt"), lines(tmp_path / "q.txt")):
        items, _, utilities = line.split(":")
        quantities = list(map(int, quantities.split("\t")))
        for item, utility in zip(map(int, items.split("\t")), map(int, utilities.split("\t"))):
            assert utility == quantities[item - 1] * unit[item]


def test_D8_D9_generateUtility_long_lengths_and_timestamps(tmp_path):
    from PAMI.extras.syntheticDataGenerator.generateUtilityTransactional import generateUtilityTransactional
    from PAMI.extras.syntheticDataGenerator.generateUtilityTemporal import generateUtilityTemporal
    for seed in range(10):
        random.seed(seed)
        generateUtilityTransactional(20, 2, 2, 1, 10, 1, 3).generate()
    random.seed(0)
    generator = generateUtilityTemporal(4, 5, 2, 1, 10, 1, 3)
    generator.generate()
    generator.save(str(tmp_path / "t.txt"), sep=" ")
    assert [line.split(" ")[0] for line in lines(tmp_path / "t.txt")] == ["1", "2", "3", "4"]
    assert all("\t" not in line for line in lines(tmp_path / "t.txt"))


def test_D10_generateUncertain_files_are_mineable(tmp_path):
    from PAMI.extras.syntheticDataGenerator.generateUncertainTransactional import generateUncertainTransactional
    from PAMI.extras.syntheticDataGenerator.generateUncertainTemporal import generateUncertainTemporal
    from PAMI.uncertainPeriodicFrequentPattern.basic.UPFPGrowth import UPFPGrowth
    random.seed(0)
    generator = generateUncertainTransactional(200, 6, 3)
    generator.generate()
    generator.save(str(tmp_path / "u.txt"))
    for line in lines(tmp_path / "u.txt"):
        items, probabilities = line.split(":")
        assert len(items.split("\t")) == len(set(items.split("\t"))) == len(probabilities.split("\t"))
        assert all(float(p) > 0 for p in probabilities.split("\t"))
    assert len(mineUncertain(tmp_path / "u.txt", 10)) > 0
    generator = generateUncertainTemporal(200, 6, 3)
    generator.generate()
    generator.save(str(tmp_path / "t.txt"))
    miner = UPFPGrowth(str(tmp_path / "t.txt"), 10, 30, "\t")
    miner.mine()
    assert len(miner.getPatterns()) > 0


CREATE = ["createSyntheticTransactions", "createSyntheticTemporal", "createSyntheticUtility",
          "createSyntheticUncertainTransactions", "createSyntheticUncertainTemporal",
          "createSyntheticGeoreferentialTransactions", "createSyntheticGeoreferentialUncertainTransaction"]


def test_D11_create_modules_print_nothing_on_import(tmp_path):
    code = "; ".join(f"import PAMI.extras.syntheticDataGenerator.{m}" for m in CREATE + ["syntheticUtilityDatabase"])
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path,
                            env=dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT] + sys.path)))
    assert result.returncode == 0 and result.stdout == ""


def test_D12_D13_create_modules_lengths_distinct_items_and_format(tmp_path):
    from PAMI.extras.syntheticDataGenerator import (createSyntheticTransactions, createSyntheticTemporal,
                                                    createSyntheticUtility, createSyntheticUncertainTransactions,
                                                    createSyntheticUncertainTemporal,
                                                    createSyntheticGeoreferentialTransactions,
                                                    createSyntheticGeoreferentialUncertainTransaction)
    random.seed(0)
    path = str(tmp_path / "db.txt")
    runs = [
        (lambda: createSyntheticTransactions.createSyntheticTransaction(400, 20, 5).createTransactionalDatabase(path), "plain"),
        (lambda: createSyntheticTemporal.createSyntheticTemporal(400, 20, 5).createTemporalDatabase(path), "temporal"),
        (lambda: createSyntheticUtility.createSyntheticUtility(400, 20, 9, 5).createUtilityDatabase(path), "utility"),
        (lambda: createSyntheticUncertainTransactions.createSyntheticUncertainTransaction(400, 20, 5)
         .createUncertainTransactionalDatabase(path), "uncertain"),
        (lambda: createSyntheticUncertainTemporal.createSyntheticUncertainTemporal(400, 20, 5)
         .createUncertainTemporalDatabase(path), "uncertainTemporal"),
        (lambda: createSyntheticGeoreferentialTransactions.createSyntheticGeoreferentialTransaction(400, 20, 5)
         .createGeoreferentialTransactionalDatabase(path), "geo"),
        (lambda: createSyntheticGeoreferentialUncertainTransaction.createSyntheticGeoreferentialUncertainTransaction(
            400, 20, 5).createGeoreferentialUncertainTransactionalDatabase(path), "geoUncertain"),
    ]
    for run, kind in runs:
        run()
        lengths, points = [], set()
        for number, line in enumerate(lines(path), start=1):
            assert line == line.strip(), kind
            sections = line.split(":")
            items = sections[0].split("\t")
            if "emporal" in kind:
                assert items.pop(0) == str(number)
            assert len(items) == len(set(items)), kind
            if len(sections) > 1:
                assert len(sections[-1].split("\t")) == len(items)
            points.update(items)
            lengths.append(len(items))
        assert abs(np.mean(lengths) - 5) < 0.5, kind
        if kind.startswith("geo"):
            # distinct points for distinct items: at most 20 points, all distinct coordinates
            assert len(points) <= 20
        if kind == "uncertain":
            assert len(mineUncertain(path, 20)) > 0


def test_D13_georeferential_create_points_are_distinct(tmp_path):
    from PAMI.extras.syntheticDataGenerator.createSyntheticGeoreferentialTransactions import \
        createSyntheticGeoreferentialTransaction
    path = str(tmp_path / "geo.txt")
    for seed in range(10):
        random.seed(seed)
        # 3 items and avg 3: every transaction of length 3 holds all items, so 3 distinct points must appear
        createSyntheticGeoreferentialTransaction(50, 3, 3).createGeoreferentialTransactionalDatabase(path)
        rows = [line.split("\t") for line in lines(path)]
        assert all(len(set(row)) == len(row) for row in rows)
        assert len({point for row in rows for point in row}) == 3


def test_D14_certainGraphTransactions_simple_graphs(tmp_path):
    from PAMI.extras.syntheticDataGenerator.certainGraphTransactions import certainGraphTransactions
    path = str(tmp_path / "g.txt")
    random.seed(1)
    with deadline():
        certainGraphTransactions(1, 6, 2, 2, 2, path)  # used to write the edge "e 0 3 1" twice
    edges = [frozenset(line.split()[1:3]) for line in lines(path) if line.startswith("e")]
    assert len(edges) == len(set(edges))
    for seed in range(20):
        random.seed(seed)
        with deadline():
            certainGraphTransactions(5, 6, 12, 2, 2, path)  # dense graphs: more edges than vertices
        graphs, vertices, edges = [], 0, None
        for line in lines(path):
            if line.startswith("t"):
                edges = []
                graphs.append(edges)
            elif line.startswith("e"):
                _, u, v, _ = line.split()
                edges.append(frozenset((int(u), int(v))))
        assert len(graphs) == 5
        assert all(len(set(edges)) == len(edges) for edges in graphs)


def test_D15_certainGraphTransactions_terminal_program(tmp_path):
    pytest.importorskip("networkx")
    pytest.importorskip("matplotlib")
    result = runModule("PAMI.extras.syntheticDataGenerator.certainGraphTransactions", cwd=tmp_path)
    assert result.returncode == 1 and "Usage" in result.stdout and "NameError" not in result.stderr
    result = runModule("PAMI.extras.syntheticDataGenerator.certainGraphTransactions", 2, 4, 3, 2, 2, "g.txt",
                       cwd=tmp_path)
    assert result.returncode == 0, result.stderr[-500:]
    assert lines(tmp_path / "g.txt")[0] == "t # 0"


def test_D19_SequentialDatabase_itemset_sizes_vary():
    from PAMI.extras.syntheticDataGenerator.SequentialDatabase import SequentialDatabase
    np.random.seed(0)
    generator = SequentialDatabase(500, 20, 4, 3)
    generator.create()
    sizes = [len(itemset.split("\t")) for sequence in generator.getTransactions()["sequence"]
             for itemset in sequence.split("\t-1\t")]
    assert len(sizes) == 500 and len(set(sizes)) > 3 and abs(np.mean(sizes) - 4) < 0.5


def test_D20_triangle_items_get_distinct_points():
    from PAMI.extras.syntheticDataGenerator.GeoReferentialTransactionalDatabaseByTriangle import \
        GeoReferentialTransactionalDatabaseByTriangle
    random.seed(0); np.random.seed(0)
    generator = GeoReferentialTransactionalDatabaseByTriangle(5, 2, 30, maxDis=8)
    points = [generator.itemPoint[item] for item in range(1, 31)]
    assert len(set(points)) == 30 and (0, 0) not in points
    # the points are spread over the drawn ones, not only the first 30 iterates of the chaos game
    drawn = generator.draw(301)
    assert any(drawn.index(point) > 30 for point in points)


def test_reproducible_with_seed():
    from PAMI.extras.syntheticDataGenerator.geoReferentialTransactionalDatabase import \
        geoReferentialTransactionalDatabase
    from PAMI.extras.generateDatabase.generateTransactionalDatabase import generateTransactionalDatabase
    results = []
    for _ in range(2):
        np.random.seed(7)
        g = geoReferentialTransactionalDatabase(5, 3, 8, 0, 0, 10, 10)
        with deadline():
            g.create()
        h = generateTransactionalDatabase(5, 3, 8)
        h.create()
        results.append((g.getTransactions().values.tolist(), [list(t) for t in h.db]))
    assert results[0] == results[1]
