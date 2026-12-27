"""Regression tests for the defects found by the review of round 8 (27 December 2026)."""
import importlib
import warnings
from fractions import Fraction
from itertools import combinations

import pytest

UNCERTAIN = ("UFGrowth", "PUFGrowth", "TubeS", "TubeP", "UVEclat", "CUFPTree")
PERIODIC = ("periodicFrequentPattern.basic.PFPGrowth", "periodicFrequentPattern.basic.PFPGrowthPlus",
            "periodicFrequentPattern.basic.PSGrowth", "periodicFrequentPattern.maximal.MaxPFGrowth",
            "uncertainPeriodicFrequentPattern.basic.UPFPGrowth",
            "uncertainPeriodicFrequentPattern.basic.UPFPGrowthPlus")


def _class(path):
    name = path.rsplit(".", 1)[1]
    module = {"UVEclat": path.replace("UVEclat", "UVECLAT")}.get(name, path)
    return getattr(importlib.import_module("PAMI." + module), name)


def _uncertainLine(name, pairs):
    """CUFPTree reads item(probability), and the other miners read items:probabilities."""
    if name == "CUFPTree":
        return "\t".join(f"{item}({probability})" for item, probability in pairs) + "\n"
    return "\t".join(item for item, _ in pairs) + ":" + "\t".join(str(p) for _, p in pairs) + "\n"


def _patterns(miner):
    miner.mine()
    return {frozenset(key if isinstance(key, tuple) else key.split("\t")): value
            for key, value in miner.getPatterns().items()}


@pytest.mark.parametrize("minSup", ["0.7", "0.75", 1])
@pytest.mark.parametrize("name", UNCERTAIN)
def test_repeated_item_of_an_uncertain_database(tmp_path, name, minSup):
    """The search added the probabilities of a repeated item, whereas the exact comparison kept the last one."""
    (tmp_path / "db.txt").write_text(_uncertainLine(name, [("a", 0.5), ("a", 0.5)])
                                    + _uncertainLine(name, [("a", 0.5), ("b", 1.0)]))
    found = _patterns(_class("uncertainFrequentPattern.basic." + name)(str(tmp_path / "db.txt"), minSup))
    assert found[frozenset("a")] == 1.5


@pytest.mark.parametrize("name", UNCERTAIN)
def test_many_expected_supports_equal_to_the_threshold(tmp_path, name):
    import random
    generator = random.Random(8)
    rows = [{item: generator.choice([0.5, 1.0, 0.2]) for item in generator.sample("abcdefg", 4)} for _ in range(60)]
    (tmp_path / "db.txt").write_text("".join(_uncertainLine(name, list(row.items())) for row in rows))
    expected = {}
    for size in range(1, 5):
        for items in combinations("abcdefg", size):
            total = Fraction(0)
            for row in rows:
                if all(item in row for item in items):
                    product = Fraction(1)
                    for item in items:
                        product *= Fraction(str(row[item]))
                    total += product
            expected[frozenset(items)] = total
    for minSup in (1, 2, 5):
        found = _patterns(_class("uncertainFrequentPattern.basic." + name)(str(tmp_path / "db.txt"), minSup))
        assert set(found) == {items for items, total in expected.items() if total >= minSup}


@pytest.mark.parametrize("path", PERIODIC)
def test_transactions_in_any_order_of_the_timestamps(tmp_path, path):
    certain = "uncertain" not in path
    rows = [(3, "a\tb"), (1, "a"), (2, "a\tb"), (4, "a\tb")]
    results = []
    for order in (rows, sorted(rows)):
        lines = [f"{stamp}\t{items}" + ("" if certain else ":" + "\t".join("1.0" for _ in items.split("\t")))
                 for stamp, items in order]
        (tmp_path / "db.txt").write_text("\n".join(lines) + "\n")
        results.append(_patterns(_class(path)(str(tmp_path / "db.txt"), 3, 2)))
    assert results[0] == results[1] and results[0]


def test_class_attribute_keepCandidates(tmp_path, monkeypatch):
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    (tmp_path / "db.txt").write_text("a\tb\na\tb\n")

    class Keeping(FPGrowth):
        keepCandidates = True

    def candidates(cls, **options):
        miner = cls(str(tmp_path / "db.txt"), 1, **options)
        miner.mine()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return miner.getCandidatePatterns()

    assert candidates(Keeping) and not candidates(Keeping, keepCandidates=False) and not candidates(FPGrowth)
    monkeypatch.setattr(FPGrowth, "keepCandidates", True)
    assert candidates(FPGrowth)


def test_getParameters_of_subclasses():
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    from PAMI.partialPeriodicPattern.basic.PPPGrowth import PPPGrowth

    class Forwarding(FPGrowth):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

    class Named(FPGrowth):
        def __init__(self, path, **kwargs):
            super().__init__(path, 2, **kwargs)

    class OwnNew(FPGrowth):
        def __new__(cls, *args, **kwargs):
            return super().__new__(cls)

    class Periodic(PPPGrowth):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

    for cls in (Forwarding, OwnNew):
        parameters = cls("d.txt", 2, sep=",").getParameters()
        assert (parameters["iFile"], parameters["minSup"], parameters["sep"]) == ("d.txt", 2, ",")
    assert Forwarding("d.txt", 2, timeout=7).getParameters()["timeout"] == 7
    parameters = Named("d.txt", sep=",").getParameters()
    assert (parameters["path"], parameters["sep"]) == ("d.txt", ",")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parameters = Periodic("d.txt", minPS=2, period=3).getParameters()
    assert parameters["maxPer"] == 3 and "period" not in parameters


@pytest.mark.parametrize("path, name", [("dbStats.UtilityDatabase", "UtilityDatabase"),
                                        ("dbStats.FuzzyDatabase", "FuzzyDatabase"),
                                        ("stats.utilityDatabase", "utilityDatabase")])
def test_sparsity_with_a_repeated_item(tmp_path, path, name):
    (tmp_path / "db.txt").write_text("a\ta\ta:6:1\t2\t3\n" if name != "FuzzyDatabase" else "a\ta\ta:1\t2\t3\n")
    module = pytest.importorskip("PAMI.extras." + path)
    stats = getattr(module, name)(str(tmp_path / "db.txt"))
    stats.run()
    assert stats.getSparsity() == 0
