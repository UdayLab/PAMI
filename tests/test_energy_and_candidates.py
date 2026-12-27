"""getNumberOfCandidates(), keepCandidates, getEnergyConsumed() and getEnergyMethod() of the PAMI miners."""
import ast
import contextlib
import inspect
import io
import warnings
from pathlib import Path

import pytest

from PAMI import _energy
from PAMI.frequentPattern.basic import Apriori, ECLAT, FPGrowth
from PAMI.frequentPattern.closed import CHARM
from PAMI.frequentPattern.maximal import MaxFPGrowth

ROWS = [["a", "b", "c"], ["a", "b"], ["b", "c"], ["a", "c"], ["a", "b", "c"], ["d"]]
MINERS = [Apriori.Apriori, ECLAT.ECLAT, FPGrowth.FPGrowth, CHARM.CHARM, MaxFPGrowth.MaxFPGrowth]


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "db.txt"
    path.write_text("".join("\t".join(r) + "\n" for r in ROWS))
    return str(path)


def mine(miner):
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    return miner


@pytest.mark.parametrize("cls", MINERS, ids=lambda c: c.__name__)
def test_count_does_not_depend_on_keeping_the_candidates(cls, db):
    kept = mine(cls(db, 2, keepCandidates=True))
    counted = mine(cls(db, 2, keepCandidates=False))
    assert kept.getNumberOfCandidates() == counted.getNumberOfCandidates() > 0
    candidates = kept.getCandidatePatterns()
    assert 0 < len(candidates) <= kept.getNumberOfCandidates()
    assert ("d",) in candidates                         # an infrequent item is a rejected candidate
    with pytest.warns(UserWarning, match="keepCandidates=True"):
        assert counted.getCandidatePatterns() == []


@pytest.mark.parametrize("cls", [Apriori.Apriori, ECLAT.ECLAT, FPGrowth.FPGrowth], ids=lambda c: c.__name__)
def test_every_frequent_pattern_was_a_candidate(cls, db):
    miner = mine(cls(db, 2, keepCandidates=True))
    candidates = {frozenset(c) for c in miner.getCandidatePatterns()}
    assert {frozenset(p) for p in miner.getPatterns()} <= candidates


def test_count_is_zero_before_mining_and_reset_by_each_run(db):
    miner = FPGrowth.FPGrowth(db, 2)
    assert miner.getNumberOfCandidates() == 0 and miner.getEnergyConsumed() is None
    first = mine(miner).getNumberOfCandidates()
    assert mine(miner).getNumberOfCandidates() == first


def test_keepCandidates_is_in_the_signature():
    assert "keepCandidates" in inspect.signature(FPGrowth.FPGrowth).parameters


def test_a_helper_sharing_the_store_adds_to_the_same_count():
    from PAMI._candidatePatterns import CandidatePatternsMixin

    class Helper(CandidatePatternsMixin):
        pass

    owner, helper = Helper(), Helper()
    owner._resetCandidatePatterns()
    helper._candidatePatterns = owner._candidatePatterns
    owner._recordCandidate(("a",))
    helper._recordCandidates([("b",), ("a",)])
    helper._countCandidates(2)
    assert owner.getNumberOfCandidates() == 5


@pytest.mark.parametrize("cls", MINERS, ids=lambda c: c.__name__)
def test_energy_after_mining(cls, db):
    miner = mine(cls(db, 2))
    assert miner.getEnergyMethod() in ("measured", "estimated")
    assert miner.getEnergyConsumed() >= 0


def test_estimate_is_processor_time_times_power_per_core(monkeypatch):
    monkeypatch.setattr(_energy, "_readRapl", lambda: None)
    times = iter([10.0, 12.5])
    monkeypatch.setattr(_energy, "_cpuSeconds", lambda: next(times))
    _energy.setPowerPerCore(4)
    try:
        assert _energy.EnergyMeter().start().stop() == (10.0, "estimated")
    finally:
        _energy.setPowerPerCore(None)
    assert _energy.getPowerPerCore() == _energy.DEFAULT_WATTS_PER_CORE


def test_power_per_core_from_the_environment(monkeypatch):
    monkeypatch.setenv("PAMI_WATTS_PER_CORE", "7.5")
    assert _energy.getPowerPerCore() == 7.5
    monkeypatch.setenv("PAMI_WATTS_PER_CORE", "nonsense")
    assert _energy.getPowerPerCore() == _energy.DEFAULT_WATTS_PER_CORE


@pytest.mark.parametrize("watts", [0, -3, float("nan")])
def test_invalid_power_per_core(watts):
    with pytest.raises(ValueError):
        _energy.setPowerPerCore(watts)


def test_measured_with_rapl_counters_including_wrap_around(tmp_path, monkeypatch):
    def zone(name, kind, value, wrap):
        z = tmp_path / name
        z.mkdir()
        (z / "name").write_text(kind + "\n")
        (z / "energy_uj").write_text(f"{value}\n")
        (z / "max_energy_range_uj").write_text(f"{wrap}\n")
        return z / "energy_uj"

    package = zone("intel-rapl:0", "package-0", 1_000_000, 10_000_000)
    dram = zone("intel-rapl:0:1", "dram", 9_900_000, 10_000_000)
    zone("intel-rapl:0:0", "core", 5, 10_000_000)       # part of the package: not added again
    monkeypatch.setattr(_energy, "_POWERCAP", str(tmp_path))
    monkeypatch.setattr(_energy, "_settings", _energy._Settings())      # the domains are looked up again
    meter = _energy.EnergyMeter().start()
    package.write_text("3500000\n")                     # +2.5 J
    dram.write_text("400000\n")                         # wrapped around: +0.5 J
    joules, method = meter.stop()
    assert method == "measured" and joules == pytest.approx(3.0)


def test_every_public_miner_offers_the_two_apis():
    """Every public miner inherits the APIs from the shared mixins, except the self-contained ADFPGrowth."""
    root = Path(__file__).resolve().parents[1] / "PAMI"
    tree = ast.parse((root / "frequentPattern" / "pyspark" / "ADFPGrowth.py").read_text())   # needs no pyspark
    methods = {n.name for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "ADFPGrowth"
               for n in c.body if isinstance(n, ast.FunctionDef)}
    names = {"getNumberOfCandidates", "getEnergyConsumed", "getEnergyMethod", "getCandidatePatterns"}
    assert names <= methods
    from PAMI._candidatePatterns import CandidatePatternsMixin
    for name in names:
        assert callable(getattr(CandidatePatternsMixin, name))


def test_keepCandidates_reaches_a_miner_that_inherits_its_entry_point():
    """A miner that defines its own constructor but inherits mine() (as parallelFPGrowth does) accepts it too."""
    from PAMI._candidatePatterns import CandidatePatternsMixin

    class Base(CandidatePatternsMixin):
        def __init__(self, minSup, **kwargs):
            self.minSup = minSup

        def mine(self):
            self._resetCandidatePatterns()
            self._recordCandidate(("a",))

    class Child(Base):
        def __init__(self, minSup, **kwargs):
            Base.__init__(self, minSup, **kwargs)

    miner = Child(2, keepCandidates=True)
    miner.mine()
    assert miner.getCandidatePatterns() == [("a",)] and miner.getNumberOfCandidates() == 1
    assert "keepCandidates" in inspect.signature(Child).parameters
