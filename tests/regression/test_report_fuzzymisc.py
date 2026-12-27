"""Regression tests for the fuzzy, uncertain, sequential, contiguous and graph entries of the PAMI bug report.

Most entries are covered by test_fuzzy.py and test_misc.py; these tests cover what remained of them.
"""

import contextlib
import io

import pytest

GRAPHS = ("t # 0\nv 0 1\nv 1 2\nv 2 3\ne 0 1 1\ne 1 2 2\nt # 1\nv 0 1\nv 1 2\ne 0 1 1\n"
          "t # 2\nv 0 1\nv 1 2\nv 2 3\ne 0 1 1\ne 0 2 2\n")


def _quiet(function):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        function()
    return out.getvalue()


def _gtcp(path):
    pytest.importorskip("bitarray")
    from PAMI.graphTransactionalCoveragePattern.basic.GTCP import GTCP
    return GTCP(path, minSup=0.3, minGTC=0.4, minGTPC=1.0, maxOR=0.5)


def test_misc48_gtcp_side_file_is_next_to_the_input_and_only_on_request(tmp_path):
    folder = tmp_path / "data.v1"
    folder.mkdir()
    (folder / "graphs.txt").write_text(GRAPHS)
    for path in (str(folder / "graphs.txt"), folder / "graphs.txt"):
        miner = _gtcp(path)
        _quiet(miner.mine)
        assert sorted(p.name for p in folder.iterdir()) == ["graphs.txt"]
        miner.writePatterns()
        # the name was cut at the first dot of the whole path, so that the file was <tmp>/data_results.txt
        assert (folder / "graphs_results.txt").read_text() == "[0, 2], Coverage : 1.0\n"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["data.v1"]
        (folder / "graphs_results.txt").unlink()


def test_misc47_gtcp_coverage_starts_from_cleared_bits(tmp_path, monkeypatch):
    pytest.importorskip("bitarray")
    from bitarray import bitarray
    from PAMI.graphTransactionalCoveragePattern.basic import GTCP as module

    def uninitialised(length):
        # bitarray(n) before version 3.0 returns arbitrary bits
        bits = bitarray(length)
        bits.setall(1)
        return bits

    (tmp_path / "graphs.txt").write_text(GRAPHS)
    miner = _gtcp(str(tmp_path / "graphs.txt"))
    _quiet(miner.mine)
    monkeypatch.setattr(module, "bitarray", uninitialised)
    assert miner.patternCoverage([1]) == miner._df[1]
    assert miner.patternCoverage([1]).count() < len(miner._sf)


def test_misc44_muse_reports_its_memory(tmp_path):
    from PAMI.uncertainGraphMining.muse.muse import Muse
    (tmp_path / "u.txt").write_text("t # 0\nv 0 1\nv 1 2\ne 0 1 1 0.9\n")
    (tmp_path / "empty.txt").write_text("")
    for name in ("u.txt", "empty.txt"):
        miner = Muse(str(tmp_path / name))
        miner.mine(0.3)
        assert miner.getMemoryUSS() > 0 and miner.getMemoryRSS() > 0


def test_misc44_muse_save_writes_every_edge_once(tmp_path):
    from PAMI.uncertainGraphMining.muse.muse import Muse
    (tmp_path / "u.txt").write_text("t # 0\nv 0 1\nv 1 2\ne 0 1 1 0.9\n")
    miner = Muse(str(tmp_path / "u.txt"))
    miner.mine(0.3)
    miner.save(str(tmp_path / "o.txt"))
    assert (tmp_path / "o.txt").read_text() == "t # 0 * 0.9\nv 0 1\nv 1 2\ne 0 1 1\n"


def test_misc35_positionmining_print_results_names_its_patterns(tmp_path):
    from PAMI.contiguousFrequentPattern.basic.PositionMining import PositionMining
    (tmp_path / "d.csv").write_text("id,seq\n1,AAC\n2,AAG\n")
    miner = PositionMining(2, str(tmp_path / "d.csv"))
    _quiet(miner.mine)
    assert _quiet(miner.printResults).startswith("Total number of Contiguous Frequent Patterns: 2\n")


def test_fuzzy20_no_docstring_calls_minsup_a_percentage():
    import inspect
    from PAMI.fuzzyFrequentPattern.basic import FFIMiner_old
    assert "percentage" not in inspect.getsource(FFIMiner_old)


def test_gtcp_patterns_are_an_empty_dict_before_mining(tmp_path):
    (tmp_path / "graphs.txt").write_text(GRAPHS)
    assert _gtcp(str(tmp_path / "graphs.txt")).getPatterns() == {}


# --- supports that equal minSup and regions with equal supports, whatever the rounding of the computed sums ---

def _mined(module, *args, name=None, **kwargs):
    """Mine and return {frozenset of items: support}."""
    import importlib
    miner = getattr(importlib.import_module("PAMI." + module), name or module.rsplit(".", 1)[1])(*args, **kwargs)
    _quiet(miner.mine)
    return {frozenset(key.split() if isinstance(key, str) else key):
            float(value[0] if isinstance(value, (list, tuple)) else value)
            for key, value in miner.getPatterns().items()}


def _fuzzyFrame(transactions, degrees):
    import pandas as pd
    return pd.DataFrame({"TS": range(1, len(transactions) + 1), "Transactions": transactions, "fuzzyValues": degrees})


def _fuzzyMiners(frame, minSup, **kwargs):
    """The results of the CPU miners of fuzzy patterns, with thresholds other than minSup that do not matter."""
    import pandas as pd
    items = sorted({label.rsplit(".", 1)[0] for transaction in frame["Transactions"] for label in transaction})
    neighbours = pd.DataFrame({"items": items, "Neighbours": [[b for b in items if b != a] for a in items]})
    plain = frame[["Transactions", "fuzzyValues"]]
    return {
        "FFIMiner": _mined("fuzzyFrequentPattern.basic.FFIMiner", plain, minSup, **kwargs),
        "F3PMiner": _mined("fuzzyPartialPeriodicPatterns.basic.F3PMiner", plain, minSup, **kwargs),
        "FPFPMiner": _mined("fuzzyPeriodicFrequentPattern.basic.FPFPMiner", frame, minSup, 100, **kwargs),
        "FFSPMiner": _mined("fuzzyGeoreferencedFrequentPattern.basic.FFSPMiner", plain, neighbours, minSup, **kwargs),
        "FGPFPMiner": _mined("fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner", frame, neighbours, minSup,
                             100, **kwargs),
    }


@pytest.mark.parametrize("degrees, minSup", [
    ([0.7, 0.2, 0.1], 1),                    # the sum of the doubles is 0.9999999999999999
    ([0.7, 0.2, 0.1, 0.4], 0.35),            # 1.4 = 0.35 * 4
    ([0.7, 0.2, 0.1, 0.4], "0.35"),
])
def test_fuzzy_support_equal_to_minsup_is_reported(degrees, minSup):
    frame = _fuzzyFrame([["a.L", "b.L"]] * len(degrees), [[x, x] for x in degrees])
    expected = {frozenset(x): pytest.approx(sum(degrees)) for x in (["a.L"], ["b.L"], ["a.L", "b.L"])}
    results = _fuzzyMiners(frame, minSup)
    results["MFFIMiner"] = _mined("fuzzyFrequentPattern.basic.MFFIMiner", frame[["Transactions", "fuzzyValues"]],
                                  minSup)
    for name in ("FPPFPMiner", "FPPFPTwoPhase"):
        results[name] = _mined("fuzzyPartialPeriodicFrequentPattern.basic." + name, frame, minSup, 100, 1)
    assert results == {name: expected for name in results}


def test_fuzzy_support_just_below_minsup_is_not_reported():
    # FPPFPMiner and FPPFPTwoPhase accepted a support up to 1e-9 below minSup
    frame = _fuzzyFrame([["a.L"]] * 3, [[0.7], [0.2], [0.0999999999]])
    for name in ("FPPFPMiner", "FPPFPTwoPhase"):
        assert _mined("fuzzyPartialPeriodicFrequentPattern.basic." + name, frame, 1, 100, 1) == {}
    assert all(result == {} for result in _fuzzyMiners(frame, 1).values())


@pytest.mark.parametrize("first, second", [("L", "H"), ("H", "L")])
def test_fuzzy_region_tie_keeps_the_first_region(first, second):
    # both regions have the support 1, but the doubles of the first one add up to 0.9999999999999999
    frame = _fuzzyFrame([["a." + first, "a." + second]] * 3, [[0.7, 0.1], [0.2, 0.2], [0.1, 0.7]])
    for name, result in _fuzzyMiners(frame, 0.1, numRegions=1).items():
        assert set(result) == {frozenset(["a." + first])}, name


def test_fcpgrowth_boundaries(tmp_path):
    module = "fuzzyCorrelatedPattern.basic.FCPGrowth"
    path = str(tmp_path / "q.txt")

    def write(quantities):
        with open(path, "w") as file:
            file.writelines("a:%s\n" % quantity for quantity in quantities)

    # a.L and a.H both have the support 1.8: the tie goes to L
    write([4, 1, 4, 10, 11])
    assert set(_mined(module, path, 0.1, 0.1, numRegions=1)) == {frozenset(["a.L"])}
    # a.L has the support 0.6 = 0.15 * 4 and the ratio 0.6 / 1
    write([3, 10.1, 12, 12])
    assert frozenset(["a.L"]) in _mined(module, path, 0.15, 0.6, numRegions=0)


UNCERTAIN = [("uncertainFrequentPattern.basic." + name, None) for name in
             ("CUFPTree", "PUFGrowth", "TubeP", "TubeS", "UFGrowth")] + \
            [("uncertainFrequentPattern.basic.UVECLAT", "UVEclat")]


@pytest.mark.parametrize("probabilities, minSup", [([0.7, 0.2, 0.1], 1), ([0.1, 0.2, 0.3, 0.8], 0.35),
                                                   ([0.7, 0.2, 0.1, 0.4], "0.35")])
def test_uncertain_support_equal_to_minsup_is_reported(probabilities, minSup):
    import pandas as pd
    frame = pd.DataFrame({"TS": range(1, len(probabilities) + 1), "Transactions": [["a", "b"]] * len(probabilities),
                          "uncertain": [[x, 1.0] for x in probabilities]})
    plain = frame[["Transactions", "uncertain"]]
    neighbours = pd.DataFrame({"items": ["a", "b"], "Neighbours": [["b"], ["a"]]})
    weights = pd.DataFrame({"items": ["a", "b"], "weights": [1, 1]})
    results = {module: _mined(module, plain, minSup, name=name) for module, name in UNCERTAIN}
    results["GFPGrowth"] = _mined("uncertainGeoreferencedFrequentPattern.basic.GFPGrowth", plain, neighbours, minSup)
    for name in ("UPFPGrowth", "UPFPGrowthPlus"):
        results[name] = _mined("uncertainPeriodicFrequentPattern.basic." + name, frame, minSup, 100)
    results["WUFIM"] = _mined("weightedUncertainFrequentPattern.basic.WUFIM", plain, weights, minSup, minSup)
    support = pytest.approx(sum(probabilities))
    expected = {frozenset("a"): support, frozenset("b"): float(len(probabilities)), frozenset("ab"): support}
    assert results == {name: expected for name in results}


def test_wufim_weighted_support_equal_to_the_threshold_is_reported():
    import pandas as pd
    frame = pd.DataFrame({"Transactions": [["a"]] * 3, "uncertain": [[0.7], [0.2], [0.1]]})
    weights = pd.DataFrame({"items": ["a"], "weights": [0.3]})
    assert set(_mined("weightedUncertainFrequentPattern.basic.WUFIM", frame, weights, 1, 0.1)) == {frozenset("a")}


@pytest.mark.parametrize("minSup", [0.07, "0.07"])
def test_vbftmine_proportion_of_the_transactions(minSup):
    # 0.07 * 100 is 7.000000000000001 in double precision
    import pandas as pd
    frame = pd.DataFrame({"Transactions": [["a"]] * 7 + [["b"]] * 93})
    result = _mined("uncertainFaultTolerantFrequentPattern.VBFTMine", frame, minSup, minSup, 1, 0)
    assert result == {frozenset("a"): 7, frozenset("b"): 93}


@pytest.mark.parametrize("seed", range(3))
def test_fuzzy_and_uncertain_miners_against_an_exact_brute_force(seed):
    import itertools
    import random
    from fractions import Fraction
    import pandas as pd
    rng = random.Random(seed)
    for _ in range(8):
        size = rng.randint(3, 7)
        rows = [{item: rng.randint(1, 10) for item in rng.sample("abc", rng.randint(1, 3))} for _ in range(size)]
        for fuzzy in (True, False):
            supports = {}
            for length in (1, 2, 3):
                for items in itertools.combinations("abc", length):
                    total = Fraction(0)
                    for row in rows:
                        if all(item in row for item in items):
                            values = [Fraction(row[item], 10) for item in items]
                            product = Fraction(1)
                            for value in values:
                                product *= value
                            total += min(values) if fuzzy else product
                    if total:
                        supports[items] = total
            proportions = [x for x in (i / 1000 for i in range(1, 1000))
                           if Fraction(str(x)) * size in supports.values()]
            minSup = rng.choice(proportions or [0.3])
            suffix = ".L" if fuzzy else ""
            expected = {frozenset(item + suffix for item in items): pytest.approx(float(support))
                        for items, support in supports.items() if support >= Fraction(str(minSup)) * size}
            transactions = [[item + suffix for item in row] for row in rows]
            degrees = [[value / 10 for value in row.values()] for row in rows]
            if fuzzy:
                results = _fuzzyMiners(_fuzzyFrame(transactions, degrees), minSup)
            else:
                frame = pd.DataFrame({"Transactions": transactions, "uncertain": degrees})
                results = {module: _mined(module, frame, minSup, name=name) for module, name in UNCERTAIN}
            assert results == {name: expected for name in results}
