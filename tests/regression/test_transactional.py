"""Regression tests for the known bugs of the transactional group (second part of the bug list).

The families are AssociationRules, correlatedPattern, coveragePattern, faultTolerantFrequentPattern,
multipleMinimumSupportBasedFrequentPattern, relativeFrequentPattern and weightedFrequentPattern. Each test is named
after the bug that it guards against. The bug numbers are "<section> <n>" of the bug list, whose numbering restarts
twice: "cfmr" is the part on correlatedPattern, faultTolerantFrequentPattern, multipleMinimumSupportBasedFrequentPattern
and relativeFrequentPattern (bugs 1-20), and "cwa" the part on coveragePattern, weightedFrequentPattern and
AssociationRules (bugs 1-23).
"""

import contextlib
import gc
import inspect
import io
import itertools
import random
import runpy
import sys
import warnings

import pandas as pd
import pytest

from PAMI import InvalidThresholdError

from PAMI.AssociationRules.basic import confidence as confidenceModule
from PAMI.AssociationRules.basic.confidence import confidence
from PAMI.AssociationRules.basic.leverage import leverage
from PAMI.AssociationRules.basic.lift import lift
from PAMI.correlatedPattern.basic import CoMinePlus as coMinePlusModule
from PAMI.correlatedPattern.basic.CoMine import CoMine
from PAMI.correlatedPattern.basic.CoMinePlus import CoMinePlus
from PAMI.correlatedPattern.basic.CorrelatedECLAT import CorrelatedECLAT
from PAMI.coveragePattern.basic.CMine import CMine
from PAMI.coveragePattern.basic.CPPG import CPPG
from PAMI.coveragePattern.basic.FuzzyCMine import FuzzyCMine
from PAMI.faultTolerantFrequentPattern.basic.FTApriori import FTApriori
from PAMI.faultTolerantFrequentPattern.basic.FTECLAT import FTECLAT
from PAMI.faultTolerantFrequentPattern.basic.FTFPGrowth import FTFPGrowth
from PAMI.multipleMinimumSupportBasedFrequentPattern.basic import CFPGrowth as cfpGrowthModule
from PAMI.multipleMinimumSupportBasedFrequentPattern.basic import CFPGrowthPlus as cfpGrowthPlusModule
from PAMI.multipleMinimumSupportBasedFrequentPattern.basic.CFPGrowth import CFPGrowth
from PAMI.multipleMinimumSupportBasedFrequentPattern.basic.CFPGrowthPlus import CFPGrowthPlus
from PAMI.multipleMinimumSupportBasedFrequentPattern.basic.MSECLAT import MSECLAT
from PAMI.relativeFrequentPattern.basic.RSFPGrowth import RSFPGrowth
from PAMI.weightedFrequentPattern.basic import WFIM as wfimModule
from PAMI.weightedFrequentPattern.basic.WFIM import WFIM

EXAMPLE = [["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"], ["bread", "milk", "jam"],
           ["bread", "butter", "milk"]]
MIS = pd.DataFrame({"items": ["bread", "milk", "butter", "jam"], "MIS": [4, 4, 2, 2]})


def _db(rows=EXAMPLE):
    return pd.DataFrame({"Transactions": [list(t) for t in rows]})


def _quiet(call, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return call(*args, **kwargs)


def _mined(cls, *args, **kwargs):
    miner = cls(*args, **kwargs)
    _quiet(miner.mine)
    return miner


def _printed(miner):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        miner.mine()
    return out.getvalue()


def _norm(key):
    if isinstance(key, str):
        return frozenset(x for x in key.replace("\t", " ").split(" ") if x)
    return frozenset(key)


def _randomDatabases(seed, count, items="abcdefg", maxLength=5):
    rng = random.Random(seed)
    for _ in range(count):
        n = rng.randint(5, 16)
        yield rng, [rng.sample(items, rng.randint(1, maxLength)) for _ in range(n)]


def _patterns(db):
    items = sorted({i for t in db for i in t})
    for k in range(1, len(items) + 1):
        for c in itertools.combinations(items, k):
            yield c, sum(1 for t in db if set(c) <= set(t))


def _runMain(module, args, tmp_path):
    """Run the ``__main__`` block of a module with the given arguments; return the output and the exit status."""
    out = io.StringIO()
    old = sys.argv
    sys.argv = [module] + [str(a) for a in args]
    status = 0
    try:
        with contextlib.redirect_stdout(out), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            runpy.run_module(module, run_name="__main__")
    except SystemExit as exc:
        status = exc.code
    finally:
        sys.argv = old
    return out.getvalue(), status


def _writeTransactions(path, rows=EXAMPLE):
    path.write_text("".join("\t".join(t) + "\n" for t in rows))
    return path


# ----------------------------------------------------------------------------------------------------------------
# relativeFrequentPattern
# ----------------------------------------------------------------------------------------------------------------

def test_cfmr1_RSFPGrowth_supports_equal_brute_force():
    miner = _mined(RSFPGrowth, _db(), minSup=2, minRS=0.5)
    assert miner.getPatterns()["butter\tbread\t"] == "3 : 1.0"
    for trial, (rng, db) in enumerate(_randomDatabases(7, 120)):
        n = len(db)
        minSup = [rng.randint(1, 4), rng.choice([0.1, 0.2, 0.3]), str(rng.randint(1, 4))][trial % 3]
        count = minSup * n if isinstance(minSup, float) else int(minSup)
        minRS = rng.choice([1e-9, 0.3, 0.5, 0.7, 1.0])      # thresholds must be greater than 0
        sup1 = {i: sum(i in t for t in db) for t in db for i in t}
        expected = {frozenset(c): s for c, s in _patterns(db)
                    if s >= count and s / min(sup1[i] for i in c) >= minRS}
        got = {_norm(k): int(v.split(" : ")[0]) for k, v in _mined(RSFPGrowth, _db(db), minSup, minRS).getPatterns().items()}
        assert got == expected, (db, minSup, minRS)


def test_cfmr1_RSFPGrowth_counts_a_repeated_item_once(tmp_path):
    # found while fixing cfmr 1: an item repeated in a line of a file was counted twice
    path = _writeTransactions(tmp_path / "db.txt", [["a", "a", "b"], ["a", "b"], ["c"]])
    got = _mined(RSFPGrowth, str(path), 1, 1e-9).getPatterns()
    assert {_norm(k): v for k, v in got.items()} == {frozenset("a"): "2 : 1.0", frozenset("b"): "2 : 1.0",
                                                      frozenset("ab"): "2 : 1.0", frozenset("c"): "1 : 1.0"}


def test_cfmr2_RSFPGrowth_dataframe_patterns_without_trailing_space():
    frame = _mined(RSFPGrowth, _db(), minSup=2, minRS=0.5).getPatternsAsDataFrame()
    assert all(p == p.strip() for p in frame["Patterns"])


# ----------------------------------------------------------------------------------------------------------------
# correlatedPattern
# ----------------------------------------------------------------------------------------------------------------

def _correlated(db, minSup, minAllConf):
    sup1 = {i: sum(i in t for t in db) for t in db for i in t}
    return {frozenset(c): s for c, s in _patterns(db) if s >= minSup and s / max(sup1[i] for i in c) >= minAllConf}


def test_cfmr3_CoMinePlus_bound_removes_items():
    # c and d occur in every transaction, a and b rarely: with minAllConf = 0.5, c and d are pruned from the
    # conditional trees of a and b, so CoMinePlus builds fewer tree nodes than CoMine
    db = [["a", "c", "d"], ["b", "c", "d"], ["c", "d"], ["c", "d"], ["a", "b", "c", "d"], ["c", "d"]]
    counts = {}
    original = coMinePlusModule._Node.__init__
    for cls in (CoMine, CoMinePlus):
        module = sys.modules[cls.__module__]
        created = [0]
        nodeInit = module._Node.__init__

        def counting(self, *args, _init=nodeInit, _created=created):
            _created[0] += 1
            _init(self, *args)

        module._Node.__init__ = counting
        try:
            miner = _mined(cls, _db(db), 1, 0.5)
        finally:
            module._Node.__init__ = nodeInit
        counts[cls.__name__] = created[0]
        assert {_norm(k): v[0] for k, v in miner.getPatterns().items()} == _correlated(db, 1, 0.5)
    assert coMinePlusModule._Node.__init__ is original
    assert counts["CoMinePlus"] < counts["CoMine"]


def test_cfmr3_CoMinePlus_equals_brute_force():
    for trial, (rng, db) in enumerate(_randomDatabases(11, 100)):
        minSup = [rng.randint(1, 4), rng.choice([0.1, 0.2, 0.3]), str(rng.randint(1, 4))][trial % 3]
        count = minSup * len(db) if isinstance(minSup, float) else int(minSup)
        minAllConf = rng.choice([1e-9, 0.2, 0.5, 0.7, 1.0])      # thresholds must be greater than 0
        expected = _correlated(db, count, minAllConf)
        for cls in (CoMine, CoMinePlus, CorrelatedECLAT):
            got = {_norm(k): v[0] for k, v in _mined(cls, _db(db), minSup, minAllConf).getPatterns().items()}
            assert got == expected, (cls.__name__, db, minSup, minAllConf)


def test_cfmr4_CoMinePlus_minAllConf_zero_is_invalid_and_a_tiny_ratio_keeps_every_pattern():
    # a threshold of 0 raises InvalidThresholdError; the smallest positive ratio keeps every frequent pattern
    with pytest.raises(InvalidThresholdError, match="minAllConf"):
        CoMinePlus(_db(), 2, 0)
    miner = _mined(CoMinePlus, _db(), 2, 1e-9)
    assert {_norm(k): v[0] for k, v in miner.getPatterns().items()} == _correlated(EXAMPLE, 2, 0)


def test_cfmr5_CoMinePlus_message_names_CoMinePlus():
    assert "using CoMinePlus algorithm" in _printed(CoMinePlus(_db(), 2, 0.5))


@pytest.mark.parametrize("make", [
    lambda: CoMine(_db(), 0.4, 0.5), lambda: CoMinePlus(_db(), 0.4, 0.5), lambda: CorrelatedECLAT(_db(), 0.4, 0.5),
    lambda: FTApriori(_db(), 0.4, 0.4, 1, 1), lambda: FTECLAT(_db(), 0.4, 0.4, 1, 1),
    lambda: FTFPGrowth(_db(), 0.4, 0.4, 1, 1), lambda: RSFPGrowth(_db(), 0.4, 0.5)],
    ids=["CoMine", "CoMinePlus", "CorrelatedECLAT", "FTApriori", "FTECLAT", "FTFPGrowth", "RSFPGrowth"])
def test_cfmr6_second_mine_gives_the_same_result(make):
    miner = make()
    _quiet(miner.mine)
    first = dict(miner.getPatterns())
    _quiet(miner.mine)
    assert first and dict(miner.getPatterns()) == first
    assert miner._minSup == pytest.approx(2.0)


@pytest.mark.parametrize("cls", [CoMine, CoMinePlus, CorrelatedECLAT])
def test_cfmr7_correlated_dataframe_patterns_without_spaces_around(cls):
    frame = _mined(cls, _db(), 2, 0.5).getPatternsAsDataFrame()
    assert set(frame["Patterns"]) >= {"bread", "milk bread"}


# ----------------------------------------------------------------------------------------------------------------
# multipleMinimumSupportBasedFrequentPattern
# ----------------------------------------------------------------------------------------------------------------

def _misPatterns(db, mis):
    items = sorted({i for t in db for i in t if i in mis})
    out = {}
    for k in range(1, len(items) + 1):
        for c in itertools.combinations(items, k):
            s = sum(1 for t in db if set(c) <= set(t))
            if s >= min(mis[i] for i in c):
                out[frozenset(c)] = s
    return out


def test_cfmr8_CFPGrowthPlus_prunes_with_the_conditional_minimum_support():
    rng = random.Random(1)
    db = [rng.sample("abcdefghijklmnop", rng.randint(2, 10)) for _ in range(300)]
    items = sorted({i for t in db for i in t})
    mis = pd.DataFrame({"items": items, "MIS": [rng.choice([15, 45, 90, 150]) for _ in items]})
    trees = {}
    for module, cls in ((cfpGrowthModule, CFPGrowth), (cfpGrowthPlusModule, CFPGrowthPlus)):
        created = [0]
        treeInit = module._Tree.__init__

        def counting(self, _init=treeInit, _created=created):
            _created[0] += 1
            _init(self)

        module._Tree.__init__ = counting
        try:
            miner = _mined(cls, _db(db), mis)
        finally:
            module._Tree.__init__ = treeInit
        trees[cls.__name__] = created[0]
        expected = _misPatterns(db, dict(zip(mis["items"], mis["MIS"])))
        assert {_norm(k): v for k, v in miner.getPatterns().items()} == expected
    assert trees["CFPGrowthPlus"] < trees["CFPGrowth"] / 2


def test_cfmr8_multiple_minimum_support_miners_equal_brute_force():
    for trial, (rng, db) in enumerate(_randomDatabases(5, 100)):
        items = sorted({i for t in db for i in t})
        kind = trial % 3
        if kind == 0:
            mis = {i: rng.randint(1, 8) for i in items}
            counts = mis
        elif kind == 1:
            mis = {i: rng.choice([0.1, 0.2, 0.3, 0.5]) for i in items}
            counts = {i: v * len(db) for i, v in mis.items()}
        else:
            mis = {i: str(rng.randint(1, 8)) for i in items}
            counts = {i: int(v) for i, v in mis.items()}
        expected = _misPatterns(db, counts)
        frame = pd.DataFrame({"items": list(mis), "MIS": list(mis.values())})
        for cls in (CFPGrowth, CFPGrowthPlus, MSECLAT):
            got = {_norm(k): v for k, v in _mined(cls, _db(db), frame).getPatterns().items()}
            assert got == expected, (cls.__name__, db, mis)


def test_cfmr9_CFPGrowth_message_names_CFPGrowth():
    assert "using CFPGrowth algorithm" in _printed(CFPGrowth(_db(), MIS))
    assert "using CFPGrowthPlus algorithm" in _printed(CFPGrowthPlus(_db(), MIS))


def test_cfmr10_CFPGrowth_prints_no_debug_output(tmp_path):
    misFile = tmp_path / "MIS.txt"
    misFile.write_text("bread\t4\nmilk\t4\nbutter\t2\njam\t2\n")
    output = _printed(CFPGrowth(_db(), str(misFile)))
    assert output == "Frequent patterns were generated successfully using CFPGrowth algorithm\n"
    output = _printed(CFPGrowth(_db(), pd.DataFrame({"items": [], "MIS": []})))
    assert "its empty" not in output


def test_cfmr11_CFPGrowth_main_with_wrong_arguments(tmp_path):
    output, status = _runMain("PAMI.multipleMinimumSupportBasedFrequentPattern.basic.CFPGrowth", [], tmp_path)
    assert status == 1 and "Usage:" in output and "successfully" not in output


def test_cfmr12_item_without_MIS_and_float_MIS():
    partial = pd.DataFrame({"items": ["bread", "milk", "butter"], "MIS": [4, 4, 2]})
    expected = _misPatterns(EXAMPLE, {"bread": 4, "milk": 4, "butter": 2})
    for cls in (CFPGrowth, CFPGrowthPlus, MSECLAT):
        assert {_norm(k): v for k, v in _mined(cls, _db(), partial).getPatterns().items()} == expected
    proportions = pd.DataFrame({"items": ["bread", "milk", "butter", "jam"], "MIS": [0.8, 0.8, 0.4, 0.4]})
    expected = _misPatterns(EXAMPLE, {"bread": 4, "milk": 4, "butter": 2, "jam": 2})
    for cls in (CFPGrowth, CFPGrowthPlus, MSECLAT):
        assert {_norm(k): v for k, v in _mined(cls, _db(), proportions).getPatterns().items()} == expected


def test_cfmr12_CFPGrowth_counts_a_repeated_item_once(tmp_path):
    # found while fixing cfmr 1 and 12: an item repeated in a line of a file was counted twice
    path = _writeTransactions(tmp_path / "db.txt", [["a", "a", "b"], ["a", "b"], ["c"]])
    mis = pd.DataFrame({"items": ["a", "b", "c"], "MIS": [1, 1, 1]})
    expected = {frozenset("a"): 2, frozenset("b"): 2, frozenset("ab"): 2, frozenset("c"): 1}
    for cls in (CFPGrowth, CFPGrowthPlus, MSECLAT):
        assert {_norm(k): v for k, v in _mined(cls, str(path), mis).getPatterns().items()} == expected, cls.__name__


# ----------------------------------------------------------------------------------------------------------------
# faultTolerantFrequentPattern
# ----------------------------------------------------------------------------------------------------------------

def test_cfmr14_fault_tolerant_item_support_within_the_supporting_transactions():
    for trial, (rng, db) in enumerate(_randomDatabases(13, 100, items="abcdef", maxLength=4)):
        n = len(db)
        kind = trial % 3
        if kind == 0:
            minSup, itemSup = rng.randint(1, 6), rng.randint(1, 5)
            counts = (minSup, itemSup)
        elif kind == 1:
            minSup, itemSup = rng.choice([0.2, 0.4, 0.6]), rng.choice([0.1, 0.3, 0.5])
            counts = (minSup * n, itemSup * n)
        else:
            minSup, itemSup = str(rng.randint(1, 6)), str(rng.randint(1, 5))
            counts = (int(minSup), int(itemSup))
        minLength, delta = rng.randint(1, 3), rng.randint(0, 2)
        items = sorted({i for t in db for i in t})
        expected = {}
        for k in range(1, len(items) + 1):
            for c in itertools.combinations(items, k):
                cover = [t for t in db if len(set(c) & set(t)) >= k - delta]
                if (len(cover) >= counts[0] and k >= minLength
                        and all(sum(i in t for t in cover) >= counts[1] for i in c)):
                    expected[frozenset(c)] = len(cover)
        for cls in (FTApriori, FTECLAT, FTFPGrowth):
            got = {_norm(k): v for k, v in
                   _mined(cls, _db(db), minSup, itemSup, minLength, delta).getPatterns().items()}
            assert got == expected, (cls.__name__, db, minSup, itemSup, minLength, delta)


# ----------------------------------------------------------------------------------------------------------------
# All four families
# ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("make", [
    lambda: CoMine(_db(), 2, 0.5), lambda: CoMinePlus(_db(), 2, 0.5), lambda: CorrelatedECLAT(_db(), 2, 0.5),
    lambda: FTApriori(_db(), 2, 2, 1, 1), lambda: FTECLAT(_db(), 2, 2, 1, 1), lambda: FTFPGrowth(_db(), 2, 2, 1, 1),
    lambda: CFPGrowth(_db(), MIS), lambda: CFPGrowthPlus(_db(), MIS), lambda: MSECLAT(_db(), MIS),
    lambda: RSFPGrowth(_db(), 2, 0.5), lambda: CMine(_db(), 0.2, 0.8, 0.5), lambda: CPPG(_db(), 0.2, 0.8, 0.5)],
    ids=["CoMine", "CoMinePlus", "CorrelatedECLAT", "FTApriori", "FTECLAT", "FTFPGrowth", "CFPGrowth",
         "CFPGrowthPlus", "MSECLAT", "RSFPGrowth", "CMine", "CPPG"])
def test_cfmr18_save_closes_the_file(make, tmp_path):
    miner = make()
    _quiet(miner.mine)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        miner.save(str(tmp_path / "out.txt"), "txt")
        gc.collect()
    assert not [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert (tmp_path / "out.txt").read_text().count("\n") == len(miner.getPatterns())


@pytest.mark.parametrize("make", [lambda: RSFPGrowth(_db(), 2, 0.5), lambda: CFPGrowth(_db(), MIS),
                                  lambda: CFPGrowthPlus(_db(), MIS)], ids=["RSFPGrowth", "CFPGrowth", "CFPGrowthPlus"])
def test_cfmr19_deprecation_message_names_startMine(make):
    miner = make()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _quiet(miner.startMine)
    assert any("'startMine()' is deprecated" in str(w.message) and "'mine()'" in str(w.message) for w in caught)


# ----------------------------------------------------------------------------------------------------------------
# coveragePattern
# ----------------------------------------------------------------------------------------------------------------

def _coverage(db, minRF, minCS, maxOR):
    """Coverage patterns with proportions minRF and minCS; items sorted by decreasing support, ties by first occurrence."""
    n, first = len(db), {}
    for t in db:
        for i in t:
            first.setdefault(i, len(first))
    tids = {i: {k for k, t in enumerate(db) if i in t} for i in first}
    items = sorted([i for i in tids if len(tids[i]) >= minRF * n], key=lambda i: (-len(tids[i]), first[i]))
    out = {}
    for k in range(1, len(items) + 1):
        for c in itertools.combinations(items, k):
            covered, ok = set(tids[c[0]]), True
            for j in c[1:]:
                if len(covered & tids[j]) > maxOR * len(tids[j]):
                    ok = False
                    break
                covered |= tids[j]
            if ok and len(covered) >= minCS * n:
                out[frozenset(c)] = len(covered)
    return out


def test_cwa1_coverage_int_thresholds_are_counts():
    # minRF = 1 keeps every item that occurs once (jam included); minCS = 4 is four of the five transactions
    for cls in (CMine, CPPG):
        got = {_norm(k): v for k, v in _mined(cls, _db(), 1, 4, 0.5).getPatterns().items()}
        assert got == _coverage(EXAMPLE, 1 / 5, 4 / 5, 0.5)
        assert frozenset({"butter", "jam"}) in got
    for trial, (rng, db) in enumerate(_randomDatabases(17, 100, maxLength=3)):
        n = len(db)
        minRF, minCS = [(rng.randint(1, 4), rng.randint(1, n)), (rng.choice([0.1, 0.2, 0.3]), rng.choice([0.3, 0.7])),
                        (str(rng.randint(1, 4)), str(rng.randint(1, n)))][trial % 3]
        proportion = [float(v) / n if not isinstance(v, float) else v for v in (minRF, minCS)]
        maxOR = rng.choice([1e-9, 0.2, 0.5, 1.0])      # thresholds must be greater than 0
        expected = _coverage(db, proportion[0], proportion[1], maxOR)
        for cls in (CMine, CPPG):
            got = {_norm(k): v for k, v in _mined(cls, _db(db), minRF, minCS, maxOR).getPatterns().items()}
            assert got == expected, (cls.__name__, db, minRF, minCS, maxOR)


def test_cwa2_cwa3_cuCMine_filters_minCS_and_splits_strings():
    pytest.importorskip("cupy")
    from PAMI.coveragePattern.cuda.cuCMine import cuCMine
    rows = pd.DataFrame({"Transactions": ["\t".join(t) for t in EXAMPLE]})
    got = {_norm(k): v for k, v in _mined(cuCMine, rows, 0.2, 0.8, 0.5).getPatterns().items()}
    assert got == _coverage(EXAMPLE, 0.2, 0.8, 0.5)


def test_cwa4_CPPG_main_mines_once(tmp_path):
    inputFile = _writeTransactions(tmp_path / "db.txt")
    output, status = _runMain("PAMI.coveragePattern.basic.CPPG", [inputFile, tmp_path / "o.txt", 0.2, 0.8, 0.5], tmp_path)
    assert status == 0 and output.count("successfully") == 1
    output, status = _runMain("PAMI.coveragePattern.basic.CPPG", [inputFile], tmp_path)
    assert status == 1 and "Usage:" in output


def test_cwa5_CPPG_range_check_uses_proportions():
    with pytest.raises(Exception, match="range"):
        _quiet(CPPG(_db(), 0.2, 1.5, 0.5).mine)
    with pytest.raises(Exception, match="range"):
        _quiet(CPPG(_db(), 0.2, 0.8, 2.0).mine)
    _quiet(CPPG(_db(), 1, 5, 0.5).mine)  # counts up to the number of transactions are in range


def test_cwa7_coverage_messages_without_stray_spaces():
    assert _printed(CMine(_db(), 0.2, 0.8, 0.5)).endswith("using CMine algorithm\n")
    assert _printed(CPPG(_db(), 0.2, 0.8, 0.5)).endswith("using CPPG algorithm\n")


def test_cwa8_FuzzyCMine_message_results_and_main(tmp_path):
    db = pd.DataFrame({"Transactions": [["bread", "milk"], ["bread", "butter"]],
                       "fuzzyValues": [[1.0, 0.5], [0.5, 1.0]]})
    miner = FuzzyCMine(db, 0.2, 0.5, 0.5)
    assert "successfully" in _printed(miner)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        miner.printResults()
    assert "Total Memory in USS" in out.getvalue() and "Total ExecutionTime in seconds" in out.getvalue()
    inputFile = tmp_path / "fuzzy.txt"
    inputFile.write_text("bread\tmilk:1.0\t0.5\nbread\tbutter:0.5\t1.0\n")
    output, status = _runMain("PAMI.coveragePattern.basic.FuzzyCMine", [inputFile, tmp_path / "o.txt", 0.2, 0.5, 0.5],
                              tmp_path)
    assert status == 0 and (tmp_path / "o.txt").exists()
    output, status = _runMain("PAMI.coveragePattern.basic.FuzzyCMine", [], tmp_path)
    assert status == 1 and "Usage:" in output


# ----------------------------------------------------------------------------------------------------------------
# weightedFrequentPattern
# ----------------------------------------------------------------------------------------------------------------

WEIGHTS = pd.DataFrame({"items": ["bread", "milk", "butter", "jam"], "weights": [0.6, 0.8, 1.0, 0.9]})


def test_cwa10_WFIM_main_mines_once(tmp_path):
    inputFile = _writeTransactions(tmp_path / "db.txt")
    weightFile = tmp_path / "w.txt"
    weightFile.write_text("bread\t0.6\nmilk\t0.8\nbutter\t1.0\njam\t0.9\n")
    output, status = _runMain("PAMI.weightedFrequentPattern.basic.WFIM",
                              [inputFile, tmp_path / "o.txt", weightFile, 2, 0.5], tmp_path)
    assert status == 0 and output.count("successfully") == 1
    output, status = _runMain("PAMI.weightedFrequentPattern.basic.WFIM", [inputFile], tmp_path)
    assert status == 1 and "Usage:" in output


def test_cwa11_WFIM_dataframe_patterns_without_trailing_space():
    frame = _mined(WFIM, _db(), WEIGHTS, 2, 0.5).getPatternsAsDataFrame()
    assert set(frame["Patterns"]) == {"bread", "butter", "butter bread", "milk", "milk bread"}


def test_cwa12_WFIM_message_names_WFIM():
    assert "using WFIM algorithm" in _printed(WFIM(_db(), WEIGHTS, 2, 0.5))


def test_cwa13_WFIM_state_is_per_instance():
    for name in ("_minSup", "_minWeight", "_maxWeight", "_weights", "_rankWeights"):
        assert not hasattr(wfimModule, name)
    for name in ("_MIS", "_minMIS"):
        assert not hasattr(cfpGrowthModule, name)
    # a miner whose tree is grown after another miner has run keeps its own thresholds
    low, high = WFIM(_db(), WEIGHTS, 1, 0.1), WFIM(_db(), WEIGHTS, 3, 0.9)
    _quiet(low.mine)
    lowPatterns = dict(low.getPatterns())
    _quiet(high.mine)
    _quiet(low.mine)
    assert low.getPatterns() == lowPatterns and len(high.getPatterns()) < len(lowPatterns)


def test_cwa13_WFIM_equals_brute_force():
    for trial, (rng, db) in enumerate(_randomDatabases(23, 100, items="abcdef", maxLength=4)):
        weights = {i: rng.choice([0.2, 0.5, 0.8, 1.0, 1.5]) for i in "abcdef" if rng.random() < 0.9}
        minSup = [rng.randint(1, 5), rng.choice([0.1, 0.3, 0.5]), str(rng.randint(1, 5))][trial % 3]
        count = minSup * len(db) if isinstance(minSup, float) else int(minSup)
        minWeight = rng.choice([0.3, 0.6, 1.0])
        expected = {}
        for c, s in _patterns(db):
            w = sum(weights.get(i, 0) for i in c) / len(c)
            if s and w * s >= count and not (s < count and w < minWeight):
                expected[frozenset(c)] = s
        frame = pd.DataFrame({"items": list(weights), "weights": list(weights.values())})
        got = {_norm(k): v for k, v in _mined(WFIM, _db(db), frame, minSup, minWeight).getPatterns().items()}
        assert got == expected, (db, weights, minSup, minWeight)


def test_cwa15_WFIM_annotations():
    parameters = inspect.signature(WFIM.__init__).parameters
    assert "float" in str(parameters["minWeight"].annotation) and "int" in str(parameters["minSup"].annotation)
    assert "float" in str(parameters["minSup"].annotation)


# ----------------------------------------------------------------------------------------------------------------
# AssociationRules
# ----------------------------------------------------------------------------------------------------------------

def _frequentFile(tmp_path, proportions=False):
    path = tmp_path / "patterns.txt"
    lines = []
    for c, s in _patterns(EXAMPLE):
        if s >= 2:
            lines.append("\t".join(c) + ":" + (str(s / 5) if proportions else str(s)))
    path.write_text("\n".join(lines) + "\n")
    return path


def test_cwa16_second_mine_does_not_duplicate_rules(tmp_path):
    patterns = str(_frequentFile(tmp_path))
    for miner in (confidence(patterns, 0.7), lift(patterns, 0.8, dbLen=5), leverage(patterns, -1.0, dbLen=5)):
        _quiet(miner.mine)
        first = list(miner.getAssociationRules())
        _quiet(miner.mine)
        assert first and miner.getAssociationRules() == first


def test_cwa17_rule_mains_mine_once(tmp_path):
    patterns = _frequentFile(tmp_path, proportions=True)
    for module, args in (("confidence", [0.7]), ("lift", [0.5]), ("leverage", [-1.0, 5])):
        out = tmp_path / ("%s.txt" % module)
        output, status = _runMain("PAMI.AssociationRules.basic." + module, [patterns, out] + args, tmp_path)
        assert status == 0 and output.count("successfully") == 1
        rules = out.read_text().splitlines()[1:]
        assert rules and len(rules) == len(set(rules))


def test_cwa18_leverage_main_reads_dbLen(tmp_path):
    patterns = _frequentFile(tmp_path)
    out = tmp_path / "rules.txt"
    for extra in ([], ["\t"]):
        output, status = _runMain("PAMI.AssociationRules.basic.leverage", [patterns, out, -1.0, 5] + extra, tmp_path)
        assert status == 0
        expected = _mined(leverage, str(patterns), -1.0, dbLen=5).getAssociationRules()
        assert len(out.read_text().splitlines()) == len(expected) + 1
    output, status = _runMain("PAMI.AssociationRules.basic.leverage", [patterns], tmp_path)
    assert status == 1 and "Usage:" in output


def test_cwa19_counts_need_the_number_of_transactions(tmp_path):
    # without an item in every transaction, the largest support (3) is not the number of transactions (4)
    rows = [["a", "b"], ["a"], ["b", "c"], ["a", "c"]]
    path = tmp_path / "p.txt"
    path.write_text("".join("\t".join(c) + ":%d\n" % s for c, s in _patterns(rows) if s >= 1))
    for cls, threshold in ((lift, 1e-9), (leverage, -1.0)):      # minLift must be greater than 0; minLev may be negative
        with pytest.raises(ValueError, match="dbLen"):
            _quiet(cls(str(path), threshold).mine)
        rules = _mined(cls, str(path), threshold, dbLen=4).getAssociationRules()
        support = {r[:2]: r[2] for r in rules}
        assert support[(("a",), ("b",))] == pytest.approx(0.25)
        value = {r[:2]: r[3] for r in rules}[(("a",), ("b",))]
        assert value == pytest.approx(0.25 / (0.75 * 0.5) if cls is lift else 0.25 - 0.75 * 0.5)
    # supports written as integers are counts, even if none exceeds 1
    ones = tmp_path / "ones.txt"
    ones.write_text("a:1\nb:1\na\tb:1\n")
    rule = _mined(lift, str(ones), 1e-9, dbLen=2).getAssociationRules()[0]
    assert rule[2] == pytest.approx(0.5) and rule[3] == pytest.approx(0.5 / (0.5 * 0.5))


def test_cwa20_missing_subset_has_a_clear_message(tmp_path):
    path = tmp_path / "maximal.txt"
    path.write_text("bread\tbutter\tmilk:2\n")
    for miner in (confidence(str(path), 0.5), lift(str(path), 0.5, dbLen=5), leverage(str(path), -1.0, dbLen=5)):
        with pytest.raises(KeyError, match="closed, maximal or top-k"):
            _quiet(miner.mine)


def test_cwa21_leverage_defines_getAssociationRules_once():
    assert inspect.getsource(leverage).count("def getAssociationRules(self)") == 1


def test_confidence_reads_supports_as_proportions(tmp_path):
    # an extra bug found while fixing cwa 16-20: confidence read the supports with int(), which fails on proportions
    rules = _mined(confidence, str(_frequentFile(tmp_path, proportions=True)), 0.7).getAssociationRules()
    counts = _mined(confidence, str(_frequentFile(tmp_path)), 0.7).getAssociationRules()
    assert [(a, c, round(v, 9)) for a, c, s, v in rules] == [(a, c, round(v, 9)) for a, c, s, v in counts]
    assert confidenceModule._readSupport("0.4") == 0.4 and confidenceModule._readSupport("3") == 3
