"""Regression tests for the known bugs of periodicFrequentPattern and partialPeriodicPattern.

Each test is named after the bug that it guards against; the numbers refer to the bug list of the
periodic group (PSGrowth periodicity, PFPMC keys, GThreePGrowth thresholds and pruning, thresholds given as
proportions, data-frame columns, messages, command-line programs and parsing). The Spark tests run in local
mode and are skipped without pyspark. There is no GPU here: for the GPU miners, cupy, cudf and pycuda are replaced
by small stand-ins whose kernels compute the values by their definitions, so that those tests check the host-side
code, not the CUDA kernels.
"""

import contextlib
import importlib
import io
import itertools
import os
import random
import runpy
import sys
import types
import warnings

import numpy as np
import pandas as pd
import pytest

# runpy warns that the module of a command-line program is already imported; that is expected here
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def _mine(cls, *args):
    obj = cls(*args)
    with contextlib.redirect_stdout(io.StringIO()):
        obj.mine()
    return obj


def _keys(patterns):
    return {frozenset(x for x in k.replace('\t', ' ').split(' ') if x): v for k, v in patterns.items()}


def _frame(rows):
    return pd.DataFrame({"TS": [t for t, _ in rows], "Transactions": [items for _, items in rows]})


def _periodicity(ts, last):
    return max(b - a for a, b in zip([0] + ts, ts + [last]))


def _periodicSupport(ts, period):
    return sum(1 for a, b in zip(ts, ts[1:]) if b - a <= period)


def _subsets(rows):
    items = sorted({i for _, t in rows for i in t})
    for k in range(1, len(items) + 1):
        for c in itertools.combinations(items, k):
            ts = [s for s, t in rows if set(c) <= set(t)]
            if ts:
                yield frozenset(c), ts


RUNNING = [(1, ["bread", "milk"]), (2, ["bread", "butter", "milk"]), (3, ["bread", "butter"]),
           (4, ["bread", "milk", "jam"]), (6, ["bread", "butter", "milk"])]


# 1. PSGrowth overestimated the periodicity when interval summaries of different branches overlapped
def test_PSGrowth_periodicity_is_exact():
    from PAMI.periodicFrequentPattern.basic.PSGrowth import PSGrowth
    rows = [(2, list("fdca")), (3, list("fedb")), (6, list("af")), (8, list("edb")), (9, list("ecfa")),
            (10, list("bedc")), (12, list("ebf")), (14, list("ca")), (15, list("f")), (16, list("de")),
            (17, list("fc")), (20, list("fade")), (23, list("c")), (24, list("ebd"))]
    got = _keys(_mine(PSGrowth, _frame(rows), 1, 8).getPatterns())
    assert got[frozenset("de")] == [6, 6]
    expected = {c: [len(ts), _periodicity(ts, 24)] for c, ts in _subsets(rows) if _periodicity(ts, 24) <= 8}
    assert {k: list(v) for k, v in got.items()} == expected


# 2. PFPMC split the keys on any whitespace, so that items with a space were never joined
def test_PFPMC_items_with_spaces():
    from PAMI.periodicFrequentPattern.basic.PFPMC import PFPMC
    rows = [(t, ["ice cream", "milk"]) for t in range(1, 5)]
    got = _mine(PFPMC, _frame(rows), 2, 2).getPatterns()
    assert {k: v[:2] for k, v in got.items()} == {"ice cream": [4, 1], "milk": [4, 1], "ice cream\tmilk": [4, 1]}


# 5. GThreePGrowth pruned by the relative periodic support, which is not anti-monotone
def test_GThreePGrowth_relativePS_does_not_prune():
    from PAMI.partialPeriodicPattern.basic.GThreePGrowth import GThreePGrowth
    rows = [(3, ['c', 'f']), (5, ['e']), (10, ['f', 'e']), (22, ['d']), (25, ['d', 'b', 'c']),
            (28, ['a', 'f', 'c', 'b']), (32, ['b', 'a', 'c', 'd']), (33, ['b', 'c', 'd', 'f']),
            (34, ['f', 'e', 'c', 'd']), (42, ['a']), (51, ['a']), (52, ['d', 'a', 'e']), (55, ['e', 'b']),
            (60, ['e', 'a', 'f']), (64, ['e']), (68, ['f', 'c']), (70, ['b', 'c']), (76, ['e', 'b', 'f', 'a'])]
    sup = {i: sum(i in t for _, t in rows) for i in "abcdef"}
    expected = {}
    for c, ts in _subsets(rows):
        ps = _periodicSupport(ts, 4)
        rps = 1 if len(c) == 1 else ps / (min(sup[i] for i in c) - 1)
        if ps >= 1 and rps >= 0.2:
            expected[c] = ps
    got = {k: v[0] for k, v in _keys(_mine(GThreePGrowth, _frame(rows), 1, 4, 0.2).getPatterns()).items()}
    assert frozenset("cdf") in got
    assert got == expected


# 6, 7. GThreePGrowth: a str with a decimal point raised TypeError, and '40%' was not scaled
def test_GThreePGrowth_str_thresholds():
    from PAMI.partialPeriodicPattern.basic.GThreePGrowth import GThreePGrowth
    db = _frame(RUNNING)
    asCount = _mine(GThreePGrowth, db, 2, 2, 0).getPatterns()
    assert _mine(GThreePGrowth, db, '0.4', 2, 0).getPatterns() == asCount       # 0.4 * 5 transactions = 2
    assert _mine(GThreePGrowth, db, '40%', 2, 0).getPatterns() == asCount
    assert _mine(GThreePGrowth, db, '2', 2, 0).getPatterns() == asCount
    assert '%s' % sorted(_mine(GThreePGrowth, db, '80%', 2, 0).getPatterns()) == "['bread ']"   # PS >= 4


# 11. a float maxPer (period) is a proportion of the largest timestamp, a float minSup (minPS) of the number of
# transactions
PF_MINERS = [("PAMI.periodicFrequentPattern.basic.PFPGrowth", "PFPGrowth"),
             ("PAMI.periodicFrequentPattern.basic.PFPGrowthPlus", "PFPGrowthPlus"),
             ("PAMI.periodicFrequentPattern.basic.PFECLAT", "PFECLAT"),
             ("PAMI.periodicFrequentPattern.basic.PFPMC", "PFPMC"),
             ("PAMI.periodicFrequentPattern.basic.PSGrowth", "PSGrowth"),
             ("PAMI.periodicFrequentPattern.closed.CPFPMiner", "CPFPMiner"),
             ("PAMI.periodicFrequentPattern.maximal.MaxPFGrowth", "MaxPFGrowth")]
PP_MINERS = [("PAMI.partialPeriodicPattern.basic.PPPGrowth", "PPPGrowth", ()),
             ("PAMI.partialPeriodicPattern.basic.PPP_ECLAT", "PPP_ECLAT", ()),
             ("PAMI.partialPeriodicPattern.basic.GThreePGrowth", "GThreePGrowth", (0,)),
             ("PAMI.partialPeriodicPattern.closed.PPPClose", "PPPClose", ()),
             ("PAMI.partialPeriodicPattern.maximal.Max3PGrowth", "Max3PGrowth", ())]
# 4 transactions over the time span 0..40: a proportion 0.25 of the transactions is 1, of the time span 10
GAPS = [(10, ["a", "b"]), (20, ["a", "b"]), (30, ["a"]), (40, ["a", "b"])]


@pytest.mark.parametrize("module,name", PF_MINERS)
def test_float_maxPer_is_proportion_of_largest_timestamp(module, name):
    cls = getattr(importlib.import_module(module), name)
    asCount = _keys(_mine(cls, _frame(GAPS), 1, 10).getPatterns())
    assert asCount, name
    assert _keys(_mine(cls, _frame(GAPS), 0.25, 0.25).getPatterns()) == asCount
    assert _keys(_mine(cls, _frame(GAPS), '0.25', '0.25').getPatterns()) == asCount
    assert _keys(_mine(cls, _frame(GAPS), 0.75, '10').getPatterns()) == _keys(_mine(cls, _frame(GAPS), 3, 10).getPatterns())


@pytest.mark.parametrize("seed", range(20))
def test_PFPGrowth_counts_repeated_items_once(seed, tmp_path):
    from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth
    rng = random.Random(seed)
    # items are drawn with replacement, so that they repeat within a transaction
    rows = [(ts, [rng.choice("abcde") for _ in range(rng.randint(1, 7))]) for ts in range(1, 16)]
    path = tmp_path / "db.txt"
    path.write_text("".join("\t".join([str(ts)] + items) + "\n" for ts, items in rows))
    expected = {pattern: [len(ts), _periodicity(ts, 15)] for pattern, ts in _subsets(rows)
                if len(ts) >= 3 and _periodicity(ts, 15) <= 6}
    patterns = _mine(PFPGrowth, str(path), 3, 6).getPatterns()
    assert len(patterns) == len(expected) > 0
    assert _keys(patterns) == expected


def test_float_maxPer_of_topk_miner():
    from PAMI.periodicFrequentPattern.topk.TopkPFP.TopkPFP import TopkPFPGrowth
    assert _mine(TopkPFPGrowth, _frame(GAPS), 5, 0.25).getPatterns() == _mine(TopkPFPGrowth, _frame(GAPS), 5, 10).getPatterns()


@pytest.mark.parametrize("module,name,extra", PP_MINERS)
def test_float_period_is_proportion_of_largest_timestamp(module, name, extra):
    cls = getattr(importlib.import_module(module), name)
    asCount = _mine(cls, _frame(GAPS), 2, 10, *extra).getPatterns()
    assert asCount, name
    assert _mine(cls, _frame(GAPS), 0.5, 0.25, *extra).getPatterns() == asCount     # 0.5 * 4 = 2, 0.25 * 40 = 10
    assert _mine(cls, _frame(GAPS), '0.5', '0.25', *extra).getPatterns() == asCount


def test_float_period_of_topk_miner():
    from PAMI.partialPeriodicPattern.topk.k3PMiner import k3PMiner
    assert _mine(k3PMiner, _frame(GAPS), 3, 0.25).getPatterns() == _mine(k3PMiner, _frame(GAPS), 3, 10).getPatterns()


# 12. the Patterns column of the data frame kept the trailing tab or space of the keys
@pytest.mark.parametrize("module,name,args", [
    ("PAMI.periodicFrequentPattern.basic.PFPGrowthPlus", "PFPGrowthPlus", (3, 2)),
    ("PAMI.periodicFrequentPattern.basic.PSGrowth", "PSGrowth", (3, 2)),
    ("PAMI.periodicFrequentPattern.closed.CPFPMiner", "CPFPMiner", (3, 2)),
    ("PAMI.periodicFrequentPattern.maximal.MaxPFGrowth", "MaxPFGrowth", (3, 2)),
    ("PAMI.periodicFrequentPattern.topk.TopkPFP.TopkPFP", "TopkPFPGrowth", (3, 2)),
    ("PAMI.periodicFrequentPattern.topk.kPFPMiner.kPFPMiner", "kPFPMiner", (5,)),
    ("PAMI.partialPeriodicPattern.basic.GThreePGrowth", "GThreePGrowth", (2, 2, 0)),
    ("PAMI.partialPeriodicPattern.closed.PPPClose", "PPPClose", (2, 2)),
    ("PAMI.partialPeriodicPattern.maximal.Max3PGrowth", "Max3PGrowth", (2, 2))])
def test_dataframe_patterns_without_trailing_separator(module, name, args):
    cls = getattr(importlib.import_module(module), name)
    frame = _mine(cls, _frame(RUNNING), *args).getPatternsAsDataFrame()
    assert len(frame) > 0
    assert all(p == p.strip() for p in frame['Patterns']), list(frame['Patterns'])


# 14. the periodic-support column was named Periodicity (PPPGrowth) or Support (k3PMiner)
def test_periodic_support_columns():
    from PAMI.partialPeriodicPattern.basic.PPPGrowth import PPPGrowth
    from PAMI.partialPeriodicPattern.topk.k3PMiner import k3PMiner
    assert list(_mine(PPPGrowth, _frame(RUNNING), 2, 2).getPatternsAsDataFrame().columns) == ['Patterns', 'periodicSupport']
    assert list(_mine(k3PMiner, _frame(RUNNING), 3, 2).getPatternsAsDataFrame().columns) == ['Patterns', 'periodicSupport']


# 17. misleading success messages
def test_success_messages(capsys):
    from PAMI.partialPeriodicPattern.closed.PPPClose import PPPClose
    from PAMI.periodicFrequentPattern.topk.kPFPMiner.kPFPMiner import kPFPMiner
    PPPClose(_frame(RUNNING), 2, 2).mine()
    kPFPMiner(_frame(RUNNING), 3).mine()
    out = capsys.readouterr().out
    assert "Closed partial periodic patterns" in out and "Closed periodic frequent" not in out
    assert "top-k periodic patterns" in out and "top-k frequent patterns" not in out


# 18. relativePS was annotated as bool
def test_GThreePGrowth_relativePS_annotation():
    from PAMI.partialPeriodicPattern.basic import Gabstract
    assert Gabstract._partialPeriodicPatterns.__init__.__annotations__['relativePS'] is float


# 19, 21. the command-line programs ran hard-coded developer paths on wrong arguments, and PFECLAT mined twice
MAINS = ["PAMI.periodicFrequentPattern.basic.PFPGrowth", "PAMI.periodicFrequentPattern.basic.PFPGrowthPlus",
         "PAMI.periodicFrequentPattern.basic.PFECLAT", "PAMI.periodicFrequentPattern.basic.PFPMC",
         "PAMI.periodicFrequentPattern.basic.PSGrowth", "PAMI.periodicFrequentPattern.closed.CPFPMiner",
         "PAMI.periodicFrequentPattern.maximal.MaxPFGrowth", "PAMI.periodicFrequentPattern.topk.TopkPFP.TopkPFP",
         "PAMI.periodicFrequentPattern.topk.kPFPMiner.kPFPMiner", "PAMI.partialPeriodicPattern.basic.PPPGrowth",
         "PAMI.partialPeriodicPattern.basic.PPP_ECLAT", "PAMI.partialPeriodicPattern.basic.GThreePGrowth",
         "PAMI.partialPeriodicPattern.closed.PPPClose", "PAMI.partialPeriodicPattern.maximal.Max3PGrowth",
         "PAMI.partialPeriodicPattern.topk.k3PMiner"]


def _runMain(module, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", [module] + argv)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            runpy.run_module(module, run_name="__main__")
            code = 0
        except SystemExit as e:
            code = e.code
    return code, out.getvalue()


@pytest.mark.parametrize("module", MAINS)
def test_main_wrong_arguments(module, monkeypatch):
    code, out = _runMain(module, ["only-one-argument"], monkeypatch)
    assert code == 1
    assert "Usage: python -m " + module in out
    assert "Total number" not in out


def test_PFECLAT_main_mines_once(tmp_path, monkeypatch):
    db = tmp_path / "db.txt"
    db.write_text("".join("%d\t%s\n" % (t, "\t".join(items)) for t, items in RUNNING))
    code, out = _runMain("PAMI.periodicFrequentPattern.basic.PFECLAT", [str(db), str(tmp_path / "out.txt"), "3", "2"],
                         monkeypatch)
    assert code == 0
    assert out.count("generated successfully") == 1


# 23. empty lines of a text file became empty transactions (PPPGrowth raised IndexError)
@pytest.mark.parametrize("module,name,args", [
    ("PAMI.partialPeriodicPattern.basic.PPPGrowth", "PPPGrowth", (2, 2)),
    ("PAMI.partialPeriodicPattern.basic.PPP_ECLAT", "PPP_ECLAT", (2, 2)),
    ("PAMI.partialPeriodicPattern.basic.GThreePGrowth", "GThreePGrowth", (2, 2, 0)),
    ("PAMI.partialPeriodicPattern.closed.PPPClose", "PPPClose", (2, 2)),
    ("PAMI.partialPeriodicPattern.maximal.Max3PGrowth", "Max3PGrowth", (2, 2))])
def test_blank_lines_are_skipped(module, name, args, tmp_path):
    cls = getattr(importlib.import_module(module), name)
    lines = ["%d\t%s" % (t, "\t".join(items)) for t, items in RUNNING]
    plain, blank = tmp_path / "plain.txt", tmp_path / "blank.txt"
    plain.write_text("\n".join(lines) + "\n")
    blank.write_text("\n".join(lines[:2] + [""] + lines[2:]) + "\n\n")
    expected = _mine(cls, str(plain), *args).getPatterns()
    assert expected
    assert _mine(cls, str(blank), *args).getPatterns() == expected
    assert len(_mine(cls, str(blank), *args)._Database) == len(RUNNING)


# 26. the line counter grew with every call of mine()
@pytest.mark.parametrize("module,name", [("PAMI.partialPeriodicPattern.basic.PPP_ECLAT", "PPP_ECLAT"),
                                         ("PAMI.partialPeriodicPattern.closed.PPPClose", "PPPClose"),
                                         ("PAMI.partialPeriodicPattern.maximal.Max3PGrowth", "Max3PGrowth")])
def test_line_counter_is_reset(module, name, tmp_path):
    cls = getattr(importlib.import_module(module), name)
    db = tmp_path / "db.txt"
    db.write_text("".join("%d\t%s\n" % (t, "\t".join(items)) for t, items in RUNNING))
    obj = _mine(cls, str(db), 2, 2)
    first, patterns = obj._lno, obj.getPatterns()
    with contextlib.redirect_stdout(io.StringIO()):
        obj.mine()
    assert obj._lno == first
    assert obj.getPatterns() == patterns


# ------------------------------------------------------------------ Spark miners (bugs 9, 11, 14, 16, 17, 19, 20, 22)


@pytest.fixture(scope='module')
def spark():
    # the workers must run the interpreter of the tests, which has the dependencies of PAMI (the pyspark
    # shim of this machine, imported by importorskip, would otherwise select its own python)
    previous = os.environ.get('PYSPARK_PYTHON')
    pyspark = pytest.importorskip('pyspark')
    os.environ['PYSPARK_PYTHON'] = sys.executable
    active = pyspark.SparkContext._active_spark_context
    conf = pyspark.SparkConf().setAppName('PAMI-regression').setMaster('local[1]').set('spark.ui.enabled', 'false')
    sc = pyspark.SparkContext.getOrCreate(conf=conf)
    yield sc
    if active is None:
        sc.stop()
    if previous is None:
        os.environ.pop('PYSPARK_PYTHON', None)
    else:
        os.environ['PYSPARK_PYTHON'] = previous


# timestamps with gaps, so that the number of transactions (8) differs from the largest timestamp (20)
SPARK_DB = [(1, [1, 2]), (2, [1, 3, 2]), (4, [1, 3]), (7, [1, 2, 4]), (9, [1, 3, 2]), (12, [1, 2]),
            (16, [1, 2, 3]), (20, [1, 2])]


def _writeSpark(path, database=SPARK_DB, sep='\t'):
    with open(path, 'w') as fh:
        for ts, items in database:
            fh.write(str(ts) + sep + sep.join(str(i) for i in items) + '\n')
    return str(path)


def _sparkPF(database, minSup, maxPer):
    items = sorted({i for _, t in database for i in t})
    maxTS = database[-1][0]
    out = {}
    for k in range(1, len(items) + 1):
        for c in itertools.combinations(items, k):
            ts = [s for s, t in database if set(c) <= set(t)]
            if len(ts) >= minSup and ts:
                per = max(b - a for a, b in zip([0] + ts, ts + [maxTS]))
                if per <= maxPer:
                    out[frozenset(str(i) for i in c)] = len(ts)
    return out


def _sparkPP(database, minPS, period):
    items = sorted({i for _, t in database for i in t})
    out = {}
    for k in range(1, len(items) + 1):
        for c in itertools.combinations(items, k):
            ts = [s for s, t in database if set(c) <= set(t)]
            ps = sum(1 for a, b in zip(ts, ts[1:]) if b - a <= period)
            if ps >= minPS:
                out[frozenset(str(i) for i in c)] = ps
    return out


def _quiet(obj):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        obj.mine()
    return out.getvalue()


def _sparkKeys(patterns):
    return {frozenset(k.split('\t')): v for k, v in patterns.items()}


def test_parallelPFPGrowth_relative_thresholds(spark, tmp_path):
    """Bug 9: a float or a str with a decimal point became 0; now minSup is a proportion of the number of
    transactions and maxPer one of the largest timestamp."""
    from PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth import parallelPFPGrowth
    name = _writeSpark(tmp_path / 'db.txt')
    for minSup, maxPer in ((0.5, 0.2), ('0.5', '0.2'), (4, 4), ('4', '4')):
        obj = parallelPFPGrowth(name, minSup, maxPer, 1)
        _quiet(obj)
        if isinstance(minSup, str):
            minSup, maxPer = (float(minSup), float(maxPer)) if '.' in minSup else (int(minSup), int(maxPer))
        if isinstance(minSup, float):
            minSup, maxPer = minSup * len(SPARK_DB), maxPer * SPARK_DB[-1][0]
        expected = _sparkPF(SPARK_DB, minSup, maxPer)
        assert expected and _sparkKeys(obj.getPatterns()) == expected
    assert spark.parallelize([1]).count() == 1, "the context of the user must stay alive"


def test_parallelPFPGrowth_empty_dataframe(spark, tmp_path):
    """Bug 16: without patterns getPatternsAsDataFrame returned {} instead of an empty data frame."""
    from PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth import parallelPFPGrowth
    obj = parallelPFPGrowth(_writeSpark(tmp_path / 'db.txt'), 100, 1, 1)
    _quiet(obj)
    frame = obj.getPatternsAsDataFrame()
    assert obj.getPatterns() == {}
    assert len(frame) == 0 and list(frame.columns) == ['Patterns', 'Support']


def test_parallelPFPGrowth_main_arguments(spark, tmp_path, monkeypatch):
    """Bugs 19, 20: with 6 arguments _ap stayed a str (AttributeError); wrong arguments mined a hard-coded file."""
    module = 'PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth'
    name, out = _writeSpark(tmp_path / 'db.txt'), str(tmp_path / 'out.txt')
    monkeypatch.setattr(sys, 'argv', [module, name, out, '4', '4', '1'])
    with contextlib.redirect_stdout(io.StringIO()):
        runpy.run_module(module, run_name='__main__')
    saved = {frozenset(line.rsplit(':', 1)[0].split('\t')) for line in open(out)}
    assert saved == set(_sparkPF(SPARK_DB, 4, 4))
    monkeypatch.setattr(sys, 'argv', [module, name])
    with contextlib.redirect_stdout(io.StringIO()) as printed, pytest.raises(SystemExit) as stop:
        runpy.run_module(module, run_name='__main__')
    assert stop.value.code == 1 and 'Usage' in printed.getvalue()


def test_parallel3PGrowth_thresholds_and_partitions(spark, tmp_path):
    """Family rule and bug 22: minPS as a proportion of the number of transactions, period of the largest
    timestamp; numWorkers is the number of partitions."""
    from PAMI.partialPeriodicPattern.pyspark.parallel3PGrowth import parallel3PGrowth
    name = _writeSpark(tmp_path / 'db.txt')
    for minPS, period in ((0.5, 0.15), ('0.5', '0.15'), (3, 3), ('3', '3')):
        obj = parallel3PGrowth(name, minPS, period, 3)
        assert obj.numPartitions == 3
        _quiet(obj)
        if isinstance(minPS, str):
            minPS, period = (float(minPS), float(period)) if '.' in minPS else (int(minPS), int(period))
        if isinstance(minPS, float):
            minPS, period = minPS * len(SPARK_DB), period * SPARK_DB[-1][0]
        expected = _sparkPP(SPARK_DB, minPS, period)
        assert expected and _sparkKeys(obj.getPatterns()) == expected


def test_parallel3PGrowth_dataframe_and_message(spark, tmp_path):
    """Bugs 14, 16, 17: the periodic support column was named minPS, an empty result gave {}, and the message
    named 4PGrowth."""
    from PAMI.partialPeriodicPattern.pyspark.parallel3PGrowth import parallel3PGrowth
    obj = parallel3PGrowth(_writeSpark(tmp_path / 'db.txt'), 2, 2, 1)
    printed = _quiet(obj)
    assert 'parallel3PGrowth' in printed and '4PGrowth' not in printed
    frame = obj.getPatternsAsDataFrame()
    assert list(frame.columns) == ['Patterns', 'periodicSupport'] and len(frame) == len(obj.getPatterns()) > 0
    obj = parallel3PGrowth(_writeSpark(tmp_path / 'db.txt'), 100, 1, 1)
    _quiet(obj)
    frame = obj.getPatternsAsDataFrame()
    assert len(frame) == 0 and list(frame.columns) == ['Patterns', 'periodicSupport']


def test_parallel3PGrowth_main_sep(spark, tmp_path, monkeypatch):
    """Bug 22: the 5th argument was numWorkers, so that sep could not be given."""
    module = 'PAMI.partialPeriodicPattern.pyspark.parallel3PGrowth'
    name, out = _writeSpark(tmp_path / 'db.txt', sep=' '), str(tmp_path / 'out.txt')
    monkeypatch.setattr(sys, 'argv', [module, name, out, '3', '3', '2', ' '])
    with contextlib.redirect_stdout(io.StringIO()):
        runpy.run_module(module, run_name='__main__')
    saved = {frozenset(line.rsplit(':', 1)[0].split('\t')) for line in open(out)}
    assert saved == set(_sparkPP(SPARK_DB, 3, 3))
    monkeypatch.setattr(sys, 'argv', [module, name])
    with contextlib.redirect_stdout(io.StringIO()) as printed, pytest.raises(SystemExit) as stop:
        runpy.run_module(module, run_name='__main__')
    assert stop.value.code == 1 and 'Usage' in printed.getvalue()


def test_basic_parallelPFPGrowth_float_maxPer(spark, tmp_path):
    from PAMI.periodicFrequentPattern.basic.parallelPFPGrowth import parallelPFPGrowth
    name = _writeSpark(tmp_path / 'db.txt')
    asCount, asProportion = parallelPFPGrowth(name, 2, 5, 1), parallelPFPGrowth(name, 0.25, 0.25, 1)
    _quiet(asCount), _quiet(asProportion)                  # 0.25 * 8 transactions = 2, 0.25 * 20 = 5
    assert asCount.getPatterns() and asProportion.getPatterns() == asCount.getPatterns()


# ------------------------------------------------------------------ GPU miners (bugs 3, 4, 8, 10, 15, 17, 19, 24, 25)


TS = [1, 2, 3, 4, 6]
ITEMS = [["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
         ["bread", "milk", "jam"], ["bread", "butter", "milk"]]
LINES = [str(t) + "\t" + "\t".join(i) for t, i in zip(TS, ITEMS)]


# ---------------------------------------------------------------- stand-ins of the GPU libraries

def _bits32(words):
    """Timestamps of a vector of 32-bit words: bit 31 - t % 32 of word t // 32 stands for timestamp t."""
    out = []
    for w, word in enumerate(np.asarray(words, dtype=np.uint64)):
        for b in range(32):
            if int(word) >> (31 - b) & 1:
                out.append(32 * w + b)
    return out


def _bits64(words):
    """Timestamps of a vector of 64-bit words: bit 63 - (t - 1) % 64 of word (t - 1) // 64 stands for t."""
    out = []
    for w, word in enumerate(np.asarray(words, dtype=np.uint64)):
        for b in range(64):
            if int(word) >> (63 - b) & 1:
                out.append(64 * w + b + 1)
    return out


def _ps(ts, period):
    return sum(1 for a, b in zip(ts, ts[1:]) if b - a <= period)


def _per(ts, maxTS):
    return max(b - a for a, b in zip([0] + ts, ts + [maxTS]))


class _A(np.ndarray):
    def get(self):
        return np.asarray(self)


def _wrap(x):
    return np.asarray(x).view(_A)


class _RawKernel:
    def __init__(self, code, name):
        self.code = code

    def __call__(self, grid, block, args):
        if len(args) == 8:                                    # partial periodic: (..., period, maxPeriod, maxTS)
            values, arraySize, keys, n, keySize, period, maxPeriod, maxTS = args
            support = None
        else:                                                 # periodic-frequent: (..., support, period, ...)
            values, arraySize, keys, n, keySize, support, period, maxPeriod, maxTS = args
        values = np.asarray(values).reshape(-1, int(arraySize))
        keys = np.asarray(keys).reshape(int(n), int(keySize))
        for k in range(int(n)):
            ts = set(_bits32(values[keys[k][0]]))
            for j in keys[k][1:]:
                ts &= set(_bits32(values[j]))
            ts = sorted(ts)
            if support is None:
                period[k] = _ps(ts, int(maxPeriod))
            else:
                support[k] = len(ts)
                period[k] = _per(ts, int(maxTS))


def _cupy():
    cp = types.ModuleType("cupy")
    cp.RawKernel = _RawKernel
    cp.uint32 = np.uint32
    cp.array = lambda x, dtype=None: _wrap(np.array(x, dtype=dtype))
    cp.zeros = lambda n, dtype=None: _wrap(np.zeros(n, dtype=dtype))
    for name in ("sort", "diff", "max", "count_nonzero", "reshape", "ravel"):
        cp.__dict__[name] = (lambda f: lambda *a, **k: _wrap(f(*a, **k)))(getattr(np, name))
    cp.asnumpy = lambda x: np.asarray(x)
    return cp


class _Function:
    """Like a pycuda Function, not a descriptor: a class attribute is not bound to the instance."""

    def __init__(self, f):
        self.f = f

    def __call__(self, *args, **kwargs):
        return self.f(*args, **kwargs)


class _DevBuf:
    def __init__(self, nbytes):
        self.arr = None

    def free(self):
        pass


def _pycuda():
    pycuda = types.ModuleType("pycuda")
    driver = types.ModuleType("pycuda.driver")
    compiler = types.ModuleType("pycuda.compiler")
    autoinit = types.ModuleType("pycuda.autoinit")
    driver.mem_alloc = _DevBuf

    def htod(buf, arr):
        buf.arr = np.array(arr)

    def dtoh(arr, buf):
        arr[:] = buf.arr[:len(arr)]
    driver.memcpy_htod, driver.memcpy_dtoh = htod, dtoh

    def kernel(*args, block=None, grid=None):
        bitArray = args[0].arr
        if len(args) == 9:                                     # gPPMiner
            _, period, things, index, nLoc, nBits, nElem, maxPeriod, maxTS = args
            support = None
        else:                                                  # gPFMinerBit
            _, support, period, things, index, nLoc, nBits, nElem, maxPeriod, maxTS = args
        bits = bitArray.reshape(-1, int(nElem))
        for c in range(int(nLoc) - 1):
            members = things.arr[int(index.arr[c]):int(index.arr[c + 1])]
            ts = set(_bits64(bits[int(members[0])]))
            for m in members[1:]:
                ts &= set(_bits64(bits[int(m)]))
            ts = sorted(ts)
            if support is None:
                period.arr[c] = _ps(ts, int(maxPeriod))
            else:
                support.arr[c] = len(ts)
                period.arr[c] = _per(ts, int(maxTS))

    class _SourceModule:
        def __init__(self, code):
            self.code = code

        def get_function(self, name):
            return _Function(kernel)
    compiler.SourceModule = _SourceModule
    pycuda.driver, pycuda.compiler, pycuda.autoinit = driver, compiler, autoinit
    return {"pycuda": pycuda, "pycuda.driver": driver, "pycuda.compiler": compiler, "pycuda.autoinit": autoinit}


@pytest.fixture
def gpu(monkeypatch):
    """Import a GPU module with the stand-ins; returns a loader."""
    cudf = types.ModuleType("cudf")
    cudf.read_parquet = lambda path: _Frame(pd.read_parquet(path))
    mods = {"cupy": _cupy(), "cudf": cudf, **_pycuda()}
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    loaded = []

    def load(name):
        for cached in [m for m in sys.modules if m.startswith("PAMI.") and ".cuda" in m]:
            monkeypatch.delitem(sys.modules, cached)
        mod = importlib.import_module(name)
        loaded.append(name)
        return mod
    yield load
    for name in [m for m in sys.modules if m.startswith("PAMI.") and ".cuda" in m]:
        sys.modules.pop(name, None)


class _Frame:
    def __init__(self, df):
        self.df, self.index, self.columns = df, df.index, df.columns

    def to_cupy(self):
        return _wrap(self.df.to_numpy())


def _write(tmp_path, lines=LINES, name="temporal.txt"):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _bruteForcePP(db, minPS, period):
    items = sorted({i for _, t in db for i in t})
    out = {}
    for k in range(1, len(items) + 1):
        for c in itertools.combinations(items, k):
            ts = sorted(s for s, t in db if set(c) <= set(t))
            if _ps(ts, period) >= minPS:
                out[frozenset(c)] = _ps(ts, period)
    return out


def _bruteForcePF(db, minSup, maxPer):
    items = sorted({i for _, t in db for i in t})
    maxTS = max(s for s, _ in db)
    out = {}
    for k in range(1, len(items) + 1):
        for c in itertools.combinations(items, k):
            ts = sorted(s for s, t in db if set(c) <= set(t))
            if ts and len(ts) >= minSup and _per(ts, maxTS) <= maxPer:
                out[frozenset(c)] = (len(ts), _per(ts, maxTS))
    return out


DB = list(zip(TS, ITEMS))


def _source(relative):
    """Path of a module file of the PAMI package that is imported (not of the working directory)."""
    import os
    import PAMI
    return os.path.join(os.path.dirname(PAMI.__file__), relative)


def _gpuKeys(patterns):
    return {frozenset(k.split("\t") if isinstance(k, str) else k): v for k, v in patterns.items()}


# ---------------------------------------------------------------- gPPMiner (PyCUDA)

def test_gPPMiner_single_item_periodic_support_not_truncated(gpu, tmp_path):
    """Bug 3: the periodic support of a single item stopped counting once it exceeded the threshold."""
    mod = gpu("PAMI.partialPeriodicPattern.cuda.gPPMiner")
    miner = mod.gPPMiner(_write(tmp_path), 2, 2)
    miner.mine()
    assert miner.getPatterns()[("bread",)] == 4


def test_gPPMiner_same_threshold_for_all_lengths(gpu, tmp_path):
    """Bug 4: a pattern of two or more items whose periodic support equals minPS was lost."""
    mod = gpu("PAMI.partialPeriodicPattern.cuda.gPPMiner")
    miner = mod.gPPMiner(_write(tmp_path), 3, 2)
    miner.mine()
    got = {k: int(v) for k, v in _gpuKeys(miner.getPatterns()).items()}
    assert got == _bruteForcePP(DB, 3, 2)
    assert got[frozenset({"bread", "milk"})] == 3


def test_gPPMiner_proportional_thresholds(gpu, tmp_path):
    """Bug 10: a proportion in (0, 1) was never converted (the test was ``< 0``)."""
    mod = gpu("PAMI.partialPeriodicPattern.cuda.gPPMiner")
    miner = mod.gPPMiner(_write(tmp_path), 0.6, "2")      # 0.6 of 5 transactions = 3
    miner.mine()
    assert miner.periodicSupport == pytest.approx(3.0)
    assert {k: int(v) for k, v in _gpuKeys(miner.getPatterns()).items()} == _bruteForcePP(DB, 3, 2)
    miner = mod.gPPMiner(_write(tmp_path), "3", 0.34)      # period 0.34 of the largest timestamp 6 = 2.04
    miner.mine()
    assert {k: int(v) for k, v in _gpuKeys(miner.getPatterns()).items()} == _bruteForcePP(DB, 3, 2)


def test_gPPMiner_largest_timestamp_of_unsorted_input(gpu, tmp_path):
    """Bug 25: the largest timestamp was taken from the last line, so the input had to be sorted."""
    mod = gpu("PAMI.partialPeriodicPattern.cuda.gPPMiner")
    lines = LINES[::-1]
    miner = mod.gPPMiner(_write(tmp_path, lines), 2, 2)
    miner.mine()
    assert miner.maxTimeStamp == 6
    assert {k: int(v) for k, v in _gpuKeys(miner.getPatterns()).items()} == _bruteForcePP(DB, 2, 2)
    first = dict(miner.getPatterns())
    miner.mine()
    assert miner.getPatterns() == first                    # a second run gives the same result


def test_gPPMiner_main_takes_arguments(tmp_path):
    """Bug 19: the __main__ block mined the fixed file temporal_pumsb.csv; wrong arguments must exit with 1."""
    src = open(_source("partialPeriodicPattern/cuda/gPPMiner.py")).read()
    assert "temporal_pumsb" not in src
    main = src[src.index('if __name__ == "__main__":'):]
    assert "sys.argv" in main and "sys.exit(1)" in main and "Usage" in main


def test_gPPMiner_success_message(gpu, tmp_path, capsys):
    """Bug 17: gPPMiner printed 'Periodic-Frequent patterns'."""
    mod = gpu("PAMI.partialPeriodicPattern.cuda.gPPMiner")
    mod.gPPMiner(_write(tmp_path), 2, 2).mine()
    out = capsys.readouterr().out
    assert "Partial periodic patterns" in out and "Periodic-Frequent" not in out
    assert "Number of Keys" not in out


# ---------------------------------------------------------------- cuGPPMiner, gdscuGPPMiner, cpucuGPPMiner (CuPy)

def test_cuGPPMiner_float_thresholds(gpu, tmp_path):
    """Bug 8: a float threshold raised AttributeError, since _dbSize was never set."""
    mod = gpu("PAMI.partialPeriodicPattern.cuda.cuGPPMiner")
    miner = mod.cuGPPMiner(_write(tmp_path), 0.6, "0.34")   # 3 periodic occurrences, period 2.04
    miner.mine()
    assert {k: int(v) for k, v in _gpuKeys(miner.getPatterns()).items()} == _bruteForcePP(DB, 3, 2)
    first = dict(miner.getPatterns())
    miner.mine()                                             # the thresholds are not converted twice
    assert miner.getPatterns() == first


def test_cuGPPMiner_dataframe_input(gpu):
    """Bug 24: the data-frame branch read ts[i][0] from an int timestamp."""
    mod = gpu("PAMI.partialPeriodicPattern.cuda.cuGPPMiner")
    miner = mod.cuGPPMiner(pd.DataFrame({"TS": TS, "Transactions": ITEMS}), 2, 2)
    miner.mine()
    assert {k: int(v) for k, v in _gpuKeys(miner.getPatterns()).items()} == _bruteForcePP(DB, 2, 2)


def test_cuGPPMiner_getPatternsAsDataFrame(gpu, tmp_path):
    """Bug 15: getPatternsAsDataFrame read b[0], b[1] from int values and raised TypeError."""
    mod = gpu("PAMI.partialPeriodicPattern.cuda.cuGPPMiner")
    miner = mod.cuGPPMiner(_write(tmp_path), 2, 2)
    miner.mine()
    df = miner.getPatternsAsDataFrame()
    assert list(df.columns) == ["Patterns", "periodicSupport"]
    assert {frozenset(p.split("\t")): int(s) for p, s in zip(df.Patterns, df.periodicSupport)} \
        == _bruteForcePP(DB, 2, 2)


def _parquet(tmp_path):
    """The running example as bit vectors of 32-bit words, one row per item (bread, butter, milk, jam)."""
    names = ["bread", "butter", "milk", "jam"]
    rows = []
    for name in names:
        word = 0
        for t, items in DB:
            if name in items:
                word |= 1 << (31 - t)
        rows.append([word])
    # no parquet engine is needed: the frame is pickled, and read_parquet is replaced by read_pickle in the test
    path = tmp_path / "bits.parquet"
    pd.DataFrame(rows, columns=["w0"]).astype("int64").to_pickle(path)
    return str(path), names


@pytest.mark.parametrize("module", ["gdscuGPPMiner", "cpucuGPPMiner"])
def test_parquet_GPPMiners_thresholds_and_dataframe(gpu, tmp_path, module, monkeypatch):
    """Bugs 8 and 15 for gdscuGPPMiner, and cpucuGPPMiner made importable (it used abstract._cp of the basic
    abstract module, which does not define it)."""
    monkeypatch.setattr(pd, "read_parquet", pd.read_pickle)
    mod = gpu("PAMI.partialPeriodicPattern.cuda." + module)
    path, names = _parquet(tmp_path)
    miner = getattr(mod, module)(path, 0.6, "0.34")         # 5 transactions, largest timestamp 6
    miner.mine()
    got = {frozenset(names[int(i)] for i in k.split("\t")): int(v) for k, v in miner.getPatterns().items()}
    assert got == _bruteForcePP(DB, 3, 2)
    df = miner.getPatternsAsDataFrame()
    assert list(df.columns) == ["Patterns", "periodicSupport"] and len(df) == len(got)


@pytest.mark.parametrize("module", ["cuGPPMiner", "gdscuGPPMiner", "cpucuGPPMiner"])
def test_cuda_GPPMiners_success_message_and_usage(gpu, module):
    """Bug 17: 'Periodic-Frequent patterns ... gPPMiner'; and wrong arguments must exit with status 1."""
    src = open(_source("partialPeriodicPattern/cuda/%s.py" % module)).read()
    assert "Periodic-Frequent patterns were generated" not in src
    assert "Partial periodic patterns were generated successfully using %s" % module in src
    main = src[src.index('if __name__ == "__main__":'):]
    assert "Usage" in main and "exit(1)" in main


# ---------------------------------------------------------------- cuGPFMiner (CuPy), gPFMinerBit (PyCUDA)

def test_cuGPFMiner_importable_and_correct(gpu, tmp_path):
    """cuGPFMiner used abstract._cp of the basic abstract module, which does not define it, and never converted
    minSup and maxPer (a str threshold raised TypeError)."""
    mod = gpu("PAMI.periodicFrequentPattern.cuda.cuGPFMiner")
    for minSup, maxPer in ((3, 2), ("3", "2"), (0.6, 0.34)):
        miner = mod.cuGPFMiner(_write(tmp_path), minSup, maxPer)
        miner.mine()
        got = {k: (int(v[0]), int(v[1])) for k, v in _gpuKeys(miner.getPatterns()).items()}
        assert got == _bruteForcePF(DB, 3, 2)
    miner = mod.cuGPFMiner(pd.DataFrame({"TS": TS, "Transactions": ITEMS}), 1, 3)
    miner.mine()
    got = {k: (int(v[0]), int(v[1])) for k, v in _gpuKeys(miner.getPatterns()).items()}
    assert got == _bruteForcePF(DB, 1, 3)


def test_cuGPFMiner_largest_timestamp_multiple_of_32(gpu, tmp_path):
    """The bit vectors had maxTS // 32 words when maxTS is a multiple of 32, too few for timestamp maxTS."""
    mod = gpu("PAMI.periodicFrequentPattern.cuda.cuGPFMiner")
    lines = ["%d\ta" % t for t in range(2, 33, 2)]
    miner = mod.cuGPFMiner(_write(tmp_path, lines), 1, 2)
    miner.mine()
    assert {k: (int(v[0]), int(v[1])) for k, v in miner.getPatterns().items()} == {"a": (16, 2)}


def test_gPFMinerBit_thresholds_and_unsorted_input(gpu, tmp_path):
    """Bug 25 and the family thresholds: the largest timestamp came from the last line, and minSup / maxPer
    were not converted. The kernel was also never bound (``supportAndPeriod.get_function`` was commented out)."""
    mod = gpu("PAMI.periodicFrequentPattern.cuda.gPFMinerBit")
    for minSup, maxPer in ((3, 2), ("3", "2"), (0.6, 0.34), (1, 3)):
        miner = mod.gPFMinerBit(_write(tmp_path, LINES[::-1]), minSup, maxPer)
        miner.mine()
        expected = _bruteForcePF(DB, 3, 2) if minSup != 1 else _bruteForcePF(DB, 1, 3)
        got = {frozenset(k): (int(v[0]), int(v[1])) for k, v in miner.getPatterns().items()}
        assert got == expected
        assert miner.maxTimeStamp == 6
