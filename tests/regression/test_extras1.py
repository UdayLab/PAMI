"""Regression tests for the fixes in PAMI.extras (statistics, converters, neighbours, MIS values and plots)."""

import importlib
import importlib.util
import math
import statistics
import subprocess
import sys

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

TEMPORAL = "1\ta\tb\n2\tb\tc\td\n4\ta\tc\n5\ta\tb\tc\n12\tb\n"


@pytest.fixture(autouse=True)
def _inTmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _write(name, text):
    with open(name, "w") as f:
        f.write(text)
    return name


def _read(name):
    with open(name) as f:
        return f.read()


def _temporalClasses():
    from PAMI.extras.dbStats.TemporalDatabase import TemporalDatabase
    from PAMI.extras.dbStats.GeoreferencedTemporalDatabase import GeoreferencedTemporalDatabase
    from PAMI.extras.stats.temporalDatabase import temporalDatabase
    return [TemporalDatabase, GeoreferencedTemporalDatabase, temporalDatabase]


def _bruteItemPeriods(lines):
    """Periodicity of every item by its definition, from the time stamps."""
    stamps = [int(line.split("\t")[0]) for line in lines]
    last = max(stamps)
    periods = {}
    for item in {i for line in lines for i in line.split("\t")[1:]}:
        occ = sorted(ts for ts, line in zip(stamps, lines) if item in line.split("\t")[1:])
        gaps = [occ[0]] + [b - a for a, b in zip(occ, occ[1:])] + [last - occ[-1]]
        periods[item] = max(gaps)
    return periods


# ---------------------------------------------------------------- dbStats / stats

@pytest.mark.parametrize("cls", _temporalClasses())
def test_temporal_periods_use_time_stamps(cls):
    _write("t.txt", TEMPORAL)
    stats = cls("t.txt", "\t")
    stats.run()
    assert stats.periodList == [1, 1, 2, 1, 7]
    assert stats.periods == _bruteItemPeriods(TEMPORAL.strip().split("\n"))
    assert stats.getNumberOfTransactionsPerTimestamp()[12] == 1
    assert stats.getNumberOfTransactionsPerTimestamp()[1] == 1


def test_temporal_periods_random_brute_force():
    import random
    from PAMI.extras.dbStats.TemporalDatabase import TemporalDatabase
    rng = random.Random(7)
    for trial in range(120):
        ts, lines = 0, []
        for _ in range(rng.randint(1, 8)):
            ts += rng.randint(0, 4)
            items = rng.sample("abcdef", rng.randint(1, 4))
            lines.append("\t".join([str(max(ts, 1))] + items))
        _write("r.txt", "\n".join(lines) + "\n")
        stats = TemporalDatabase("r.txt")
        stats.run()
        assert stats.periods == _bruteItemPeriods(lines), lines
        counts = {}
        for line in lines:
            counts[int(line.split("\t")[0])] = counts.get(int(line.split("\t")[0]), 0) + 1
        assert stats.timeStampCount == counts


def test_uncertain_temporal_periods_and_counts():
    from PAMI.extras.dbStats.UncertainTemporalDatabase import UncertainTemporalDatabase
    _write("u.txt", "1\ta\tb:0.9\t0.6\n3\tb\tc:0.5\t0.4\n12\ta:0.7\n")
    stats = UncertainTemporalDatabase("u.txt")
    stats.run()
    assert stats.periodList == [1, 2, 9]
    assert stats.getNumberOfTransactionsPerTimestamp()[12] == 1


@pytest.mark.parametrize("cls", _temporalClasses())
@pytest.mark.parametrize("column", ["ts", "TS"])
def test_temporal_dataframe_input(cls, column):
    df = pd.DataFrame({column: [1, 3], "Transactions": [["a", "b"], ["b"]]})
    stats = cls(df)
    stats.run()
    assert stats.getDatabaseSize() == 2
    assert stats.periods == {"a": 2, "b": 2}


def test_dataframe_without_required_columns_raises():
    from PAMI.extras.dbStats.TransactionalDatabase import TransactionalDatabase
    from PAMI.extras.dbStats.UtilityDatabase import UtilityDatabase
    with pytest.raises(ValueError):
        TransactionalDatabase(pd.DataFrame({"Transactions": [["a"]]})).run()
    with pytest.raises(ValueError):
        UtilityDatabase(pd.DataFrame({"Transactions": [["a"]]})).run()


@pytest.mark.parametrize("cls", _temporalClasses() + [
    importlib.import_module("PAMI.extras.dbStats.UncertainTemporalDatabase").UncertainTemporalDatabase])
def test_get_density_is_one_minus_sparsity(cls):
    _write("t.txt", TEMPORAL)
    stats = cls("t.txt")
    stats.run()
    assert stats.getDensity() == pytest.approx(1 - stats.getSparsity())
    assert stats.getDensity() == pytest.approx(0.55)


def test_frequencies_in_range_keyed_by_bound():
    from PAMI.extras.dbStats.UtilityDatabase import UtilityDatabase
    from PAMI.extras.stats.TransactionalDatabase import TransactionalDatabase
    from PAMI.extras.dbStats.TemporalDatabase import TemporalDatabase
    _write("tr.txt", "bread\tmilk\nbread\tbutter\tmilk\nbread\tbutter\nbread\tmilk\tjam\nbread\tbutter\tmilk\n")
    stats = TransactionalDatabase("tr.txt")
    stats.run()
    ranges = stats.getFrequenciesInRange()
    assert sum(ranges.values()) == 4
    assert ranges == {1: 1, 2: 0, 3: 1, 4: 1, 5: 1}
    _write("ut.txt", "a\tb:5:3\t2\nb\tc:6:4\t2\n")
    stats = UtilityDatabase("ut.txt")
    stats.run()
    assert sum(stats.getFrequenciesInRange().values()) == 3
    _write("t.txt", TEMPORAL)
    stats = TemporalDatabase("t.txt")
    stats.run()
    assert sum(stats.getPeriodsInRange().values()) == 4


def test_spread_measures_use_population_definition():
    from PAMI.extras.dbStats.TransactionalDatabase import TransactionalDatabase
    from PAMI.extras.dbStats.UtilityDatabase import UtilityDatabase
    from PAMI.extras.dbStats.SequentialDatabase import SequentialDatabase
    _write("tr.txt", "a\tb\na\tb\tc\na\tb\na\tb\tc\na\tb\tc\n")
    stats = TransactionalDatabase("tr.txt")
    stats.run()
    assert stats.getVarianceTransactionLength() == pytest.approx(stats.getStandardDeviationTransactionLength() ** 2)
    assert stats.getVarianceTransactionLength() == pytest.approx(statistics.pvariance([2, 3, 2, 3, 3]))
    _write("ut.txt", "a\tb:5:3\t2\nb\tc\td:9:4\t2\t3\n")
    stats = UtilityDatabase("ut.txt")
    stats.run()
    assert stats.getVarianceTransactionLength() == pytest.approx(stats.getStandardDeviationTransactionLength() ** 2)
    _write("s.txt", "a\tb\t-1\tc\nb\t-1\ta\n")
    stats = SequentialDatabase("s.txt")
    stats.run()
    assert stats.getVarianceSequenceLength() == pytest.approx(stats.getStandardDeviationSequenceLength() ** 2)


def test_fuzzy_database_fractional_values():
    from PAMI.extras.dbStats.FuzzyDatabase import FuzzyDatabase
    _write("f.txt", "a\tb:0.5\t0.8\nb\tc:0.25\t1\n")
    stats = FuzzyDatabase("f.txt")
    stats.run()
    assert stats.utility == {"b": pytest.approx(1.05), "c": 1, "a": 0.5}


@pytest.mark.parametrize("module,name", [("PAMI.extras.dbStats.UtilityDatabase", "UtilityDatabase"),
                                         ("PAMI.extras.stats.utilityDatabase", "utilityDatabase")])
def test_utility_zero_values_kept_aligned(module, name):
    cls = getattr(importlib.import_module(module), name)
    _write("ut.txt", "a\tb\tc:5:0\t2\t3\n")
    stats = cls("ut.txt")
    stats.run()
    assert stats.utility == {"c": 3, "b": 2, "a": 0}


def test_fuzzy_zero_values_kept_aligned():
    from PAMI.extras.dbStats.FuzzyDatabase import FuzzyDatabase
    _write("f.txt", "a\tb\tc:0\t2\t3\n")
    stats = FuzzyDatabase("f.txt")
    stats.run()
    assert stats.utility == {"c": 3, "b": 2, "a": 0}


@pytest.mark.parametrize("module", ["PAMI.extras.dbStats.TemporalDatabase",
                                    "PAMI.extras.dbStats.GeoreferencedTemporalDatabase",
                                    "PAMI.extras.stats.temporalDatabase"])
def test_temporal_main_reads_its_arguments(module):
    _write("t.txt", TEMPORAL)
    code = ("import sys, runpy, matplotlib; matplotlib.use('Agg');"
            "import PAMI.extras.graph.plotLineGraphFromDictionary as p;"
            "p.plotLineGraphFromDictionary.__init__ = lambda self, *a, **k: None;"
            f"sys.argv = ['x', 't.txt', '\\t']; runpy.run_module('{module}', run_name='__main__')")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "Database size : 5" in result.stdout
    assert "Maximum Inter Arrival Period : 7" in result.stdout
    usage = subprocess.run([sys.executable, "-m", module], capture_output=True, text=True, timeout=120)
    assert usage.returncode == 1 and "Usage" in usage.stdout


def test_sequential_main_reads_its_arguments():
    _write("s.txt", "a b -1 c -1 -2\n")
    code = ("import sys, runpy, matplotlib; matplotlib.use('Agg');"
            "import PAMI.extras.graph.plotLineGraphFromDictionary as p;"
            "p.plotLineGraphFromDictionary.__init__ = lambda self, *a, **k: None;"
            "sys.argv = ['x', 's.txt', ' ']; runpy.run_module('PAMI.extras.dbStats.SequentialDatabase', run_name='__main__')")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "Number of items : 3" in result.stdout


def test_uncertain_transactional_empty_fields_ignored():
    from PAMI.extras.dbStats.UncertainTransactionalDatabase import UncertainTransactionalDatabase
    _write("u.txt", "a\t\tb:0.5\t0.6\n")
    stats = UncertainTransactionalDatabase("u.txt")
    stats.run()
    assert stats.database == {1: ["a", "b"]}


def test_multiple_time_series_fuzzy_stats_dataframe():
    from PAMI.extras.dbStats.MultipleTimeSeriesFuzzyDatabaseStats import MultipleTimeSeriesFuzzyDatabaseStats
    df = pd.DataFrame({"Transactions": [["(1,a.L)", "(2,b.H)"], ["(1,a.L)"]], "fuzzyValues": [[0.5, 0.25], [1.0]]})
    stats = MultipleTimeSeriesFuzzyDatabaseStats(df)
    stats.run()
    assert stats.getMinimumTransactionLength() == 1
    assert stats.getSortedListOfItemFrequencies() == {"(1,a.L)": 1.5, "(2,b.H)": 0.25}


@pytest.mark.parametrize("module,cls", [("PAMI.extras.dbStats.SequentialDatabase", "SequentialDatabase"),
                                        ("PAMI.extras.dbStats.seqentialDatabase", "sequentialDatabase")])
def test_sequential_end_marker_and_itemset_count(module, cls):
    klass = getattr(importlib.import_module(module), cls)
    _write("s.txt", "a\tb\t-1\tc\t-1\t-2\nb\t-1\ta\tc\t-1\td\t-1\t-2\n")
    stats = klass("s.txt", "\t")
    stats.run()
    assert stats.database == {1: ["a", "b", "c"], 2: ["b", "a", "c", "d"]}
    assert stats.NumOfSeqList == [2, 3]


def test_stats_sequential_keeps_last_itemset_and_no_debug_print(capsys):
    from PAMI.extras.stats.sequentialDatabase import sequentialDatabase
    _write("s.txt", "a b -1 c\nd -1 -2\n")
    stats = sequentialDatabase("s.txt")
    stats.run()
    assert stats.database == {1: [["a", "b"], ["c"]], 2: [["d"]]}
    capsys.readouterr()
    stats.getAverageSubsequencePerSequenceLength()
    assert capsys.readouterr().out == ""


def test_graph_database_plot_before_statistics(monkeypatch):
    import matplotlib.pyplot as plt
    from PAMI.extras.stats.graphDatabase import graphDatabase
    monkeypatch.setattr(plt, "show", lambda: None)
    _write("g.txt", "t # 0\nv 0 1\nv 1 2\ne 0 1 5\n")
    stats = graphDatabase("g.txt")
    stats.plotNodeDistribution()
    stats.plotEdgeDistribution()
    assert stats.nodes_per_graph == [2]


def test_symbolic_sequential_label(capsys):
    from PAMI.extras.stats.SymbolicSequentialDatabase import SymbolicSequentialDatabase
    _write("seq.txt", "ACGT\nAAG\n")
    stats = SymbolicSequentialDatabase("seq.txt")
    stats.run()
    stats.printStats()
    assert "Number of distinct symbols: 4" in capsys.readouterr().out


def test_sequential_frequencies_in_range_no_print(capsys):
    from PAMI.extras.dbStats.SequentialDatabase import SequentialDatabase
    _write("s.txt", "a\tb\nb\n")
    stats = SequentialDatabase("s.txt")
    stats.run()
    capsys.readouterr()
    assert stats.getFrequenciesInRange() == {1: 1, 2: 1}
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------- convert

def test_df2db_dftype_case_insensitive_and_sparse():
    from PAMI.extras.convert.DF2DB import DF2DB
    dense = pd.DataFrame({"a": [3, 0], "b": [0, 4]})
    DF2DB(dense, "Dense").convert2TransactionalDatabase("d.txt", ">", 1)
    assert _read("d.txt") == "a\nb\n"
    sparse = pd.DataFrame({"tid": [1, 1, 2], "item": ["a", "c", "b"], "value": [3, 2, 4]})
    DF2DB(sparse, "sparse").convert2TransactionalDatabase("s.txt", ">=", 2)
    assert _read("s.txt") == "a\tc\nb\n"
    assert DF2DB(dense).convert2geoReferencedTransactionalDatabase("g.txt", ">", 1) == "g.txt"
    assert DF2DB(dense).convert2geoReferencedTemporalDatabase("g2.txt", ">", 1) == "g2.txt"


def test_df2db_uncertain_format():
    from PAMI.extras.convert.DF2DB import DF2DB
    from PAMI.extras.convert.denseDF2DB import denseDF2DB
    df = pd.DataFrame({"a": [3, 100], "c": [2, 0]})
    DF2DB(df).convert2UncertainTransactionalDatabase("u.txt", ">", 1)
    assert _read("u.txt") == "a\tc:0.89\t0.93\na:1.0\n"
    denseDF2DB(df).convert2UncertainTransactional("u2.txt", ">", 1)
    assert _read("u2.txt") == "a\tc:0.89\t0.93\na:1.0\n"


def test_df2db_multiple_time_series():
    from PAMI.extras.convert.DF2DB import DF2DB
    from PAMI.extras.convert.denseDF2DB import denseDF2DB
    df = pd.DataFrame({1: [3, 0, 5], 2: [0, 4, 1]})
    for convert in (DF2DB(df).convert2MultipleTimeSeries, denseDF2DB(df).convert2MultipleTimeSeries):
        convert("m.txt", ">", 1, 2)
        assert _read("m.txt") == "1\t2:1\t2:3\t4\n1:1:5\n"
        with pytest.raises(ValueError):
            convert("m.txt", "=>", 1, 2)


def test_df2db_sequential_separators():
    from PAMI.extras.convert.DF2DB import DF2DB
    df = pd.DataFrame({"customerID": [1, 1], "i1": ["a", "b"], "i2": ["x", None]})
    DF2DB(df).convert2SequentialDatabase(oFile="seq.txt")
    assert _read("seq.txt") == "a\tx\t-1\tb\n"


def test_df2db_main():
    _write("in.csv", "a,b\n3,0\n0,4\n")
    result = subprocess.run([sys.executable, "-m", "PAMI.extras.convert.DF2DB", "in.csv", "out.txt", ">", "1"],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert _read("out.txt") == "a\nb\n"


def test_sparse_df2db_conditions_separator_and_utility():
    from PAMI.extras.convert.sparseDF2DB import sparseDF2DB
    df = pd.DataFrame({"tid": [1, 1, 2, 2], "item": ["a", "c", "b", "c"], "value": [3, 2, 4, 2]})
    converter = sparseDF2DB(df)
    converter.convert2TransactionalDatabase("t.txt", "==", 2)
    assert _read("t.txt") == "c\nc\n"
    converter.convert2TemporalDatabase("tt.txt", ">=", 2)
    assert _read("tt.txt") == "1\ta\tc\n2\tb\tc\n"
    with pytest.raises(ValueError):
        converter.convert2TransactionalDatabase("t.txt", "=>", 2)
    converter.convert2UtilityDatabase("u.txt")
    assert _read("u.txt") == "a\tc:5:3\t2\nb\tc:6:4\t2\n"


def test_sparse_df2db_main():
    _write("in.csv", "tid,item,value\n1,a,3\n2,b,4\n")
    result = subprocess.run([sys.executable, "-m", "PAMI.extras.convert.sparseDF2DB", "in.csv", "out.txt", ">", "1"],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert _read("out.txt") == "1\ta\n2\tb\n"


def test_parquet_round_trip_and_mains():
    pytest.importorskip("fastparquet") if importlib.util.find_spec("pyarrow") is None else None
    _write("t.txt", "a\tb\tc\nb\tc\n")
    result = subprocess.run([sys.executable, "-m", "PAMI.extras.convert.CSV2Parquet", "t.txt", "t.parquet", "\t"],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    result = subprocess.run([sys.executable, "-m", "PAMI.extras.convert.Parquet2CSV", "t.parquet", "r.txt", "\t"],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert _read("r.txt") == "a\tb\tc\nb\tc\n"


def test_csv2integer_mappings_returned():
    pytest.importorskip("fastparquet") if importlib.util.find_spec("pyarrow") is None else None
    from PAMI.extras.convert.CSV2BitInteger import csvToBitInteger as bitClass
    from PAMI.extras.convert.CSV2Integer import csvToBitInteger
    _write("t.txt", "1\ta\tb\n2\tb\n")
    assert bitClass("t.txt").csvToBitInteger("t.txt", "b.parquet") == {"a": 0, "b": 1}
    assert csvToBitInteger("t.txt", "w.parquet") == {"a": 0, "b": 1}


def test_fasta_multiple_records():
    from PAMI.extras.convert.fasta_to_csv import Fasta2CSV
    _write("r.fasta", ">r1\nAC\nGT\n>r2\nTTG\n")
    Fasta2CSV("r.fasta", "r.csv").convert()
    assert _read("r.csv") == "seq\nACGT\nTTG\n"


def test_private_df2db_plus_importable():
    importlib.import_module("PAMI.extras.convert._DF2DB.DF2DBPlus")
    importlib.import_module("PAMI.extras.convert._DF2DB._DF2DB")


# ---------------------------------------------------------------- fuzzyTransformation

REGIONS = "0\t2\tL\tL\n2\t6\tL\tM\n6\t10\tM\tH\n10\t100\tH\tH\n"


def test_transactional_to_fuzzy_works():
    from PAMI.extras.fuzzyTransformation.transactionalToFuzzy import transactionalToFuzzy
    _write("r.txt", REGIONS)
    _write("t.txt", "a\tb:3\t7\n")
    transactionalToFuzzy("t.txt", "r.txt", "o.txt").startConvert()
    assert _read("o.txt") == "a.L\ta.M\tb.M\tb.H:0.75\t0.25\t0.75\t0.25\n"


def test_temporal_to_fuzzy_separates_time_stamp():
    from PAMI.extras.fuzzyTransformation.temporalToFuzzy import temporalToFuzzy
    _write("r.txt", REGIONS)
    _write("t.txt", "1\ta\tb:3\t7\n")
    converter = temporalToFuzzy("t.txt", "r.txt", "o.txt")
    converter.startConvert()
    assert _read("o.txt") == "1\ta.L\ta.M\tb.M\tb.H:0.75\t0.25\t0.75\t0.25\n"


def test_utility_to_fuzzy_keeps_first_item():
    from PAMI.extras.fuzzyTransformation.utilityToFuzzy import utilityToFuzzy
    _write("r.txt", REGIONS)
    _write("u.txt", "a\tb:10:3\t7\n")
    utilityToFuzzy("u.txt", "r.txt", "o.txt").startConvert()
    assert _read("o.txt") == "a.L\ta.M\tb.M\tb.H:0.75\t0.25\t0.75\t0.25\n"


def test_fuzzy_equal_memberships_and_lower_labels():
    from PAMI.extras.fuzzyTransformation.temporalToFuzzy import temporalToFuzzy
    _write("r.txt", "0\t2\tL\tL\n2\t6\tL\tM\n6\t100\tM\tM\n")
    _write("t.txt", "1\ta:4\n")
    converter = temporalToFuzzy("t.txt", "r.txt", "o.txt")
    converter.startConvert()
    converter.startConvert()
    assert _read("o.txt") == "1\ta.L\ta.M:0.5\t0.5\n"
    # a lower label that is never an upper label
    _write("r2.txt", "0\t2\tL\tL\n2\t6\tX\tM\n6\t100\tM\tM\n")
    temporalToFuzzy("t.txt", "r2.txt", "o2.txt").startConvert()
    assert _read("o2.txt") == "1\ta.X\ta.M:0.5\t0.5\n"


def test_fuzzy_dataframe_input():
    from PAMI.extras.fuzzyTransformation.transactionalToFuzzy import transactionalToFuzzy
    _write("r.txt", REGIONS)
    df = pd.DataFrame({"Transactions": [["a", "b"]], "fuzzyValues": [[3, 7]]})
    transactionalToFuzzy(df, "r.txt", "o.txt").startConvert()
    assert _read("o.txt") == "a.L\ta.M\tb.M\tb.H:0.75\t0.25\t0.75\t0.25\n"


# ---------------------------------------------------------------- neighbours

def test_euclidean_neighbours_signs_names_and_save_order():
    from PAMI.extras.neighbours.FindNeighboursUsingEuclidean import FindNeighboursUsingEuclidean
    _write("p.txt", "1\tPoint(-1 0)\tPoint(1 0)\tPoint(-1.5 0.5)\n")
    neighbours = FindNeighboursUsingEuclidean("p.txt", 1)
    with pytest.raises(ValueError):
        neighbours.save("n.txt")
    neighbours.create()
    neighbours.save("n.txt")
    assert _read("n.txt") == "Point(-1 0)\tPoint(-1.5 0.5)\nPoint(-1.5 0.5)\tPoint(-1 0)\n"


def test_geodesic_neighbours():
    pytest.importorskip("geopy")
    from PAMI.extras.neighbours.FindNeighboursUsingGeodesic import FindNeighboursUsingGeodesic
    _write("p.txt", "1\tPoint(139.70 35.60)\tPoint(139.75 35.62)\n2\tPoint(-0.12 51.50)\tPoint(139.70 35.60)\n"
                    "3\tPoint(-0.13 51.51)\n")
    neighbours = FindNeighboursUsingGeodesic("p.txt", 10)
    neighbours.create()
    neighbours.save("n.txt")
    assert sorted(_read("n.txt").splitlines()) == sorted([
        "Point(139.70 35.60)\tPoint(139.75 35.62)", "Point(139.75 35.62)\tPoint(139.70 35.60)",
        "Point(-0.12 51.50)\tPoint(-0.13 51.51)", "Point(-0.13 51.51)\tPoint(-0.12 51.50)"])
    frame = neighbours.getNeighboringInformation()
    assert "Point(139.70 35.60)\tPoint(139.75 35.62)" in frame["Neighbors"].tolist()


def test_neighbours_main():
    _write("p.txt", "1\tPoint(0 0)\tPoint(1 0)\n")
    result = subprocess.run([sys.executable, "-m", "PAMI.extras.neighbours.FindNeighboursUsingEuclidean",
                             "p.txt", "n.txt", "2"], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert _read("n.txt") == "Point(0 0)\tPoint(1 0)\nPoint(1 0)\tPoint(0 0)\n"


# ---------------------------------------------------------------- calculateMISValues

def test_mis_values_per_instance_and_file_input():
    from PAMI.extras.calculateMISValues.usingBeta import usingBeta
    from PAMI.extras.calculateMISValues.usingSD import usingSD
    _write("a.txt", "x\ty\nx\n")
    _write("b.txt", "p\tq\np\n")
    first = usingSD("a.txt", 0, "\t")
    first.calculateMIS()
    second = usingSD("b.txt", 0, "\t")
    second.calculateMIS()
    assert set(second.getDataFrame()["Items"]) == {"p", "q"}
    beta = usingBeta("a.txt", 0.5, 1)
    beta.calculateMIS()
    beta2 = usingBeta("b.txt", 0.5, 1)
    beta2.calculateMIS()
    assert set(beta2.getMISDataFrame()["Items"]) == {"p", "q"}


def test_mis_beta_dataframe_and_save():
    from PAMI.extras.calculateMISValues.usingBeta import usingBeta
    df = pd.DataFrame({"Transactions": [["x", "y"], ["x"], ["x"], ["x"], ["x"]]})
    mis = usingBeta(df, 0.5, 1)
    mis.calculateMIS()
    mis.save("mis.txt")
    assert _read("mis.txt") == "x\t3\ny\t1\n"
    assert math.ceil(2.5) == 3


def test_mis_beta_main_float_beta():
    _write("a.txt", "x\ty\nx\nx\nx\nx\n")
    result = subprocess.run([sys.executable, "-m", "PAMI.extras.calculateMISValues.usingBeta", "a.txt", "m.txt",
                             "0.5", "1"], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert _read("m.txt") == "x\t3\ny\t1\n"


# ---------------------------------------------------------------- other modules

def test_convert_multi_ts_into_fuzzy_importable():
    module = importlib.import_module("PAMI.extras.convertMultiTSIntoFuzzy")
    _write("r.txt", "0 2 low low\n2 6 low Middle\n6 100 middle middle\n")
    _write("m.txt", "1\t2:a\tb:1\t4\n")
    module.convertMultipleTSIntoFuzzy("m.txt", "r.txt").save("o.txt")
    assert _read("o.txt") == "1\t2\t2:a.Low\tb.Low\tb.Middle:1\t0.5\t0.5\n"


def test_top_k_patterns_by_length_ids_and_formats():
    from PAMI.extras.topKPatterns import topKPatterns
    _write("p.txt", "a\tb\tc\t:3\nbread\t:5\nx\ty:4\n")
    top = topKPatterns("p.txt", k=2)
    assert top.getTopKPatterns() == {1: ["a", "b", "c"], 2: ["x", "y"]}
    top.save("o.txt")
    assert _read("o.txt") == "1\ta\n1\tb\n1\tc\n2\tx\n2\ty\n"
    assert topKPatterns("p.txt", k=10).getTopKPatterns()[3] == ["bread"]


def test_uncertaindb_convert_uses_constructor_and_resets():
    from PAMI.extras.uncertaindb_convert import predictedClass2Transaction
    detections = [("cat", 0.9, None), ("dog", 0.5, None)]
    converter = predictedClass2Transaction(detections, 0.4)
    assert converter.getBinaryTransaction() == {"cat": [0.9], "dog": [0.5]}
    assert converter.getBinaryTransaction(detections, 0.8) == {"cat": [0.9]}


def test_imagery_transaction_utility_counts_kept_detections():
    from PAMI.extras.imageProcessing.imagery2Databases import createDatabase
    db = createDatabase([[("car", .9), ("car", .7), ("person", .95), ("dog", .3)]], 0.5)
    db.saveAsUtilityTransactionalDB("u.txt", "\t")
    assert _read("u.txt") == "car\tperson:3:2\t1\n"


def test_imagery_main():
    _write("d.txt", "car:0.9\tdog:0.3\n")
    result = subprocess.run([sys.executable, "-m", "PAMI.extras.imageProcessing.imagery2Databases", "d.txt", "0.5",
                             "\t", "o.txt"], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert _read("o.txt") == "0\tcar:1:0.9\n"


def test_gmail_connection_failure_is_reported(monkeypatch, capsys):
    import smtplib
    from PAMI.extras.messaging.gmail import gmail

    def refuse(*args, **kwargs):
        raise OSError("connection refused")
    monkeypatch.setattr(smtplib, "SMTP", refuse)
    gmail("a@example.com", "pw").send("b@example.com", "s", "b")
    assert "connection refused" in capsys.readouterr().out


# ---------------------------------------------------------------- graph and visualisation

def test_latex_axis_options_closed_and_many_algorithms():
    from PAMI.extras.generateLatexGraphFile import generateLatexCode
    results = pd.DataFrame({"algorithm": [f"A{i}" for i in range(6)], "minsup": [2] * 6, "patterns": list(range(6))})
    generateLatexCode(results)
    text = _read("patternsLatexfile.tex")
    assert "xmin=2, xmax=2,]" in text
    assert text.count("\\addplot+") == 6


def test_frequent_pattern_sets_string_keys():
    from PAMI.extras.graph.plotFrequentPatternSetsGraph import plotFrequentPatternSetsGraph
    assert plotFrequentPatternSetsGraph({"a\tb": 1, "a": 2}).patternCounts == {1: 1, 2: 1}


def test_visualize_patterns_top_k_by_support():
    from PAMI.extras.graph.visualizePatterns import _topLinesBySupport
    lines = ["Point(1 2)\tPoint(3 4)\tPoint(5 6):1\n", "Point(1 2):9\n", "Point(3 4):5\n"]
    assert _topLinesBySupport(lines, 2) == ["Point(1 2):9\n", "Point(3 4):5\n"]


def test_visualize_patterns_main_topk_int(monkeypatch):
    import plotly.graph_objects as go
    from PAMI.extras.graph.visualizePatterns import visualizePatterns
    from PAMI.extras.graph.visualizeFuzzyPatterns import visualizeFuzzyPatterns
    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **k: shown.append(self))
    _write("p.txt", "Point(139.7 35.6)\tPoint(-0.1 51.5):3\n")
    visualizePatterns("p.txt", "1").visualize()
    assert list(shown[-1].data[0].lat) == [35.6, 51.5]
    _write("f.txt", "Point(139.7 35.6).L\tPoint(-0.1 51.5).H:3\n")
    visualizeFuzzyPatterns("f.txt", 1).visualize()
    assert list(shown[-1].data[0].lon) == [139.7, -0.1]


def test_plot_point_on_map_pandas2_and_signs():
    pytest.importorskip("folium")
    from PAMI.extras.plotPointOnMap import plotPointOnMap
    patterns = pd.DataFrame({"Patterns": ["Point(35.6 139.7)\tPoint(-33.9 151.2)"], "Support": [3]})
    mapper = plotPointOnMap(patterns, k=20)
    frame = mapper.convertPOINT(mapper.findTopKPatterns())
    assert frame["latitude"].tolist() == [35.6, -33.9]
    many = {f"Point({i} {i})": 1 for i in range(20)}
    plotPointOnMap(many, k=20).plotPointInMap()


def test_scatter_plot_points_numeric_and_duplicates():
    from PAMI.extras.scatterPlotSpatialPoints import scatterPlotSpatialPoints
    _write("p.txt", "1\t2\n1\t4\n")
    assert scatterPlotSpatialPoints("p.txt")._scanningPoints() == [(1.0, 2.0), (1.0, 4.0)]


def test_plot_line_graphs_uses_constructor_frame():
    from PAMI.extras.graph.PlotLineGraphs4DataFrame import PlotLineGraphs4DataFrame
    frame = pd.DataFrame({"algorithm": ["A", "A"], "minSup": [1, 2], "patterns": [3, 1]})
    PlotLineGraphs4DataFrame(frame).save(oFile="g.png")
    assert open("g.png", "rb").read(4) == b"\x89PNG"


def test_line_graph_hover_items_with_min_sup():
    from PAMI.extras.graph.plotLineGraphFromDictionary import plotLineGraphFromDictionary
    graph = plotLineGraphFromDictionary({"bread": 5, "milk": 4}, interactive=True, minSup=4)
    assert list(graph.figure.data[0].text) == ["bread", "milk"]
    assert "Item: %{text}" in graph.figure.data[0].hovertemplate


def test_graph_database_empty_file():
    from PAMI.extras.visualize.graphs import graphDatabase
    _write("g.txt", "")
    with pytest.raises(ValueError):
        graphDatabase("g.txt").savefig("g.png")


def test_graphDatabase_accepts_non_numeric_labels(tmp_path, capsys):
    from PAMI.extras.stats.graphDatabase import graphDatabase
    f = tmp_path / "graphs.txt"
    f.write_text("t # 0\nv 0 x\nv 1 1\ne 0 1 knows\n")
    g = graphDatabase(str(f))
    g.printIndividualGraphStats()
    out = capsys.readouterr().out
    assert "'x'" in out and "1" in out and "'knows'" in out
