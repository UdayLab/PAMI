"""Regression tests of getNumberOfCandidates() of the miners whose candidate counts were corrected."""

import pytest


# --- group D: sequential (PrefixSpan family, GSP), correlated, multiple minimum support, relative and
# fault-tolerant miners. Each test mines the docstring example with keepCandidates False and True. ---

def _groupDCounts(make):
    import contextlib, io
    counts = []
    for keep in (False, True):
        miner = make(keep)
        with contextlib.redirect_stdout(io.StringIO()):
            miner.mine()
        counts.append(miner.getNumberOfCandidates())
    # the count does not depend on keepCandidates, and no candidate is counted twice
    assert counts[0] == counts[1] > 0
    assert counts[1] == len(miner.getCandidatePatterns())
    return counts[1], miner


def _groupDSequences(tmp_path, text, name="sequences.txt"):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def _groupDTransactions():
    import pandas as pd
    return pd.DataFrame({"Transactions": [
        ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
        ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})


def _groupDMIS():
    import pandas as pd
    return pd.DataFrame({"items": ["bread", "milk", "butter", "jam"], "MIS": [4, 4, 2, 2]})


def test_count_PrefixSpan(tmp_path):
    from PAMI.sequentialPattern.basic.PrefixSpan import PrefixSpan
    path = _groupDSequences(tmp_path, "a b:c:d\na:c:d\na b:c\nb:c:d\n")
    count, miner = _groupDCounts(lambda keep: PrefixSpan(path, minSup=2, keepCandidates=keep))
    # 4 items + 11 I-extensions + 13 * 4 S-extensions of the 13 patterns
    assert count == 67
    import ast
    candidates = set(miner.getCandidatePatterns())
    assert all(tuple(ast.literal_eval(key)) in candidates for key in miner.getPatterns())


def test_count_PrefixSpanPlus(tmp_path):
    from PAMI.sequentialPattern.basic.PrefixSpanPlus import PrefixSpanPlus
    path = _groupDSequences(tmp_path, "a b -1 c -1 d\na -1 c -1 d\na b -1 c\nb -1 c -1 d\n")
    count, _ = _groupDCounts(lambda keep: PrefixSpanPlus(path, minSup=2, maxlen=2, keepCandidates=keep))
    assert count == 35


def test_count_MMSBprefixSpan(tmp_path):
    from PAMI.multipleMinimumSupportBasedSequentialPattern.basic.MMSBPrefixSpan import MMSBprefixSpan
    path = _groupDSequences(tmp_path, "a\tb\t-1\tc\t-1\td\t-1\t-2\na\t-1\tc\t-1\td\t-1\t-2\n"
                                      "a\tb\t-1\tc\t-1\t-2\nb\t-1\tc\t-1\td\t-1\t-2\n")
    count, _ = _groupDCounts(lambda keep: MMSBprefixSpan(path, minSup=2, X=0, keepCandidates=keep))
    # the search runs at minSup, as in PrefixSpan; the MIS filter reuses the computed supports
    assert count == 67


def test_count_GSP(tmp_path):
    from PAMI.sequentialPattern.basic.GSP import GSP
    path = _groupDSequences(tmp_path, "a b -1 c -1 d\na -1 c -1 d\na b -1 c\nb -1 c -1 d\n")
    count, _ = _groupDCounts(lambda keep: GSP(path, minSup=2, keepCandidates=keep))
    # 4 distinct items at the first level (not one per containing sequence) + 22 + 4 longer candidates; the
    # 4-candidate <(a b) c d> is removed by the prune step, since <(a b) d> is infrequent
    assert count == 30


def test_count_CoMine():
    from PAMI.correlatedPattern.basic.CoMine import CoMine
    count, _ = _groupDCounts(lambda keep: CoMine(_groupDTransactions(), minSup=2, minAllConf=0.5,
                                                 keepCandidates=keep))
    assert count == 8


def test_count_CoMinePlus():
    from PAMI.correlatedPattern.basic.CoMinePlus import CoMinePlus
    count, _ = _groupDCounts(lambda keep: CoMinePlus(_groupDTransactions(), minSup=2, minAllConf=0.5,
                                                     keepCandidates=keep))
    assert count == 8


def test_count_CFPGrowth():
    from PAMI.multipleMinimumSupportBasedFrequentPattern.basic.CFPGrowth import CFPGrowth
    count, _ = _groupDCounts(lambda keep: CFPGrowth(_groupDTransactions(), _groupDMIS(), keepCandidates=keep))
    assert count == 8


def test_count_CFPGrowthPlus():
    from PAMI.multipleMinimumSupportBasedFrequentPattern.basic.CFPGrowthPlus import CFPGrowthPlus
    count, _ = _groupDCounts(lambda keep: CFPGrowthPlus(_groupDTransactions(), _groupDMIS(), keepCandidates=keep))
    assert count == 8


def test_count_RSFPGrowth():
    from PAMI.relativeFrequentPattern.basic.RSFPGrowth import RSFPGrowth
    count, _ = _groupDCounts(lambda keep: RSFPGrowth(_groupDTransactions(), minSup=2, minRS=0.5,
                                                     keepCandidates=keep))
    assert count == 8


def test_count_FTFPGrowth():
    from PAMI.faultTolerantFrequentPattern.basic.FTFPGrowth import FTFPGrowth
    count, _ = _groupDCounts(lambda keep: FTFPGrowth(_groupDTransactions(), minSup=5, itemSup=2, minLength=2,
                                                     faultTolerance=1, keepCandidates=keep))
    # the 4 items of the first scan (jam fails itemSup) + 3 pairs + 1 triple; single items are not counted twice
    assert count == 8


# --- group B: partial periodic, partial periodic-frequent, weighted, geo-referenced, fuzzy partial periodic
# and uncertain miners. Each test mines the docstring example with keepCandidates False and True. ---

def _groupBCounts(make):
    import contextlib, io
    counts = []
    for keep in (False, True):
        miner = make(keep)
        with contextlib.redirect_stdout(io.StringIO()):
            miner.mine()
        counts.append(miner.getNumberOfCandidates())
    # the count does not depend on keepCandidates, and no candidate is counted twice
    assert counts[0] == counts[1] > 0
    assert counts[1] == len(miner.getCandidatePatterns())
    return counts[1], miner


def _groupBTemporal(timestamps):
    import pandas as pd
    return pd.DataFrame({"TS": timestamps, "Transactions": [
        ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
        ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})


def _groupBFuzzy():
    import pandas as pd
    return pd.DataFrame({
        "TS": [1, 2, 3, 5, 6],
        "Transactions": [["a.L", "a.M", "b.M", "b.H", "c.L"], ["a.L", "a.M", "b.M", "b.H", "c.L", "c.M"],
                         ["a.L", "a.M", "c.L", "c.M"], ["b.M", "b.H", "c.L"], ["a.L", "a.M", "b.M", "c.L", "c.M"]],
        "fuzzyValues": [[0.8, 0.2, 0.6, 0.4, 1.0], [0.6, 0.4, 0.2, 0.8, 0.4, 0.6], [0.8, 0.2, 0.6, 0.4],
                        [0.4, 0.6, 1.0], [0.4, 0.6, 1.0, 0.8, 0.2]]})


def _groupBCovered(miner, separator=None):
    """Every reported pattern is among the candidates (compared as sets of items)."""
    candidates = {frozenset(c) for c in miner.getCandidatePatterns()}
    for key in miner.getPatterns():
        items = key if isinstance(key, tuple) else [x for x in key.split(separator) if x]
        assert frozenset(items) in candidates, key


def test_count_PPPGrowth():
    from PAMI.partialPeriodicPattern.basic.PPPGrowth import PPPGrowth
    # 4 items in the first scan, and bread in the conditional database of milk
    count, miner = _groupBCounts(lambda k: PPPGrowth(_groupBTemporal([1, 2, 3, 4, 6]), minPS=2, period=2,
                                                     keepCandidates=k))
    assert count == 5
    _groupBCovered(miner, '\t')


def test_count_GThreePGrowth():
    from PAMI.partialPeriodicPattern.basic.GThreePGrowth import GThreePGrowth
    count, miner = _groupBCounts(lambda k: GThreePGrowth(_groupBTemporal([1, 2, 3, 4, 6]), minPS=2, period=2,
                                                         relativePS=0.5, keepCandidates=k))
    assert count == 5
    _groupBCovered(miner, ' ')


def test_count_Max3PGrowth():
    from PAMI.partialPeriodicPattern.maximal.Max3PGrowth import Max3PGrowth
    count, miner = _groupBCounts(lambda k: Max3PGrowth(_groupBTemporal([1, 2, 3, 4, 6]), periodicSupport=2,
                                                       period=2, keepCandidates=k))
    assert count == 5
    _groupBCovered(miner, '\t')


def test_count_GPFgrowth():
    from PAMI.partialPeriodicFrequentPattern.basic.GPFgrowth import GPFgrowth
    count, miner = _groupBCounts(lambda k: GPFgrowth(_groupBTemporal([1, 2, 3, 5, 6]), minSup=3, maxPer=2,
                                                     minPR=0.75, keepCandidates=k))
    assert count == 7
    _groupBCovered(miner, '\t')


def test_count_WFIM(tmp_path):
    from PAMI.weightedFrequentPattern.basic.WFIM import WFIM
    weights = tmp_path / "weights.txt"
    weights.write_text("bread\t0.6\nmilk\t0.8\nbutter\t1.0\njam\t0.9\n")
    db = _groupBTemporal([1, 2, 3, 4, 5]).drop(columns="TS")
    count, miner = _groupBCounts(lambda k: WFIM(db, str(weights), minSup=2, minWeight=0.5, keepCandidates=k))
    assert count == 8
    _groupBCovered(miner, '\t')


def test_count_WFRIMiner():
    import pandas as pd
    from PAMI.weightedFrequentRegularPattern.basic.WFRIMiner import WFRIMiner
    weights = pd.DataFrame({"items": ["bread", "milk", "butter", "jam"], "weight": [0.6, 0.8, 0.9, 0.5]})
    count, miner = _groupBCounts(lambda k: WFRIMiner(_groupBTemporal([1, 2, 3, 5, 6]), weights, WS=0.5,
                                                     regularity=3, keepCandidates=k))
    assert count == 7
    _groupBCovered(miner, '\t')


def test_count_GPFPMiner(tmp_path):
    from PAMI.geoReferencedPeriodicFrequentPattern.basic.GPFPMiner import GPFPMiner
    A, B, C, F, D = "Point(0 0)", "Point(0 1)", "Point(1 0)", "Point(2 0)", "Point(5 5)"
    transactions = [[A, B, C, F], [A, B, C], [A, B, F], [A, C, F, D], [B, C, D], [A, F, D], [A, B, C]]
    db, nb = tmp_path / "geoTemporalDB.txt", tmp_path / "geoNeighbours.txt"
    db.write_text("".join("\t".join([str(ts)] + items) + "\n" for ts, items in enumerate(transactions, start=1)))
    neighbours = {A: [B, C], B: [A, C], C: [A, B, F], F: [C], D: []}
    nb.write_text("".join("\t".join([item] + near) + "\n" for item, near in neighbours.items()))
    # 5 items in the first scan (each once, not again when kept) and 4 neighbouring pairs; the triple
    # {Point(1 0), Point(0 0), Point(0 1)} is no longer tested, since maxPer now prunes the joins as well (the
    # periodicity is anti-monotone) and {Point(0 0), Point(0 1)} has the periodicity 4 > maxPer
    count, miner = _groupBCounts(lambda k: GPFPMiner(str(db), str(nb), minSup=3, maxPer=3, keepCandidates=k))
    assert count == 9
    _groupBCovered(miner)


def test_count_FPPFPMiner():
    from PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPMiner import FPPFPMiner
    # 6 fuzzy terms in the first scan (the retained ones are not counted again) and 3 pairs
    count, miner = _groupBCounts(lambda k: FPPFPMiner(_groupBFuzzy(), minSup=1, maxIAT=1, minPS=2, keepCandidates=k))
    assert count == 9
    _groupBCovered(miner, '\t')


def test_count_FPPFPTwoPhase():
    from PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPTwoPhase import FPPFPTwoPhase
    count, miner = _groupBCounts(lambda k: FPPFPTwoPhase(_groupBFuzzy(), minSup=1, maxIAT=1, minPS=2,
                                                         keepCandidates=k))
    assert count == 10
    _groupBCovered(miner, '\t')


def test_count_UFGrowth(tmp_path):
    from PAMI.uncertainFrequentPattern.basic.UFGrowth import UFGrowth
    path = tmp_path / "uncertainDB.txt"
    path.write_text("a\tb\tc:0.9\t0.8\t0.6\na\tb:0.8\t0.9\na\tb\tc:0.7\t0.9\t0.8\n"
                    "a\tc:0.9\t0.7\nb\tc:0.8\t0.9\na\tb:1.0\t0.7\n")
    # 3 distinct items in the first scan (not their 14 occurrences) and 3 extensions
    count, miner = _groupBCounts(lambda k: UFGrowth(str(path), minSup=2, keepCandidates=k))
    assert count == 6
    _groupBCovered(miner, '\t')


# --- group A: periodic-frequent (PF-growth family, maximal), stable periodic-frequent, top-k stable, recurring,
# periodic-correlated and partial periodic (multiple time series) miners. Each test mines the docstring example with
# keepCandidates False and True; every item of the database and every item of a conditional database is one
# candidate. ---

def _groupACounts(make):
    import contextlib, io
    counts = []
    for keep in (False, True):
        miner = make(keep)
        with contextlib.redirect_stdout(io.StringIO()):
            miner.mine()
        counts.append(miner.getNumberOfCandidates())
    # the count does not depend on keepCandidates, and no candidate is counted twice
    assert counts[0] == counts[1] > 0
    assert counts[1] == len(miner.getCandidatePatterns())
    return counts[1], miner


def _groupATemporal(timestamps):
    import pandas as pd
    return pd.DataFrame({"TS": timestamps, "Transactions": [
        ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
        ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})


def _groupAItems(pattern):
    return frozenset(x for x in pattern.replace('\t', ' ').split(' ') if x)


def _groupAReportedAreCandidates(miner):
    candidates = {frozenset(c) for c in miner.getCandidatePatterns()}
    assert all(_groupAItems(p) in candidates for p in miner.getPatterns())


_groupAItemsTested = {('bread',), ('milk',), ('butter',), ('jam',)}


def test_count_PFPGrowth():
    from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth
    count, miner = _groupACounts(lambda keep: PFPGrowth(_groupATemporal([1, 2, 3, 4, 6]), minSup=3, maxPer=2,
                                                        keepCandidates=keep))
    # the four items, then bread in the conditional database of milk
    assert count == 5
    assert set(miner.getCandidatePatterns()) == _groupAItemsTested | {('milk', 'bread')}
    _groupAReportedAreCandidates(miner)


def test_count_PFPGrowthPlus():
    from PAMI.periodicFrequentPattern.basic.PFPGrowthPlus import PFPGrowthPlus
    count, miner = _groupACounts(lambda keep: PFPGrowthPlus(_groupATemporal([1, 2, 3, 4, 6]), minSup=3, maxPer=2,
                                                            keepCandidates=keep))
    assert count == 5
    assert set(miner.getCandidatePatterns()) == _groupAItemsTested | {('milk', 'bread')}
    _groupAReportedAreCandidates(miner)


def test_count_PSGrowth():
    from PAMI.periodicFrequentPattern.basic.PSGrowth import PSGrowth
    count, miner = _groupACounts(lambda keep: PSGrowth(_groupATemporal([1, 2, 3, 4, 6]), minSup=3, maxPer=2,
                                                       keepCandidates=keep))
    assert count == 5
    assert set(miner.getCandidatePatterns()) == _groupAItemsTested | {('milk', 'bread')}
    _groupAReportedAreCandidates(miner)


def test_count_MaxPFGrowth():
    from PAMI.periodicFrequentPattern.maximal.MaxPFGrowth import MaxPFGrowth
    count, miner = _groupACounts(lambda keep: MaxPFGrowth(_groupATemporal([1, 2, 3, 4, 6]), minSup=3, maxPer=2,
                                                          keepCandidates=keep))
    assert count == 5
    assert set(miner.getCandidatePatterns()) == _groupAItemsTested | {('milk', 'bread')}
    _groupAReportedAreCandidates(miner)


def test_count_SPPGrowth():
    from PAMI.stablePeriodicFrequentPattern.basic.SPPGrowth import SPPGrowth
    count, miner = _groupACounts(lambda keep: SPPGrowth(_groupATemporal([1, 2, 3, 5, 6]), minSup=3, maxPer=2,
                                                        maxLa=1, keepCandidates=keep))
    # the four items, then bread and milk in the conditional database of butter and bread in that of milk
    assert count == 7
    assert set(miner.getCandidatePatterns()) == _groupAItemsTested | {
        ('butter', 'bread'), ('butter', 'milk'), ('milk', 'bread')}
    _groupAReportedAreCandidates(miner)


def test_count_SPPGrowthDump():
    from PAMI.stablePeriodicFrequentPattern.basic.SPPGrowthDump import SPPGrowth
    count, miner = _groupACounts(lambda keep: SPPGrowth(_groupATemporal([1, 2, 3, 5, 6]), minSup=3, maxPer=2,
                                                        maxLa=1, keepCandidates=keep))
    assert count == 7
    _groupAReportedAreCandidates(miner)


def test_count_TSPIN():
    from PAMI.stablePeriodicFrequentPattern.topK.TSPIN import TSPIN
    count, miner = _groupACounts(lambda keep: TSPIN(_groupATemporal([1, 2, 3, 5, 6]), maxPer=2, maxLa=1, k=3,
                                                    keepCandidates=keep))
    assert count == 7
    assert set(miner.getCandidatePatterns()) == _groupAItemsTested | {
        ('butter', 'bread'), ('butter', 'milk'), ('milk', 'bread')}
    _groupAReportedAreCandidates(miner)


def test_count_RPGrowth():
    from PAMI.recurringPattern.basic.RPGrowth import RPGrowth
    count, miner = _groupACounts(lambda keep: RPGrowth(_groupATemporal([1, 2, 3, 5, 6]), maxPer=1, minPS=2,
                                                       minRec=2, keepCandidates=keep))
    assert count == 5
    assert set(miner.getCandidatePatterns()) == _groupAItemsTested | {('milk', 'bread')}
    _groupAReportedAreCandidates(miner)


def test_count_EPCPGrowth():
    from PAMI.periodicCorrelatedPattern.basic.EPCPGrowth import EPCPGrowth
    count, miner = _groupACounts(lambda keep: EPCPGrowth(_groupATemporal([1, 2, 3, 5, 6]), minSup=3, minAllConf=0.7,
                                                         maxPer=3, maxPerAllConf=1.5, keepCandidates=keep))
    assert count == 7
    assert set(miner.getCandidatePatterns()) == _groupAItemsTested | {
        ('butter', 'bread'), ('butter', 'milk'), ('milk', 'bread')}
    _groupAReportedAreCandidates(miner)


def test_count_PPGrowth_multipleTimeSeries():
    from PAMI.partialPeriodicPatternInMultipleTimeSeries.PPGrowth import PPGrowth
    count, miner = _groupACounts(lambda keep: PPGrowth(_groupATemporal([1, 2, 3, 5, 6]), periodicSupport=2,
                                                       period=1, keepCandidates=keep))
    # the four items, then bread in the conditional database of milk (it counted only the four items before)
    assert count == 5
    assert set(miner.getCandidatePatterns()) == _groupAItemsTested | {('milk', 'bread')}
    _groupAReportedAreCandidates(miner)


# --- group C: geo-referenced frequent patterns (FSP-growth, GeoBit-growth, PGeoBit-growth, the GeoVert vertical
# miners) and spatial PrefixSpan. Each test mines the docstring example with keepCandidates False and True. ---

def _groupCCounts(make):
    import contextlib, io
    counts = []
    for keep in (False, True):
        miner = make(keep)
        with contextlib.redirect_stdout(io.StringIO()):
            miner.mine()
        counts.append(miner.getNumberOfCandidates())
    # the count does not depend on keepCandidates, and no candidate is counted twice
    assert counts[0] == counts[1] > 0
    candidates = miner.getCandidatePatterns()
    assert counts[1] == len(candidates)
    # every reported pattern is a candidate, in the representation of the miner
    kept = set(candidates)
    for pattern in miner.getPatterns():
        assert (tuple(pattern.split("\t")) if isinstance(pattern, str) else pattern) in kept
    assert len(miner.getPatterns()) == 9
    return counts[1]


def _groupCGeo(module, name, **options):
    import importlib
    import pandas as pd
    A, B, C, F, D = "Point(0 0)", "Point(0 1)", "Point(1 0)", "Point(2 0)", "Point(5 5)"
    db = pd.DataFrame({"Transactions": [
        [A, B, C, F], [A, B, C], [A, B, F], [A, C, F, D], [B, C, D], [A, F, D], [A, B, C]]})
    nb = pd.DataFrame({"items": [A, B, C, F, D], "Neighbours": [[B, C], [A, C], [A, B, F], [C], []]})
    cls = getattr(importlib.import_module("PAMI.georeferencedFrequentPattern.basic." + module), name)
    return _groupCCounts(lambda keep: cls(db, nb, minSup=3, keepCandidates=keep, **options))


def test_count_FSPGrowth():
    # 5 items, then the items of the conditional bases of Point(5 5) (4), Point(2 0) (3), Point(1 0) (2),
    # {Point(1 0), Point(0 1)} (1) and Point(0 1) (1)
    assert _groupCGeo("FSPGrowth", "FSPGrowth") == 16


def test_count_SpatialFPGrowth():
    assert _groupCGeo("FSPGrowth", "SpatialFPGrowth") == 16


def test_count_GeoBitGrowth():
    assert _groupCGeo("GeoBitGrowth", "GeoBitGrowth") == 10


def test_count_GeoBitGrowthNoMerge():
    assert _groupCGeo("GeoBitGrowth", "GeoBitGrowthNoMerge") == 10


def test_count_GFPGrowthLocal():
    assert _groupCGeo("GFPGrowthLocal", "GFPGrowthLocal") == 10


def test_count_PGeoBitGrowth():
    pytest.importorskip("numba")
    assert _groupCGeo("PGeoBitGrowth", "PGeoBitGrowth") == 10
    assert _groupCGeo("PGeoBitGrowth", "PGeoBitGrowth", threads=2) == 10


def test_count_PGeoBitGrowth1():
    pytest.importorskip("numba")
    assert _groupCGeo("PGeoBitGrowth", "PGeoBitGrowth1") == 10


def test_count_GFPBitDFS():
    # 5 items and 5 joins of neighbouring members
    assert _groupCGeo("GFPBitDFS", "GFPBitDFS") == 10


def test_count_GFPCBitDFS():
    assert _groupCGeo("GFPCBitDFS", "GFPCBitDFS") == 10


def test_count_GFPTidDFS():
    assert _groupCGeo("GFPTidDFS", "GFPTidDFS") == 10


def test_count_GFPBitDFSPlus():
    pytest.importorskip("numba")
    assert _groupCGeo("GFPBitDFSPlus", "GFPBitDFSPlus") == 10
    assert _groupCGeo("GFPBitDFSPlus", "GFPBitDFSPlus", threads=2) == 10


def test_count_GFPCBitDFSPlus():
    pytest.importorskip("numba")
    assert _groupCGeo("GFPCBitDFSPlus", "GFPCBitDFSPlus") == 10


def test_count_GFPTidDFSPlus():
    pytest.importorskip("numba")
    assert _groupCGeo("GFPTidDFSPlus", "GFPTidDFSPlus") == 10


def test_count_spatialPrefixSpan(tmp_path):
    import contextlib, io
    from PAMI.sequentialSpatialPattern.basic.spatialPrefixSpan import spatialPrefixSpan
    sequences, neighbours = tmp_path / "geoSequences.txt", tmp_path / "geoSequenceNeighbours.txt"
    sequences.write_text("a -1 b c -1 d -1 -2\na b -1 c -1 -2\na -1 c -1 d -1 -2\nb -1 a c -1 d -1 -2\n")
    near = {"a": ["b", "c", "d"], "b": ["a", "c"], "c": ["a", "b", "d"], "d": ["a", "c"]}
    neighbours.write_text("".join("\t".join([item] + n) + "\n" for item, n in near.items()))
    counts = []
    for keep in (False, True):
        miner = spatialPrefixSpan(str(sequences), str(neighbours), minSup=2, keepCandidates=keep)
        with contextlib.redirect_stdout(io.StringIO()):
            miner.mine()
        counts.append(miner.getNumberOfCandidates())
    assert counts[0] == counts[1] == 16
    candidates = miner.getCandidatePatterns()
    assert len(candidates) == 16
    flat = set()
    for pattern in candidates:   # a candidate is a tuple of itemsets; a pattern is the str of its flat list
        items = []
        for itemset in pattern:
            items.extend(itemset)
            items.append(-1)
        flat.add(str(items))
    assert len(miner.getPatterns()) == 9 and set(miner.getPatterns()) <= flat
