"""Regression tests for the known bugs of the misc group of PAMI families.

Each test is named after the bug it covers; the numbers refer to the bug list of the misc group (uncertain,
uncertain periodic, uncertain georeferenced, uncertain fault-tolerant and weighted uncertain frequent patterns,
sequential patterns, contiguous patterns, subgraph mining, uncertain graph mining and graph transactional
coverage patterns).
"""

import contextlib
import functools
import http.server
import importlib
import io
import itertools
import os
import random
import subprocess
import sys
import threading
from fractions import Fraction

import pandas as pd
import pytest



@pytest.fixture(autouse=True)
def _keepCandidates(monkeypatch):
    """These tests inspect the candidates themselves, which miners keep only on request (keepCandidates=True)."""
    from PAMI._candidatePatterns import CandidatePatternsMixin
    monkeypatch.setattr(CandidatePatternsMixin, '_keepCandidates', True)

def quiet(function, *args, **kwargs):
    """Call a function without its console output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def mine(obj):
    quiet(obj.mine)
    return obj


@pytest.fixture
def server(tmp_path):
    """Serve tmp_path over HTTP on 127.0.0.1 and return the base URL."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    handler.log_message = lambda *args: None
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield "http://127.0.0.1:%d/" % httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def runModule(module, *args, cwd=None):
    """Run a PAMI module as a terminal program and return the completed process."""
    return subprocess.run([sys.executable, "-m", module] + [str(a) for a in args], capture_output=True, text=True,
                          cwd=cwd, timeout=60)


# ---------------------------------------------------------------------------------------------------------------
# uncertainFrequentPattern
# ---------------------------------------------------------------------------------------------------------------

UNCERTAIN = [[("a", 0.9), ("b", 0.8), ("c", 0.6)], [("a", 0.8), ("b", 0.9)], [("a", 0.7), ("b", 0.9), ("c", 0.8)],
             [("a", 0.9), ("c", 0.7)], [("b", 0.8), ("c", 0.9)], [("a", 1.0), ("b", 0.7)]]
UNCERTAIN_AT_2 = {frozenset("a"): 4.3, frozenset("b"): 4.1, frozenset("c"): 3.0, frozenset("ab"): 2.77}
UFP = {"PUFGrowth": "PUFGrowth", "CUFPTree": "CUFPTree", "TubeP": "TubeP", "TubeS": "TubeS", "UFGrowth": "UFGrowth",
       "UVECLAT": "UVEclat"}
BRACKET = {"CUFPTree", "TUFP"}


def ufpClass(module):
    mod = importlib.import_module("PAMI.uncertainFrequentPattern.basic." + module)
    return getattr(mod, UFP.get(module, module))


def writeUncertain(db, path, bracket):
    with open(path, "w") as f:
        for t in db:
            if bracket:
                f.write("\t".join("%s(%s)" % (i, p) for i, p in t) + "\n")
            else:
                f.write("\t".join(i for i, _ in t) + ":" + "\t".join(str(p) for _, p in t) + "\n")


def uncertainFrame(db):
    return pd.DataFrame({"Transactions": [[i for i, _ in t] for t in db], "uncertain": [[p for _, p in t] for t in db]})


def asSets(patterns):
    return {frozenset(k.split()) if isinstance(k, str) else frozenset(k): v for k, v in patterns.items()}


def roundValues(patterns, digits=6):
    return {k: round(v, digits) for k, v in asSets(patterns).items()}


def bruteExpectedSupports(db):
    """Exact expected support of every pattern that occurs in the database."""
    items = sorted({i for t in db for i, _ in t})
    out = {}
    for k in range(1, len(items) + 1):
        for c in itertools.combinations(items, k):
            s = Fraction(0)
            for t in db:
                d = dict(t)
                if all(i in d for i in c):
                    p = Fraction(1)
                    for i in c:
                        p *= Fraction(d[i]).limit_denominator(1000)
                    s += p
            if s > 0:
                out[frozenset(c)] = s
    return out


def randomUncertain(rng):
    probabilities = [0.1, 0.2, 0.25, 0.3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0]
    return [[(i, rng.choice(probabilities)) for i in sorted(rng.sample("abcdef", rng.randint(1, 5)))]
            for _ in range(rng.randint(3, 10))]


@pytest.mark.parametrize("module", sorted(UFP))
def test_bug01_uncertain_dataframe_input(module):
    obj = mine(ufpClass(module)(uncertainFrame(UNCERTAIN), 2))
    assert roundValues(obj.getPatterns(), 2) == UNCERTAIN_AT_2


def test_bug01_uncertain_dataframe_input_tufp():
    obj = mine(ufpClass("TUFP")(uncertainFrame(UNCERTAIN), 4))
    assert roundValues(obj.getPatterns(), 2) == UNCERTAIN_AT_2


@pytest.mark.parametrize("module", sorted(UFP) + ["TUFP"])
def test_bug02_uncertain_url_input(module, tmp_path, server):
    writeUncertain(UNCERTAIN, tmp_path / "db.txt", module in BRACKET)
    obj = mine(ufpClass(module)(server + "db.txt", 4 if module == "TUFP" else 2))
    assert roundValues(obj.getPatterns(), 2) == UNCERTAIN_AT_2


@pytest.mark.parametrize("module", sorted(UFP))
@pytest.mark.parametrize("minSup", ["0.34", 0.34, "2", 2])
def test_bug03_bug04_uncertain_threshold_types(module, minSup, tmp_path):
    # 0.34 of 6 transactions is 2.04, which keeps a, b, c and ab (2.77) as minSup = 2 does
    path = tmp_path / "db.txt"
    writeUncertain(UNCERTAIN, path, module in BRACKET)
    obj = mine(ufpClass(module)(str(path), minSup))
    assert roundValues(obj.getPatterns(), 2) == UNCERTAIN_AT_2


@pytest.mark.parametrize("module", sorted(UFP))
def test_bug05_uncertain_no_stale_patterns(module, tmp_path):
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    writeUncertain(UNCERTAIN, first, module in BRACKET)
    writeUncertain([[("x", 0.9), ("y", 0.9)], [("x", 0.9), ("y", 0.9)], [("x", 0.9)]], second, module in BRACKET)
    cls = ufpClass(module)
    mine(cls(str(first), 1))
    obj = mine(cls(str(second), 1))
    assert roundValues(obj.getPatterns(), 2) == {frozenset("x"): 2.7, frozenset("y"): 1.8, frozenset("xy"): 1.62}
    # a second call of mine() on the same object gives the same result, also for a proportion
    obj = cls(str(first), 0.34)
    assert asSets(mine(obj).getPatterns()) == asSets(mine(obj).getPatterns())


@pytest.mark.parametrize("module", sorted(UFP))
def test_bug06_bug07_uncertain_equal_brute_force(module, tmp_path):
    rng = random.Random(5)
    cls = ufpClass(module)
    for trial in range(40):
        db = randomUncertain(rng)
        minSup = [1, 0.2, "0.3", "2"][trial % 4]
        threshold = Fraction(minSup) * (len(db) if isinstance(minSup, float) or "." in str(minSup) else 1)
        exact = bruteExpectedSupports(db)
        if any(abs(v - threshold) < Fraction(1, 10 ** 6) for v in exact.values()):
            continue
        expected = {c: round(float(v), 6) for c, v in exact.items() if v >= threshold}
        path = tmp_path / ("db%d.txt" % trial)
        writeUncertain(db, path, module in BRACKET)
        assert roundValues(mine(cls(str(path), minSup)).getPatterns()) == expected, (db, minSup)


def test_bug06_conditional_supports_aligned():
    # in the conditional pattern base of e, the path of the first node is dropped (it holds no frequent item),
    # so that the old code gave the support of the first path to the second one
    db = [[("a", 1.0), ("b", 1.0), ("c", 1.0)], [("a", 1.0), ("b", 1.0), ("c", 1.0)], [("d", 1.0), ("e", 0.1)],
          [("a", 1.0), ("e", 1.0)], [("a", 1.0), ("e", 1.0)], [("d", 1.0)]]
    for module in ("PUFGrowth", "CUFPTree"):
        frame = uncertainFrame(db)
        got = roundValues(mine(ufpClass(module)(frame, 2)).getPatterns())
        assert got[frozenset("ae")] == 2.0
        assert frozenset("de") not in got


def test_bug07_ufgrowth_finds_multi_item_patterns_and_candidates():
    obj = mine(ufpClass("UFGrowth")(uncertainFrame(UNCERTAIN), 2))
    assert roundValues(obj.getPatterns(), 2) == UNCERTAIN_AT_2
    assert "a\tb" in obj.getPatterns()
    assert len(obj.getCandidatePatterns()) > 0


def bruteTopK(db, k):
    exact = sorted(((float(v), c) for c, v in bruteExpectedSupports(db).items()), key=lambda x: -x[0])
    return exact[:k], exact


@pytest.mark.parametrize("k", [1, 2, 4, 5, 7, "3"])
def test_bug08_tufp_is_top_k(k):
    obj = mine(ufpClass("TUFP")(uncertainFrame(UNCERTAIN), k))
    got = roundValues(obj.getPatterns())
    top, _ = bruteTopK(UNCERTAIN, int(k))
    assert len(got) == int(k)
    assert sorted(got.values(), reverse=True) == [round(v, 6) for v, _ in top]
    assert all(key == key.strip() for key in obj.getPatterns())       # items joined by a space, no trailing one


def test_bug08_tufp_multi_character_items_and_brute_force():
    rng = random.Random(3)
    for _ in range(60):
        db = [[("item" + i, p) for i, p in t] for t in randomUncertain(rng)]
        k = rng.randint(1, 10)
        obj = mine(ufpClass("TUFP")(uncertainFrame(db), k))
        got = asSets(obj.getPatterns())
        top, exact = bruteTopK(db, k)
        assert len(got) == len(top)
        assert sorted((round(v, 9) for v in got.values()), reverse=True) == [round(v, 9) for v, _ in top]
        values = {c: v for v, c in exact}
        assert all(abs(values[c] - v) < 1e-9 for c, v in got.items())


@pytest.mark.parametrize("module", sorted(UFP) + ["TUFP"])
def test_bug10_uncertain_terminal_program(module, tmp_path):
    path, out = tmp_path / "db.txt", tmp_path / "out.txt"
    writeUncertain(UNCERTAIN, path, module in BRACKET)
    name = "PAMI.uncertainFrequentPattern.basic." + module
    done = runModule(name, path, out, 4 if module == "TUFP" else 2)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("successfully") == 1
    assert "Patterns: 4" in done.stdout
    assert len(out.read_text().splitlines()) == 4
    assert runModule(name, path).returncode == 1


@pytest.mark.parametrize("module", sorted(UFP) + ["TUFP"])
def test_bug11_uncertain_dataframe_without_trailing_space(module):
    obj = mine(ufpClass(module)(uncertainFrame(UNCERTAIN), 4 if module == "TUFP" else 2))
    patterns = obj.getPatternsAsDataFrame()["Patterns"].tolist()
    assert sorted(patterns, key=len)[-1] in ("a b", "b a")
    assert all(p == p.strip() for p in patterns)


# ---------------------------------------------------------------------------------------------------------------
# uncertainPeriodicFrequentPattern
# ---------------------------------------------------------------------------------------------------------------

UPFP = ["UPFPGrowth", "UPFPGrowthPlus"]
TEMPORAL = list(zip(range(1, 7), UNCERTAIN))
TEMPORAL_RESULT = {frozenset("a"): (4.3, 2), frozenset("b"): (4.1, 2), frozenset("c"): (3.0, 2),
                   frozenset("ab"): (2.77, 3), frozenset("ac"): (1.73, 2), frozenset("bc"): (1.92, 2)}


def upfpClass(name):
    return getattr(importlib.import_module("PAMI.uncertainPeriodicFrequentPattern.basic." + name), name)


def writeTemporal(db, path):
    with open(path, "w") as f:
        for ts, t in db:
            f.write(str(ts) + "\t" + "\t".join(i for i, _ in t) + ":" + "\t".join(str(p) for _, p in t) + "\n")


def temporalFrame(db):
    return pd.DataFrame({"TS": [ts for ts, _ in db], "Transactions": [[i for i, _ in t] for _, t in db],
                         "uncertain": [[p for _, p in t] for _, t in db]})


def periodicValues(patterns):
    return {frozenset(k.split()): (round(v[0], 2), v[1]) for k, v in patterns.items()}


def bruteUncertainPeriodic(db):
    items = sorted({i for _, t in db for i, _ in t})
    maxTS = max(ts for ts, _ in db)
    out = {}
    for k in range(1, len(items) + 1):
        for c in itertools.combinations(items, k):
            stamps, support = [], Fraction(0)
            for ts, t in db:
                d = dict(t)
                if all(i in d for i in c):
                    stamps.append(ts)
                    p = Fraction(1)
                    for i in c:
                        p *= Fraction(d[i]).limit_denominator(1000)
                    support += p
            if stamps:
                out[frozenset(c)] = (support, max(b - a for a, b in zip([0] + stamps, stamps + [maxTS])))
    return out


@pytest.mark.parametrize("name", UPFP)
def test_bug12_upfp_timestamp_is_not_an_item(name, tmp_path):
    path = tmp_path / "temporal.txt"
    writeTemporal(TEMPORAL, path)
    obj = mine(upfpClass(name)(str(path), 1, 6))
    assert periodicValues(obj.getPatterns()) == TEMPORAL_RESULT


@pytest.mark.parametrize("name", UPFP)
def test_bug13_upfp_second_mine_same_result(name, tmp_path):
    path = tmp_path / "temporal.txt"
    writeTemporal(TEMPORAL, path)
    obj = upfpClass(name)(str(path), 0.2, 0.9)
    first = periodicValues(mine(obj).getPatterns())
    assert periodicValues(mine(obj).getPatterns()) == first
    out = tmp_path / "out.txt"
    done = runModule("PAMI.uncertainPeriodicFrequentPattern.basic." + name, path, out, 1, 6)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("successfully") == 1 and "Patterns: 6" in done.stdout
    assert runModule("PAMI.uncertainPeriodicFrequentPattern.basic." + name, path).returncode == 1


@pytest.mark.parametrize("name", UPFP)
def test_bug14_upfp_dataframe_proportions_last_timestamp(name):
    # timestamps 2, 4, ..., 12: the last period ends at the largest timestamp (12), not at the number of lines (6)
    db = [(2 * ts, t) for ts, t in TEMPORAL]
    obj = mine(upfpClass(name)(temporalFrame(db), 1, 12))
    got = periodicValues(obj.getPatterns())
    assert got[frozenset("a")] == (4.3, 4) and got[frozenset("c")] == (3.0, 4)
    # maxPer = 0.4 of the largest timestamp 12 is 4.8, minSup = 0.4 of 6 transactions is 2.4
    got = periodicValues(mine(upfpClass(name)(temporalFrame(db), 0.4, 0.4)).getPatterns())
    assert got == {frozenset("a"): (4.3, 4), frozenset("b"): (4.1, 4), frozenset("c"): (3.0, 4)}
    got = periodicValues(mine(upfpClass(name)(temporalFrame(db), "0.4", "4")).getPatterns())
    assert got == {frozenset("a"): (4.3, 4), frozenset("b"): (4.1, 4), frozenset("c"): (3.0, 4)}
    assert all(p == p.strip() for p in obj.getPatternsAsDataFrame()["Patterns"])


@pytest.mark.parametrize("name", UPFP)
def test_bug14_upfp_equal_brute_force(name):
    rng = random.Random(9)
    for trial in range(60):
        stamps = sorted(rng.sample(range(1, 20), rng.randint(3, 10)))
        db = [(ts, [(i, rng.choice([0.1, 0.25, 0.5, 0.6, 0.8, 0.9, 1.0]))
                    for i in sorted(rng.sample("abcde", rng.randint(1, 4)))]) for ts in stamps]
        minSup, maxPer = [(1, 6), (0.2, 0.5), ("0.1", "8")][trial % 3]
        threshold = Fraction(minSup) * (len(db) if "." in str(minSup) else 1)
        perThreshold = Fraction(maxPer) * (stamps[-1] if "." in str(maxPer) else 1)
        exact = bruteUncertainPeriodic(db)
        if any(abs(v[0] - threshold) < Fraction(1, 10 ** 6) for v in exact.values()):
            continue
        expected = {c: (round(float(v[0]), 6), v[1]) for c, v in exact.items()
                    if v[0] >= threshold and v[1] <= perThreshold}
        got = mine(upfpClass(name)(temporalFrame(db), minSup, maxPer)).getPatterns()
        assert {frozenset(k.split()): (round(v[0], 6), v[1]) for k, v in got.items()} == expected, (db, minSup, maxPer)


# ---------------------------------------------------------------------------------------------------------------
# uncertainGeoreferencedFrequentPattern
# ---------------------------------------------------------------------------------------------------------------

GFP_RESULT = {frozenset("a"): 4.3, frozenset("b"): 4.1, frozenset("c"): 3.0, frozenset("ab"): 2.77,
              frozenset("bc"): 1.92}


def gfpClass():
    from PAMI.uncertainGeoreferencedFrequentPattern.basic.GFPGrowth import GFPGrowth
    return GFPGrowth


@pytest.mark.parametrize("minSup", [0.25, "0.25", "1", 1])
def test_bug16_gfp_threshold_conversion(minSup, tmp_path):
    db, nb = tmp_path / "db.txt", tmp_path / "nb.txt"
    writeUncertain(UNCERTAIN, db, False)
    nb.write_text("a\tb\nb\ta\tc\nc\tb\n")
    got = roundValues(mine(gfpClass()(str(db), str(nb), minSup)).getPatterns(), 2)
    # 0.25 of 6 transactions is 1.5; at 1 and 1.5 alike, ac (1.73) is not reported since a and c are not neighbours
    assert got == GFP_RESULT


def test_bug16_gfp_dataframe_and_url_inputs(tmp_path, server):
    nbFrame = pd.DataFrame({"items": ["a", "b", "c"], "Neighbours": [["b"], ["a", "c"], ["b"]]})
    got = roundValues(mine(gfpClass()(uncertainFrame(UNCERTAIN), nbFrame, 1.5 / 6)).getPatterns(), 2)
    assert got == GFP_RESULT
    writeUncertain(UNCERTAIN, tmp_path / "db.txt", False)
    (tmp_path / "nb.txt").write_text("a\tb\nb\ta\tc\nc\tb\n")
    got = roundValues(mine(gfpClass()(server + "db.txt", server + "nb.txt", 0.25)).getPatterns(), 2)
    assert got == GFP_RESULT
    # a second call of mine() gives the same result
    obj = gfpClass()(uncertainFrame(UNCERTAIN), nbFrame, 0.25)
    assert mine(obj).getPatterns() == mine(obj).getPatterns()


def test_bug17_gfp_no_side_file_and_pairwise_neighbours(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # b lists c but c does not list b: only mutual neighbours count, so bc is not a pattern
    nbFrame = pd.DataFrame({"items": ["a", "b", "c"], "Neighbours": [["b", "c"], ["a", "c"], ["a"]]})
    obj = mine(gfpClass()(uncertainFrame(UNCERTAIN), nbFrame, 1))
    got = roundValues(obj.getPatterns(), 2)
    assert got == {frozenset("a"): 4.3, frozenset("b"): 4.1, frozenset("c"): 3.0, frozenset("ab"): 2.77,
                   frozenset("ac"): 1.73}
    quiet(obj.printResults)
    assert not (tmp_path / "patterns.txt").exists()
    assert all(p == p.strip() and "\t" not in p for p in obj.getPatternsAsDataFrame()["Patterns"])


def test_bug16_gfp_equal_brute_force():
    rng = random.Random(4)
    for trial in range(50):
        db = randomUncertain(rng)
        listed = {i: {j for j in "abcdef" if j != i and rng.random() < 0.6} for i in "abcdef"}
        mutual = {i: {j for j in listed[i] if i in listed[j]} for i in listed}
        minSup = [1, 0.2, "0.3"][trial % 3]
        threshold = Fraction(minSup) * (len(db) if "." in str(minSup) else 1)
        exact = bruteExpectedSupports(db)
        if any(abs(v - threshold) < Fraction(1, 10 ** 6) for v in exact.values()):
            continue
        expected = {c: round(float(v), 6) for c, v in exact.items() if v >= threshold
                    and all(b in mutual[a] for a, b in itertools.combinations(sorted(c), 2))}
        nbFrame = pd.DataFrame({"items": list(listed), "Neighbours": [sorted(v) for v in listed.values()]})
        got = mine(gfpClass()(uncertainFrame(db), nbFrame, minSup)).getPatterns()
        assert roundValues(got) == expected, (db, listed, minSup)


def test_bug16_gfp_terminal_program(tmp_path):
    db, nb, out = tmp_path / "db.txt", tmp_path / "nb.txt", tmp_path / "out.txt"
    writeUncertain(UNCERTAIN, db, False)
    nb.write_text("a\tb\nb\ta\tc\nc\tb\n")
    name = "PAMI.uncertainGeoreferencedFrequentPattern.basic.GFPGrowth"
    done = runModule(name, db, out, nb, "0.25")
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("successfully") == 1 and "Patterns: 5" in done.stdout
    assert runModule(name, db).returncode == 1


# ---------------------------------------------------------------------------------------------------------------
# uncertainFaultTolerantFrequentPattern
# ---------------------------------------------------------------------------------------------------------------

FT_DB = [set("abc"), set("ab"), set("abc"), set("ac"), set("bc"), set("ab")]


def vbft():
    from PAMI.uncertainFaultTolerantFrequentPattern.VBFTMine import VBFTMine
    return VBFTMine


def bruteFaultTolerant(db, minSup, itemSup, minLength, delta):
    items = sorted({i for t in db for i in t})
    out = {}
    for k in range(1, len(items) + 1):
        for c in itertools.combinations(items, k):
            ft = [t for t in db if len(set(c) & t) >= len(c) - delta]
            if len(ft) >= minSup and len(c) >= minLength and all(sum(i in t for t in ft) >= itemSup for i in c):
                out[c] = len(ft)
    return out


def test_bug18_vbft_min_length_is_used():
    obj = mine(vbft()(pd.DataFrame({"Transactions": [sorted(t) for t in FT_DB]}), 3, 3, 1, 0))
    assert obj.getPatterns() == {("a",): 5, ("b",): 5, ("c",): 4, ("a", "b"): 4, ("a", "c"): 3, ("b", "c"): 3}
    obj = mine(vbft()(pd.DataFrame({"Transactions": [sorted(t) for t in FT_DB]}), 3, 3, 2, 0))
    assert obj.getPatterns() == {("a", "b"): 4, ("a", "c"): 3, ("b", "c"): 3}


def test_bug19_vbft_dataframe_and_no_class_state(tmp_path):
    other = tmp_path / "other.txt"
    other.write_text("p\tq\np\tq\n")
    mine(vbft()(str(other), 1, 1, 1, 0))
    obj = mine(vbft()(pd.DataFrame({"Transactions": [["x", "y"], ["x", "y"]]}), 1, 1, 1, 0))
    assert obj.getPatterns() == {("x",): 2, ("y",): 2, ("x", "y"): 2}
    assert mine(obj).getPatterns() == {("x",): 2, ("y",): 2, ("x", "y"): 2}


def test_bug20_vbft_fault_tolerant_support_equals_brute_force():
    # abc with delta = 1: a transaction must hold two of a, b and c; all six do
    obj = mine(vbft()(pd.DataFrame({"Transactions": [sorted(t) for t in FT_DB + [set("a")]]}), 4, 3, 3, 1))
    assert obj.getPatterns() == {("a", "b", "c"): 6}
    rng = random.Random(8)
    for trial in range(120):
        db = [set(rng.sample("abcdef", rng.randint(1, 5))) for _ in range(rng.randint(3, 10))]
        delta, minLength = rng.randint(0, 2), rng.randint(1, 3)
        minSup, itemSup = [(rng.randint(1, len(db)), rng.randint(1, len(db))), (0.5, 0.3), ("2", "0.25")][trial % 3]
        absolute = lambda v: float(v) * len(db) if "." in str(v) else int(v)
        expected = bruteFaultTolerant(db, absolute(minSup), absolute(itemSup), minLength, delta)
        frame = pd.DataFrame({"Transactions": [sorted(t) for t in db]})
        assert mine(vbft()(frame, minSup, itemSup, minLength, delta)).getPatterns() == expected


def test_bug21_vbft_url_and_terminal_program(tmp_path, server):
    path = tmp_path / "db.txt"
    path.write_text("".join("\t".join(sorted(t)) + "\n" for t in FT_DB))
    obj = mine(vbft()(server + "db.txt", 3, 3, 2, 0))
    assert obj.getPatterns() == {("a", "b"): 4, ("a", "c"): 3, ("b", "c"): 3}
    name = "PAMI.uncertainFaultTolerantFrequentPattern.VBFTMine"
    done = runModule(name, path, tmp_path / "out.txt", 3, 3, 2, 0)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("successfully") == 1 and "Patterns: 3" in done.stdout
    done = runModule(name, path, cwd=tmp_path)
    assert done.returncode == 1 and "Usage" in done.stdout


# ---------------------------------------------------------------------------------------------------------------
# weightedUncertainFrequentPattern
# ---------------------------------------------------------------------------------------------------------------

def wufim():
    from PAMI.weightedUncertainFrequentPattern.basic.WUFIM import WUFIM
    return WUFIM


WEIGHTS = pd.DataFrame({"items": ["a", "b", "c"], "weights": [0.5, 0.8, 0.6]})


def test_bug22_wufim_item_without_weight():
    weights = pd.DataFrame({"items": ["a", "b"], "weights": [0.5, 0.8]})
    got = roundValues(mine(wufim()(uncertainFrame(UNCERTAIN), weights, 2, 1)).getPatterns(), 2)
    assert got == {frozenset("a"): 4.3, frozenset("b"): 4.1, frozenset("ab"): 2.77}


def test_bug23_wufim_dataframe_save_and_state(tmp_path):
    obj = mine(wufim()(uncertainFrame(UNCERTAIN), WEIGHTS, 2, 0.25))
    assert roundValues(obj.getPatterns(), 2) == UNCERTAIN_AT_2
    assert sorted(obj.getPatternsAsDataFrame()["Patterns"]) == ["a", "b", "b a", "c"]
    obj.save(str(tmp_path / "out.txt"))
    lines = sorted(line.split(":")[0] for line in (tmp_path / "out.txt").read_text().splitlines())
    assert lines == ["a", "b", "b\ta", "c"]
    # no stale patterns of an earlier database, and the same result on a second call
    other = uncertainFrame([[("x", 0.9), ("y", 0.9)], [("x", 0.9), ("y", 0.9)], [("x", 0.9)]])
    weights = pd.DataFrame({"items": ["x", "y"], "weights": [1.0, 1.0]})
    second = wufim()(other, weights, 1, 1)
    assert roundValues(mine(second).getPatterns(), 2) == {frozenset("x"): 2.7, frozenset("y"): 1.8,
                                                         frozenset("xy"): 1.62}
    assert roundValues(mine(obj).getPatterns(), 2) == UNCERTAIN_AT_2


def test_bug23_wufim_weights_are_floats_and_expsup_rechecked(tmp_path, server):
    writeUncertain(UNCERTAIN, tmp_path / "db.txt", False)
    (tmp_path / "w.txt").write_text("a\t0.5\nb\t0.8\nc\t0.6\n")
    # from a URL, the weights were truncated to int (0), so that nothing reached expWSup
    got = roundValues(mine(wufim()(server + "db.txt", server + "w.txt", "2", 1)).getPatterns(), 2)
    assert got == UNCERTAIN_AT_2
    # high weights: bc and ac reach expWSup but not expSup = 2
    weights = pd.DataFrame({"items": ["a", "b", "c"], "weights": [5.0, 5.0, 5.0]})
    got = roundValues(mine(wufim()(uncertainFrame(UNCERTAIN), weights, 2, 1)).getPatterns(), 2)
    assert got == UNCERTAIN_AT_2


def test_bug23_wufim_not_anti_monotone_weight():
    # a has a small weight, so that its own weighted expected support fails expWSup, but ab reaches it
    db = [[("a", 1.0), ("b", 1.0)]] * 4 + [[("a", 1.0)]]
    weights = pd.DataFrame({"items": ["a", "b"], "weights": [0.1, 1.0]})
    got = roundValues(mine(wufim()(uncertainFrame(db), weights, 1, 2)).getPatterns(), 2)
    assert got == {frozenset("b"): 4.0, frozenset("ab"): 4.0}


def test_bug23_wufim_equal_brute_force():
    rng = random.Random(12)
    for trial in range(60):
        db = randomUncertain(rng)
        weights = {i: rng.choice([0.1, 0.3, 0.5, 0.8, 1.0, 2.0]) for i in "abcdef"}
        expSup, expWSup = [(1, 1), (0.1, 0.2), ("0.2", "1")][trial % 3]
        absolute = lambda v: Fraction(v) * (len(db) if "." in str(v) else 1)
        exact = bruteExpectedSupports(db)
        weight = lambda c: sum(Fraction(weights[i]).limit_denominator(100) for i in c) / len(c)
        near = lambda v, t: abs(v - t) < Fraction(1, 10 ** 6)
        if any(near(v, absolute(expSup)) or near(v * weight(c), absolute(expWSup)) for c, v in exact.items()):
            continue
        expected = {c: round(float(v), 6) for c, v in exact.items()
                    if v >= absolute(expSup) and v * weight(c) >= absolute(expWSup)}
        frame = pd.DataFrame({"items": list(weights), "weights": list(weights.values())})
        assert roundValues(mine(wufim()(uncertainFrame(db), frame, expSup, expWSup)).getPatterns()) == expected


def test_bug23_wufim_terminal_program(tmp_path):
    writeUncertain(UNCERTAIN, tmp_path / "db.txt", False)
    (tmp_path / "w.txt").write_text("a\t0.5\nb\t0.8\nc\t0.6\n")
    name = "PAMI.weightedUncertainFrequentPattern.basic.WUFIM"
    done = runModule(name, tmp_path / "db.txt", tmp_path / "out.txt", tmp_path / "w.txt", 2, 0.25)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("successfully") == 1 and "Patterns: 4" in done.stdout
    assert runModule(name, tmp_path / "db.txt", cwd=tmp_path).returncode == 1


# ---------------------------------------------------------------------------------------------------------------
# sequentialPattern and multipleMinimumSupportBasedSequentialPattern
# ---------------------------------------------------------------------------------------------------------------

SEQUENCES = [[["a", "b"], ["c"], ["d"]], [["a"], ["c"], ["d"]], [["a", "b"], ["c"]], [["b"], ["c"], ["d"]]]
SEQ_MINERS = ["SPADE", "SPADEPlus", "bitSPADE", "GSP", "SPAM", "PrefixSpanPlus", "PrefixSpan"]


def seqClass(name):
    return getattr(importlib.import_module("PAMI.sequentialPattern.basic." + name), name)


def writeSequences(db, path, end=""):
    path.write_text("".join(" -1 ".join(" ".join(e) for e in s) + " -1" + end + "\n" for s in db))
    return str(path)


def seqKey(key):
    """Turn a key of a sequential miner into a tuple of itemsets."""
    import ast
    if isinstance(key, tuple):
        tokens = list(key)
    elif key[:1] in "([":
        tokens = list(ast.literal_eval(key))
    else:
        # SPAM joins the tokens with sep
        tokens = key.replace(",", "\t").split("\t")
    itemsets, current = [], []
    for token in [str(t) for t in tokens]:
        if token in ("-1", ":", "-2"):
            if current:
                itemsets.append(tuple(sorted(current)))
            current = []
        else:
            current.append(token)
    if current:
        itemsets.append(tuple(sorted(current)))
    return tuple(itemsets)


def seqContains(sequence, pattern, maxGap=None):
    def rec(k, start, previous):
        if k == len(pattern):
            return True
        for j in range(start, len(sequence)):
            if previous is not None and maxGap is not None and j - previous > maxGap:
                break
            if set(pattern[k]) <= set(sequence[j]) and rec(k + 1, j + 1, j):
                return True
        return False
    return rec(0, 0, None)


def seqBrute(db, minSup, maxlen=None, maxGap=None):
    items = sorted({i for s in db for e in s for i in e})
    result, frontier = {}, [()]
    while frontier:
        nextFrontier = []
        for p in frontier:
            extensions = [p + ((i,),) for i in items]
            if p:
                extensions += [p[:-1] + (p[-1] + (i,),) for i in items if i > p[-1][-1]]
            for q in extensions:
                if q in result or (maxlen is not None and len(q) > maxlen):
                    continue
                support = sum(seqContains(s, q, maxGap) for s in db)
                if support >= minSup:
                    result[q] = support
                    nextFrontier.append(q)
        frontier = nextFrontier
    return result


def seqPatterns(obj):
    return {seqKey(k): v for k, v in obj.getPatterns().items()}


def test_bug24_prefixspan_uses_sepseq(tmp_path):
    path = writeSequences(SEQUENCES, tmp_path / "seq.txt")
    patterns = seqPatterns(mine(seqClass("PrefixSpan")(path, 2)))
    assert patterns == seqBrute(SEQUENCES, 2)
    # files of earlier versions, with ':' between the itemsets, are still read
    (tmp_path / "colon.txt").write_text("a b:c:d\na:c:d\na b:c\nb:c:d\n")
    assert seqPatterns(mine(seqClass("PrefixSpan")(str(tmp_path / "colon.txt"), 2))) == seqBrute(SEQUENCES, 2)


def test_bug24_sep_splits_items(tmp_path):
    (tmp_path / "comma.txt").write_text("".join(",-1,".join(",".join(e) for e in s) + "\n" for s in SEQUENCES))
    for name in SEQ_MINERS:
        assert seqPatterns(mine(seqClass(name)(str(tmp_path / "comma.txt"), 2, sep=","))) == seqBrute(SEQUENCES, 2), name


def test_bug24_prefixspan_complete_on_random_databases(tmp_path):
    rng = random.Random(3)
    for trial in range(25):
        db = [[sorted(rng.sample("abcde", rng.randint(1, 3))) for _ in range(rng.randint(1, 4))]
              for _ in range(rng.randint(3, 7))]
        path = writeSequences(db, tmp_path / ("r%d.txt" % trial))
        for name in ("PrefixSpan", "PrefixSpanPlus"):
            assert seqPatterns(mine(seqClass(name)(path, 2))) == seqBrute(db, 2), (name, db)


def test_bug25_bitspade_order_of_itemsets(tmp_path):
    path = writeSequences(SEQUENCES, tmp_path / "seq.txt")
    patterns = mine(seqClass("bitSPADE")(path, 2)).getPatterns()
    assert "('a', '-1', 'c', '-1')" in patterns and "('c', '-1', 'a', '-1')" not in patterns
    assert seqPatterns(mine(seqClass("bitSPADE")(path, 2))) == seqBrute(SEQUENCES, 2)


def test_bug26_maxgap_and_maxlen(tmp_path):
    path = writeSequences(SEQUENCES, tmp_path / "seq.txt")
    for name in ("SPADEPlus", "PrefixSpanPlus"):
        for maxlen, maxGap in [(1, float("inf")), (2, 1), (float("inf"), 1), (3, 2)]:
            got = seqPatterns(mine(seqClass(name)(path, 2, maxLength=maxlen, maxGap=maxGap)))
            expected = seqBrute(SEQUENCES, 2, None if maxlen == float("inf") else maxlen,
                                None if maxGap == float("inf") else maxGap)
            assert got == expected, (name, maxlen, maxGap)
    # a gap of 1 between b and the last itemset, although a and the last itemset are 3 itemsets apart
    db = [[["a"], ["b"], ["c"], ["d"]], [["a"], ["e"], ["b"], ["d"]]]
    path = writeSequences(db, tmp_path / "gap.txt")
    for name in ("SPADEPlus", "PrefixSpanPlus"):
        assert seqPatterns(mine(seqClass(name)(path, 2, maxGap=2))) == seqBrute(db, 2, None, 2), name


def test_bug27_messages(tmp_path):
    path = writeSequences(SEQUENCES, tmp_path / "seq.txt")
    for name in SEQ_MINERS:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            seqClass(name)(path, 2).mine()
        lines = out.getvalue().splitlines()
        assert len(lines) == 1, (name, lines)
        expected = {"PrefixSpan": "prefixSpan"}.get(name, name)
        assert "using %s algorithm" % expected in lines[0], (name, lines)


def test_bug27_second_run_same_result(tmp_path):
    path = writeSequences(SEQUENCES, tmp_path / "seq.txt")
    for name in SEQ_MINERS:
        obj = mine(seqClass(name)(path, "0.5"))
        first = dict(obj.getPatterns())
        assert first == mine(obj).getPatterns(), name
        assert seqPatterns(obj) == seqBrute(SEQUENCES, 2), name


def test_bug29_dataframe_and_url(tmp_path, server):
    frame = pd.DataFrame({"Transactions": [" -1 ".join(" ".join(e) for e in s) for s in SEQUENCES]})
    rows = pd.DataFrame({"tid": [i for i, s in enumerate(SEQUENCES) for _ in s],
                         "Transactions": [e for s in SEQUENCES for e in s]})
    writeSequences(SEQUENCES, tmp_path / "seq.txt")
    for name in SEQ_MINERS:
        for source in (frame, rows, server + "seq.txt"):
            assert seqPatterns(mine(seqClass(name)(source, 2))) == seqBrute(SEQUENCES, 2), (name, type(source))


def test_bug36_end_marker_ignored(tmp_path):
    path = writeSequences(SEQUENCES, tmp_path / "seq.txt", end=" -2")
    for name in SEQ_MINERS:
        patterns = seqPatterns(mine(seqClass(name)(path, 2)))
        assert patterns == seqBrute(SEQUENCES, 2), name


def test_bug37_terminal_programs(tmp_path):
    path = writeSequences(SEQUENCES, tmp_path / "seq.txt")
    result = runModule("PAMI.sequentialPattern.basic.SPADEPlus", path, tmp_path / "o.txt", 2, " ", 2, 1)
    assert result.returncode == 0, result.stderr
    assert "Total number of Frequent Patterns: 9" in result.stdout
    result = runModule("PAMI.sequentialPattern.basic.PrefixSpanPlus", path, tmp_path / "o.txt", 2, " ", 2, 1)
    assert result.returncode == 0 and "Total number of Frequent Patterns: 9" in result.stdout, result.stderr
    result = runModule("PAMI.sequentialPattern.basic.SPADEPlus", path)
    assert result.returncode == 1 and "Usage" in result.stdout


def mmsbClass():
    from PAMI.multipleMinimumSupportBasedSequentialPattern.basic.MMSBPrefixSpan import MMSBprefixSpan
    return MMSBprefixSpan


def mmsbBrute(db, minSup, X, maxlen=None, maxGap=None):
    full = seqBrute(db, minSup, maxlen, maxGap)
    supports = {i: sum(any(i in e for e in s) for s in db) for i in {i for s in db for e in s for i in e}}
    mis = {i: max(minSup, s * X if isinstance(X, float) else s - X) for i, s in supports.items()}
    return {p: v for p, v in full.items() if v >= min(mis[i] for e in p for i in e)}


def test_bug31_mmsb_has_mine_and_terminal(tmp_path):
    path = writeSequences(SEQUENCES, tmp_path / "seq.txt", end=" -2")
    obj = mine(mmsbClass()(path, 2, 1))
    assert seqPatterns(obj) == seqBrute(SEQUENCES, 2)
    result = runModule("PAMI.multipleMinimumSupportBasedSequentialPattern.basic.MMSBPrefixSpan", path,
                       tmp_path / "o.txt", 2, 0, " ")
    assert result.returncode == 0, result.stderr
    assert "Total number of Frequent Patterns: 7" in result.stdout
    assert runModule("PAMI.multipleMinimumSupportBasedSequentialPattern.basic.MMSBPrefixSpan", path).returncode == 1


def test_bug32_mmsb_no_debug_output(tmp_path):
    path = writeSequences(SEQUENCES, tmp_path / "seq.txt")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        mmsbClass()(path, 2, 0).mine()
    assert out.getvalue().splitlines() == ["Sequential patterns were generated successfully using MMSBprefixSpan algorithm"]


def test_bug33_mmsb_against_brute_force(tmp_path):
    rng = random.Random(5)
    for trial in range(25):
        db = [[sorted(rng.sample("abcd", rng.randint(1, 3))) for _ in range(rng.randint(1, 4))]
              for _ in range(rng.randint(3, 7))]
        X = [0, 1, 0.5][trial % 3]
        maxGap = [None, 1, 2][trial % 3]
        path = writeSequences(db, tmp_path / ("m%d.txt" % trial))
        obj = mine(mmsbClass()(path, "2", X, maxGap=float("inf") if maxGap is None else maxGap))
        assert seqPatterns(obj) == mmsbBrute(db, 2, X, None, maxGap), (db, X, maxGap)


# ---------------------------------------------------------------------------------------------------------------
# contiguousFrequentPattern
# ---------------------------------------------------------------------------------------------------------------

def positionMining(path, minSup, maxLength=20):
    from PAMI.contiguousFrequentPattern.basic.PositionMining import PositionMining
    return mine(PositionMining(minSup, str(path), maxLength))


def contiguousBrute(seqs, minsup, maxlength):
    counts = {}
    for s in seqs:
        for i in range(len(s)):
            for length in range(1, maxlength + 1):
                if i + length <= len(s):
                    counts[s[i:i + length]] = counts.get(s[i:i + length], 0) + 1
    return {k: v for k, v in counts.items() if v >= minsup}


def test_bug34_positionmining_self_join(tmp_path):
    (tmp_path / "d.csv").write_text("id,seq\n1,AAC\n2,AAG\n")
    assert positionMining(tmp_path / "d.csv", 2).getPatterns() == {"A": 4, "AA": 2}


def test_bug35_positionmining_alphabet_maxlength_brute(tmp_path):
    (tmp_path / "n.csv").write_text("id,seq\n1,ACN\n2,ACN\n")
    assert positionMining(tmp_path / "n.csv", 2).getPatterns() == {"A": 2, "C": 2, "N": 2, "AC": 2, "CN": 2, "ACN": 2}
    assert "ACN" in positionMining(tmp_path / "n.csv", 2, maxLength=3).getPatterns()
    rng = random.Random(2)
    for trial in range(30):
        seqs = ["".join(rng.choice("ACGT") for _ in range(rng.randint(1, 10))) for _ in range(rng.randint(1, 4))]
        path = tmp_path / ("p%d.csv" % trial)
        path.write_text("id,seq\n" + "".join("%d,%s\n" % (i, s) for i, s in enumerate(seqs)))
        minsup, maxlength = rng.randint(1, 3), rng.randint(1, 5)
        assert positionMining(path, minsup, maxlength).getPatterns() == contiguousBrute(seqs, minsup, maxlength)


# ---------------------------------------------------------------------------------------------------------------
# subgraphMining, uncertainGraphMining and graphTransactionalCoveragePattern
# ---------------------------------------------------------------------------------------------------------------

GRAPHS = ("t # 0\nv 0 1\nv 1 2\nv 2 3\ne 0 1 1\ne 1 2 2\nt # 1\nv 0 1\nv 1 2\ne 0 1 1\n"
          "t # 2\nv 0 1\nv 1 2\nv 2 3\ne 0 1 1\ne 0 2 2\n")
LABELLED = "t # 0\nv 0 x\nv 1 0\ne 0 1 p\nt # 1\nv 0 x\nv 1 0\ne 0 1 p\nt # 2\nv 0 0\nv 1 0\ne 0 1 0\n"


def gspan(path, minSup):
    from PAMI.subgraphMining.basic.gspan import GSpan
    return GSpan(str(path), minSup)


def test_bug38_gspan_int_minsup_and_second_run(tmp_path):
    (tmp_path / "g.txt").write_text(GRAPHS)
    for minSup in (2, 0.6, "2", "0.6"):
        obj = mine(gspan(tmp_path / "g.txt", minSup))
        assert len(obj._frequentSubgraphs) == 4, minSup
        assert len(mine(obj)._frequentSubgraphs) == 4, minSup
    assert len(mine(gspan(tmp_path / "g.txt", 3))._frequentSubgraphs) == 3


def test_bug39_gspan_labels_in_text_output(tmp_path):
    (tmp_path / "l.txt").write_text(LABELLED)
    obj = mine(gspan(tmp_path / "l.txt", 2))
    text = obj.getFrequentSubgraphs()
    # 'x' and '0' are different labels; the edge x -(p)- 0 occurs in two graphs
    assert text.split("\n") == ["t # 0 * 2", "v 0 x", "t # 1 * 3", "v 0 0", "t # 2 * 2", "v 0 0", "v 1 x",
                                "e 0 1 p"]
    obj.save(str(tmp_path / "o.txt"))
    blocks = (tmp_path / "o.txt").read_text().split("\n\n")
    assert blocks[-1] == "" and all(block.startswith("t # ") for block in blocks[:-1])
    result = runModule("PAMI.subgraphMining.basic.gspan", tmp_path / "l.txt", tmp_path / "o2.txt", 2)
    assert result.returncode == 0 and "Total number of Frequent Subgraphs: 3" in result.stdout, result.stderr


def test_bug40_tkg_edge_labels(tmp_path):
    from PAMI.subgraphMining.topK.tkg import TKG
    (tmp_path / "l.txt").write_text(LABELLED)
    obj = mine(TKG(str(tmp_path / "l.txt"), 3))
    assert "e 0 1 p" in obj.getKSubgraphs()
    assert sorted(s.support for s in obj.getSubgraphsList()) == [2, 2, 3]


def test_bug41_tkg_one_blank_line(tmp_path):
    from PAMI.subgraphMining.topK.tkg import TKG
    (tmp_path / "g.txt").write_text(GRAPHS)
    obj = mine(TKG(str(tmp_path / "g.txt"), 4))
    obj.save(str(tmp_path / "o.txt"))
    text = (tmp_path / "o.txt").read_text()
    assert "\n\n\n" not in text and text.endswith("\n\n")
    assert text == obj.getKSubgraphs() + "\n\n"


def test_bug42_muse_no_breakpoint_and_reset(tmp_path):
    import inspect
    from PAMI.uncertainGraphMining.muse import muse
    assert "breakpoint()" not in inspect.getsource(muse)
    (tmp_path / "u.txt").write_text("t # 0\nv 0 1\nv 1 2\ne 0 1 1 0.9\nt # 1\nv 0 1\nv 1 2\ne 0 1 1 0.8\n")
    obj = muse.Muse(str(tmp_path / "u.txt"))
    assert len(obj.mine(0.3, 0.1, 0.05)) > 0
    # the patterns of the first call are not kept by a call that finds none
    assert obj.mine(1.0, 0.1, 0.05) == set() == muse.Muse(str(tmp_path / "u.txt")).mine(1.0, 0.1, 0.05)


def test_bug44_muse_terminal_program(tmp_path):
    result = runModule("PAMI.uncertainGraphMining.muse.muse")
    assert result.returncode == 1 and "Usage" in result.stdout
    (tmp_path / "u.txt").write_text("t # 0\nv 0 1\nv 1 2\ne 0 1 1 0.9\n")
    result = runModule("PAMI.uncertainGraphMining.muse.muse", tmp_path / "u.txt", tmp_path / "o.txt", 0.3, 0.1, 0.05)
    assert result.returncode == 0, result.stderr


def gtcp(path, **kwargs):
    from PAMI.graphTransactionalCoveragePattern.basic.GTCP import GTCP
    return GTCP(str(path), **kwargs)


def test_bug45_gtcp_constructor_does_not_mine(tmp_path):
    pytest.importorskip("bitarray")
    (tmp_path / "g.txt").write_text(GRAPHS)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        obj = gtcp(tmp_path / "g.txt", minSup=0.3, minGTC=0.4, minGTPC=1.0, maxOR=0.5)
    assert out.getvalue() == "" and obj._sf == []
    assert mine(obj).getPatterns() == [([0, 2], 1.0)]


def test_bug46_gtcp_labels_need_not_be_integers(tmp_path):
    pytest.importorskip("bitarray")
    (tmp_path / "l.txt").write_text(LABELLED)
    obj = mine(gtcp(tmp_path / "l.txt", minSup=2, minGTC=0.1, minGTPC=1.0, maxOR=0.5))
    assert obj.getPatterns() == [([0], 1.0), ([1], 1.0)]


def test_bug47_gtcp_second_run(tmp_path):
    pytest.importorskip("bitarray")
    (tmp_path / "g.txt").write_text(GRAPHS)
    obj = mine(gtcp(tmp_path / "g.txt", minSup=0.3, minGTC=0.4, minGTPC=1.0, maxOR=0.5))
    assert mine(obj).getPatterns() == [([0, 2], 1.0)]


# ---------------------------------------------------------------------------------------------------------------
# uncertain readers: item names with parentheses and items of probability 0
# ---------------------------------------------------------------------------------------------------------------

STATIONS = [[("Point(139.75 35.79)", p), ("Point(139.38 36.22)", q)] + extra
            for p, q, extra in [(0.9, 0.8, [("c", 0.6)]), (0.8, 0.9, []), (0.7, 0.9, [("c", 0.8)]),
                                (0.6, 0.5, [("c", 0.9)]), (0.9, 0.1, [])]]


def tabSets(patterns):
    """Patterns keyed by tab-separated items (item names may contain spaces)."""
    return {frozenset(k.strip().split("\t")): round(v, 6) for k, v in patterns.items()}


@pytest.mark.parametrize("module", sorted(UFP))
def test_bug48_uncertain_item_names_with_parentheses(module, tmp_path):
    # Point(139.75 35.79)(0.9) was split at its first "(" and could not be read in the item(probability) format
    path = tmp_path / "db.txt"
    writeUncertain(STATIONS, path, module in BRACKET)
    got = tabSets(mine(ufpClass(module)(str(path), 2)).getPatterns())
    want = {c: round(float(v), 6) for c, v in bruteExpectedSupports(STATIONS).items() if v >= 2}
    assert got == want


def test_bug48_tufp_item_names_with_parentheses(tmp_path):
    path = tmp_path / "db.txt"
    writeUncertain(STATIONS, path, True)
    got = mine(ufpClass("TUFP")(str(path), 3)).getPatterns()
    top, _ = bruteTopK(STATIONS, 3)
    assert sorted((round(v, 6) for v in got.values()), reverse=True) == [round(float(v), 6) for v, _ in top]
    assert "Point(139.75 35.79)\tPoint(139.38 36.22)" in got or "Point(139.38 36.22)\tPoint(139.75 35.79)" in got


ZERO = [[("a", 0.9), ("b", 0.8), ("c", 0)], [("a", 0.8), ("b", 0)], [("a", 0.7), ("b", 0.9), ("c", 0.8)],
        [("a", 0), ("b", 0)], [("a", 0.9), ("b", 0.6), ("c", 0.5)]]


@pytest.mark.parametrize("module", sorted(UFP) + ["TUFP"])
@pytest.mark.parametrize("dataFrame", [False, True])
def test_bug49_uncertain_probability_zero(module, dataFrame, tmp_path):
    # an item of probability 0 does not occur; TubeS divided by 0 when it met one
    path = tmp_path / "db.txt"
    writeUncertain(ZERO, path, module in BRACKET)
    source = uncertainFrame(ZERO) if dataFrame and module not in BRACKET else str(path)
    occurring = [[(i, p) for i, p in t if p > 0] for t in ZERO]
    exact = {c: round(float(v), 6) for c, v in bruteExpectedSupports(occurring).items()}
    if module == "TUFP":
        got = mine(ufpClass(module)(source, 4)).getPatterns()
        assert sorted((round(v, 6) for v in got.values()), reverse=True) == sorted(exact.values(), reverse=True)[:4]
        return
    # 0.4 of the 5 transactions is 2: the transaction whose items all have probability 0 still counts
    got = tabSets(mine(ufpClass(module)(source, 0.4)).getPatterns())
    assert got == {c: v for c, v in exact.items() if v >= 2}


@pytest.mark.parametrize("module", sorted(UFP))
def test_bug49_tubes_last_item_of_probability_zero(module, tmp_path):
    # the smallest database found on which TubeS raised ZeroDivisionError
    db = [[("c", 1.0)], [("a", 1.0)], [("a", 1.0), ("b", 1.0), ("c", 0)]]
    path = tmp_path / "db.txt"
    writeUncertain(db, path, module in BRACKET)
    got = tabSets(mine(ufpClass(module)(str(path), 1)).getPatterns())
    assert got == {frozenset("a"): 2.0, frozenset("b"): 1.0, frozenset("c"): 1.0, frozenset("ab"): 1.0}


@pytest.mark.parametrize("name", UPFP)
@pytest.mark.parametrize("dataFrame", [False, True])
def test_bug50_upfp_probability_zero_is_no_occurrence(name, dataFrame, tmp_path):
    # b has probability 0 at timestamp 3, so its occurrences are 1, 5 and 6 and its periodicity is 4, not 2
    db = [(1, [("a", 0.9), ("b", 0.8)]), (2, [("a", 0.8)]), (3, [("a", 0.7), ("b", 0)]), (4, [("a", 0.9)]),
          (5, [("a", 0.6), ("b", 0.9)]), (6, [("b", 0.7)])]
    path = tmp_path / "temporal.txt"
    writeTemporal(db, path)
    source = temporalFrame(db) if dataFrame else str(path)
    got = periodicValues(mine(upfpClass(name)(source, 1, 4)).getPatterns())
    assert got[frozenset("b")] == (2.4, 4)
    assert frozenset("b") not in periodicValues(mine(upfpClass(name)(source, 1, 3)).getPatterns())
