"""Regression tests for the known bugs of the temporal group of PAMI families.

Each test is named after the bug it covers; the numbers refer to the bug list of the temporal group
(partialPeriodicFrequentPattern, localPeriodicPattern, recurringPattern, stablePeriodicFrequentPattern,
periodicCorrelatedPattern, partialPeriodicPatternInMultipleTimeSeries and weightedFrequentRegularPattern).
"""

import contextlib
import importlib
import io
import itertools
import random
import subprocess
import sys
import types

import numpy as np
import pandas as pd
import pytest

DB = pd.DataFrame({"TS": [1, 2, 3, 5, 6], "Transactions": [
    ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
WEIGHTS = pd.DataFrame({"items": ["bread", "milk", "butter", "jam"], "weight": [0.6, 0.8, 0.9, 0.5]})
LINES = "1\tbread\tmilk\n2\tbread\tbutter\tmilk\n3\tbread\tbutter\n5\tbread\tmilk\tjam\n6\tbread\tbutter\tmilk\n"


def quiet(function, *args, **kwargs):
    """Call a function without its console output and return its result."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def mine(obj):
    quiet(obj.mine)
    return obj


def cli(module, *args, cwd=None):
    """Run ``python -m module args`` and return the completed process."""
    return subprocess.run([sys.executable, "-m", module, *map(str, args)], capture_output=True, text=True,
                          cwd=cwd, timeout=60)


def ppfBrute(rows, minSup, maxPer, minPR):
    """Partial periodic-frequent patterns by enumeration (an item counts once per transaction)."""
    rows = [(ts, set(items)) for ts, items in rows]
    last = max(ts for ts, _ in rows)
    items = sorted({i for _, t in rows for i in t})
    out = {}
    for k in range(1, len(items) + 1):
        for c in itertools.combinations(items, k):
            ts = sorted(s for s, t in rows if set(c) <= t)
            if not ts or len(ts) < minSup:
                continue
            a = [0] + ts + [last]
            ratio = sum(1 for x, y in zip(a, a[1:]) if y - x <= maxPer) / (len(ts) + 1)
            if ratio >= minPR:
                out[frozenset(c)] = (len(ts), round(ratio, 9))
    return out


# ------------------------------------------------------------------------------- partialPeriodicFrequentPattern

def test_bug01_GPFgrowth_counts_a_repeated_item_once(tmp_path):
    from PAMI.partialPeriodicFrequentPattern.basic.GPFgrowth import GPFgrowth
    f = tmp_path / "db.txt"
    f.write_text("1\ta\ta\tb\n2\ta\tb\n3\tb\n")
    patterns = mine(GPFgrowth(str(f), 1, 1, 0.1)).getPatterns()
    assert patterns["a"][0] == 2
    assert "a\ta" not in patterns and not any(len(k.split("\t")) != len(set(k.split("\t"))) for k in patterns)
    random.seed(3)
    for trial in range(30):
        ts = sorted(random.choices(range(1, 15), k=random.randint(3, 9)))
        rows = [(s, random.choices("abcd", k=random.randint(1, 4))) for s in ts]
        f.write_text("".join("\t".join([str(s)] + t) + "\n" for s, t in rows))
        minSup, maxPer, minPR = random.randint(1, 3), random.randint(1, 4), random.choice([0.3, 0.6])
        got = {frozenset(k.split("\t")): (v[0], round(v[1], 9))
               for k, v in mine(GPFgrowth(str(f), minSup, maxPer, minPR)).getPatterns().items()}
        assert got == ppfBrute(rows, minSup, maxPer, minPR)


class _FakeArray(np.ndarray):
    def get(self):
        return np.asarray(self)


class _FakeCount(int):
    def get(self):
        return int(self)


def _fakeCupy():
    """A CPU stand-in for cupy that emulates the supportAndPeriod kernel of cuGPPMiner line by line."""
    w = lambda x: np.asarray(x).view(_FakeArray)
    cp = types.ModuleType("cupy")
    cp.uint32 = np.uint32
    cp.array = lambda x, dtype=None: w(np.array(x, dtype=dtype))
    cp.sort = lambda x: w(np.sort(x))
    cp.diff = lambda x: w(np.diff(x))
    cp.zeros = lambda n, dtype=None: w(np.zeros(n, dtype=dtype))
    cp.reshape = lambda x, s: w(np.reshape(x, s))
    cp.asnumpy = np.asarray
    cp.count_nonzero = lambda x: _FakeCount(np.count_nonzero(x))

    class RawKernel:
        def __init__(self, code, name):
            self.code = code

        def __call__(self, grid, block, args):
            bits, size, keys, nKeys, keySize, period, support, maxPer, maxTS = args
            for a in (size, nKeys, keySize, maxPer, maxTS):
                assert isinstance(a, np.uint32), "the scalar parameters of the kernel are uint32_t"
            assert "if (traversed > 0)" in self.code, "the first period must start at timestamp 0"
            bits = np.asarray(bits).reshape(-1)
            for tid in range(int(nKeys)):
                count = traversed = 0
                for i in range(int(size)):
                    word = 0xFFFFFFFF
                    for j in range(tid * int(keySize), (tid + 1) * int(keySize)):
                        word &= int(bits[int(keys[j]) * int(size) + i])
                    for j in range(32):
                        if traversed > 0:
                            count += 1
                        traversed += 1
                        if (word >> (31 - j)) & 1:
                            support[tid] += 1
                            period[tid] += count <= int(maxPer)
                            count = 0
                        if traversed == int(maxTS) + 1:
                            period[tid] += count <= int(maxPer)
                            break
                    else:
                        continue
                    break

    cp.RawKernel = RawKernel
    return cp


@pytest.fixture
def cuGPPMiner(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", _fakeCupy())
    monkeypatch.delitem(sys.modules, "PAMI.partialPeriodicFrequentPattern.cuda.cuGPPMiner", raising=False)
    module = importlib.import_module("PAMI.partialPeriodicFrequentPattern.cuda.cuGPPMiner")
    yield module.cuGPPMiner
    sys.modules.pop("PAMI.partialPeriodicFrequentPattern.cuda.cuGPPMiner", None)


def test_bug02_to_06_cuGPPMiner_mine_thresholds_frame_and_outputs(cuGPPMiner, tmp_path):
    # bug 2: mine() exists (Mine is kept), bug 3: float thresholds, bug 4: a data frame with TS
    miner = cuGPPMiner(DB, 0.6, 0.4, 0.75)
    mine(miner)
    expected = {frozenset(["bread"]): (5, 1.0), frozenset(["milk"]): (4, 0.8), frozenset(["butter"]): (3, 0.75),
                frozenset(["bread", "milk"]): (4, 0.8), frozenset(["bread", "butter"]): (3, 0.75)}
    got = {frozenset(k.split("\t")): (v[0], v[1]) for k, v in miner.getPatterns().items()}
    assert got == expected
    first = dict(miner.getPatterns())
    quiet(miner.Mine)
    assert miner.getPatterns() == first
    # bug 6: outputs keep the items whole, the ratio column is named for it, memory and supports are plain values
    frame = miner.getPatternsAsDataFrame()
    assert list(frame.columns) == ["Patterns", "Support", "Periodic Ratio"]
    assert set(frame["Patterns"]) == set(miner.getPatterns())
    assert all(type(v[0]) is int for v in miner.getPatterns().values())
    assert miner.getMemoryRSS() > 0 and miner.getMemoryUSS() > 0
    out = tmp_path / "out.txt"
    miner.save(str(out))
    assert "bread\tmilk:4:0.8" in out.read_text().splitlines()
    # bug 5: items and longer patterns count the first and the last period, and timestamps cross 32-bit words
    random.seed(9)
    for trial in range(40):
        ts = sorted(random.sample(range(0, 70), random.randint(3, 10)))
        rows = [(s, random.choices("abcd", k=random.randint(1, 4))) for s in ts]
        frame = pd.DataFrame({"TS": [s for s, _ in rows], "Transactions": [t for _, t in rows]})
        minSup, maxPer, minPR = random.randint(1, 3), random.randint(1, 15), random.choice([0.3, 0.6])
        got = {frozenset(k.split("\t")): (v[0], round(v[1], 9))
               for k, v in mine(cuGPPMiner(frame, minSup, maxPer, minPR)).getPatterns().items()}
        assert got == ppfBrute(rows, minSup, maxPer, minPR)


@pytest.mark.parametrize("module", ["GPFgrowth", "PPF_DFS", "GPPF_DFS"])
def test_bug08_partial_periodic_command_line_message(tmp_path, module):
    (tmp_path / "db.txt").write_text(LINES)
    run = cli("PAMI.partialPeriodicFrequentPattern.basic." + module, "db.txt", "out.txt", 3, 2, 0.75, cwd=tmp_path)
    assert run.returncode == 0, run.stderr
    assert "Total number of Partial Periodic Frequent Patterns: 5" in run.stdout
    assert (tmp_path / "out.txt").exists()
    run = cli("PAMI.partialPeriodicFrequentPattern.basic." + module, "db.txt", cwd=tmp_path)
    assert run.returncode == 1 and run.stdout.startswith("Usage:")


# ------------------------------------------------------------------------------------------ localPeriodicPattern

@pytest.mark.parametrize("module", ["LPPGrowth", "LPPMBreadth", "LPPMDepth"])
def test_bug10_local_periodic_command_line_saves_and_takes_a_separator(tmp_path, module):
    (tmp_path / "db.txt").write_text(LINES.replace("\t", ","))
    run = cli("PAMI.localPeriodicPattern.basic." + module, "db.txt", "out.txt", 2, 1, 3, ",", cwd=tmp_path)
    assert run.returncode == 0, run.stderr
    assert "Total number of Local Periodic Patterns: 5" in run.stdout
    assert len((tmp_path / "out.txt").read_text().splitlines()) == 5
    (tmp_path / "db.txt").write_text(LINES)
    run = cli("PAMI.localPeriodicPattern.basic." + module, "db.txt", "out2.txt", 2, 1, 3, cwd=tmp_path)
    assert run.returncode == 0 and (tmp_path / "out2.txt").exists()
    run = cli("PAMI.localPeriodicPattern.basic." + module, "db.txt", 2, 1, 3, cwd=tmp_path)
    assert run.returncode == 1 and run.stdout.startswith("Usage:")


# ---------------------------------------------------------------------------------------------- recurringPattern

def test_bug11_RPGrowth_save_and_frame_keep_items_whole(tmp_path):
    from PAMI.recurringPattern.basic.RPGrowth import RPGrowth
    miner = mine(RPGrowth(DB, 1, 2, 2))
    frame = miner.getPatternsAsDataFrame()
    assert sorted(frame["Patterns"]) == ["bread", "milk", "milk\tbread"]
    out = tmp_path / "out.txt"
    miner.save(str(out))
    lines = out.read_text().splitlines()
    assert any(line.startswith("milk\tbread:4:2:") for line in lines)
    assert all(not line.startswith("m\ti") for line in lines)


def test_bug12_RPGrowth_minRec_str_with_decimal_point_and_column_name(tmp_path):
    from PAMI.recurringPattern.basic.RPGrowth import RPGrowth
    assert mine(RPGrowth(DB, 1, 2, "2.0")).getPatterns() == mine(RPGrowth(DB, 1, 2, 2)).getPatterns()
    frame = mine(RPGrowth(DB, 1, 2, 2)).getPatternsAsDataFrame()
    assert list(frame.columns) == ["Patterns", "Support", "Recurrence", "intervals"]
    (tmp_path / "db.txt").write_text(LINES)
    run = cli("PAMI.recurringPattern.basic.RPGrowth", "db.txt", "out.txt", 1, 2, "2.0", cwd=tmp_path)
    assert run.returncode == 0, run.stderr
    assert "Total number of Recurring Patterns: 3" in run.stdout


# --------------------------------------------------------------------------------- stablePeriodicFrequentPattern

def _spp():
    from PAMI.stablePeriodicFrequentPattern.basic.SPPEclat import SPPEclat
    from PAMI.stablePeriodicFrequentPattern.basic.SPPGrowth import SPPGrowth
    from PAMI.stablePeriodicFrequentPattern.basic.SPPGrowthDump import SPPGrowth as SPPGrowthDump
    return {"SPPEclat": SPPEclat, "SPPGrowth": SPPGrowth, "SPPGrowthDump": SPPGrowthDump}


def test_bug14_stable_periodic_lability_column():
    from PAMI.stablePeriodicFrequentPattern.topK.TSPIN import TSPIN
    miners = [C(DB, 3, 2, 1) for C in _spp().values()] + [TSPIN(DB, 2, 1, 3)]
    for miner in miners:
        frame = mine(miner).getPatternsAsDataFrame()
        assert list(frame.columns) == ["Patterns", "Support", "Lability"]
        assert all(p == p.strip() for p in frame["Patterns"]), type(miner)
    frame = miners[1].getPatternsAsDataFrame().set_index("Patterns")
    assert frame.loc["butter", "Lability"] == 1 and frame.loc["bread", "Lability"] == 0


@pytest.mark.parametrize("name", ["SPPEclat", "SPPGrowth", "SPPGrowthDump"])
def test_bug15_stable_periodic_success_line_and_single_run(tmp_path, name):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        _spp()[name](DB, 3, 2, 1).mine()
    algorithm = "SPPEclat" if name == "SPPEclat" else "SPPGrowth"
    assert out.getvalue().strip() == ("Stable Periodic Frequent patterns were generated successfully using %s algorithm"
                                      % algorithm)
    (tmp_path / "db.txt").write_text(LINES)
    run = cli("PAMI.stablePeriodicFrequentPattern.basic." + name, "db.txt", "out.txt", 3, 2, 1, cwd=tmp_path)
    assert run.returncode == 0, run.stderr
    assert run.stdout.count("generated successfully") == 1


def test_bug16_SPPGrowthDump_thresholds_order_items_and_formats(tmp_path):
    SPPGrowthDump = _spp()["SPPGrowthDump"]
    miner = SPPGrowthDump(DB, 0.6, 2, 1)
    first = dict(mine(miner).getPatterns())
    second = dict(mine(miner).getPatterns())
    assert first == second and len(first) == 5
    reference = {frozenset(k.split()): tuple(v) for k, v in mine(_spp()["SPPGrowth"](DB, 3, 2, 1)).getPatterns().items()}
    shuffled = tmp_path / "db.txt"
    shuffled.write_text("6\tbread\tbutter\tmilk\tmilk\n1\tbread\tmilk\n3\tbread\tbutter\n2\tbread\tbutter\tmilk\n"
                        "5\tbread\tmilk\tjam\n")
    got = {frozenset(k.split()): tuple(v) for k, v in mine(SPPGrowthDump(str(shuffled), 3, 2, 1)).getPatterns().items()}
    assert got == reference
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        SPPGrowthDump(DB, 3, 2, 1).mine()
    assert out.getvalue().count("\n") == 1
    assert mine(SPPGrowthDump(DB, 10, 2, 1)).getPatterns() == {}
    miner.save(str(tmp_path / "out.json"), fileFormat="json")
    assert (tmp_path / "out.json").read_text().count("Lability") >= 1


def test_bug17_SPPGrowth_derives_from_the_family_abstract_class():
    from PAMI.stablePeriodicFrequentPattern.basic import abstract
    for name in ("SPPGrowth", "SPPGrowthDump"):
        assert issubclass(_spp()[name], abstract._stablePeriodicFrequentPatterns)


def test_bug18_TSPIN_float_k():
    from PAMI.stablePeriodicFrequentPattern.topK.TSPIN import TSPIN
    assert mine(TSPIN(DB, 2, 1, 0.6)).getPatterns() == mine(TSPIN(DB, 2, 1, 3)).getPatterns()
    assert len(mine(TSPIN(DB, 2, 1, "3")).getPatterns()) == 3


# -------------------------------------------------------------------------------- weightedFrequentRegularPattern

def test_bug19_WFRIMiner_frame_columns():
    from PAMI.weightedFrequentRegularPattern.basic.WFRIMiner import WFRIMiner
    frame = mine(WFRIMiner(DB, WEIGHTS, 0.5, 3)).getPatternsAsDataFrame()
    assert list(frame.columns) == ["Patterns", "Support", "Periodicity", "Weighted Support"]
    row = frame.set_index("Patterns").loc["milk bread"]
    assert (row["Support"], row["Periodicity"], round(row["Weighted Support"], 2)) == (4, 3, 2.8)


# ------------------------------------------------------------------------------------- terminal programs (all)

@pytest.mark.parametrize("module,args", [
    ("PAMI.stablePeriodicFrequentPattern.topK.TSPIN", (2, 1, 3)),
    ("PAMI.weightedFrequentRegularPattern.basic.WFRIMiner", ("w.txt", 2, 3)),
    ("PAMI.partialPeriodicFrequentPattern.basic._PPF_DFS", (3, 2, 0.75)),
])
def test_bug_terminal_programs_usage_and_no_developer_paths(tmp_path, module, args):
    (tmp_path / "db.txt").write_text(LINES)
    (tmp_path / "w.txt").write_text("bread\t0.6\nmilk\t0.8\nbutter\t0.9\njam\t0.5\n")
    run = cli(module, "db.txt", "out.txt", *args, cwd=tmp_path)
    assert run.returncode == 0, run.stderr
    assert (tmp_path / "out.txt").exists()
    run = cli(module, "db.txt", cwd=tmp_path)
    assert run.returncode == 1 and run.stdout.startswith("Usage:") and "/Users/" not in run.stdout + run.stderr
