"""Regression tests for the known bugs of the fuzzy families.

Each test is named after the bug that it guards against; the numbers refer to the bug list of the fuzzy group
(import errors, wrong results, threshold parsing, state between calls of mine(), terminal programs). The GPU
classes cannot run here, so that their tests replace cupy with a small CPU stand-in whose kernels compute what the
CUDA kernels of the classes compute; they check the Python logic of the classes, not the kernels on a GPU.
"""

import contextlib
import importlib
import importlib.util
import io
import itertools
import subprocess
import sys
import types
import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore", category=DeprecationWarning)

TRANSACTIONS = [["a.L", "a.M", "b.M", "b.H", "c.L"],
                ["a.L", "a.M", "b.M", "b.H", "c.L", "c.M"],
                ["a.L", "a.M", "c.L", "c.M"],
                ["b.M", "b.H", "c.L"],
                ["a.L", "a.M", "b.M", "c.L", "c.M"]]
DEGREES = [[0.8, 0.2, 0.6, 0.4, 1.0],
           [0.6, 0.4, 0.2, 0.8, 0.4, 0.6],
           [0.8, 0.2, 0.6, 0.4],
           [0.4, 0.6, 1.0],
           [0.4, 0.6, 1.0, 0.8, 0.2]]
TS = [1, 2, 3, 5, 6]
QUANTITATIVE = "a\tb\tc:2\t8\t1\n" "a\tb\tc:3\t10\t4\n" "a\tc:2\t3\n" "b\tc:9\t1\n" "a\tb\tc:4\t6\t2\n"


def _db():
    return pd.DataFrame({"Transactions": TRANSACTIONS, "fuzzyValues": DEGREES})


def _temporalDb():
    return pd.DataFrame({"TS": TS, "Transactions": TRANSACTIONS, "fuzzyValues": DEGREES})


def _neighbours(items=("a", "b", "c"), pairs=(("a", "b"), ("b", "c"))):
    nb = {i: [] for i in items}
    for x, y in pairs:
        nb[x].append(y)
        nb[y].append(x)
    return pd.DataFrame({"items": list(items), "Neighbours": [nb[i] for i in items]})


def _mine(obj):
    with contextlib.redirect_stdout(io.StringIO()):
        obj.mine()
    return obj


def _keys(patterns):
    """Patterns as frozensets of labels, whatever the key type of the miner."""
    out = {}
    for k, v in patterns.items():
        if isinstance(k, str):
            k = [x for x in k.split("\t") if x]
        elif k and isinstance(k[0], tuple):
            k = [".".join(pair) for pair in k]
        out[frozenset(k)] = v
    return out


def _support(v):
    return float(v[0]) if isinstance(v, (list, tuple)) else float(v)


def _base(label):
    return label.rsplit(".", 1)[0]


def _cls(module):
    return getattr(importlib.import_module(module), module.rsplit(".", 1)[1])


# --- CPU stand-in for cupy ------------------------------------------------------------------------------------------

class _FakeArray(np.ndarray):
    def get(self):
        return np.asarray(self)


def _wrap(a):
    return np.asarray(a).view(_FakeArray)


class _RawKernel:
    def __init__(self, code, name):
        self.name = name

    def __call__(self, grid, block, args):
        if self.name == "supportKernel":
            matrix, pa, pb, out, n = args[:5]
            m = np.asarray(matrix).reshape(-1, int(n))
            for p in range(len(pa)):
                out[p] = np.minimum(m[pa[p]], m[pb[p]]).sum()
        elif self.name == "intersectionKernel":
            matrix, pa, pb, out, n = args
            m = np.asarray(matrix).reshape(-1, int(n))
            for p in range(len(pa)):
                out[p] = np.minimum(m[pa[p]], m[pb[p]])
        elif self.name == "periodKernel":
            matrix, ts, out, n, rows, last = args
            m = np.asarray(matrix).reshape(-1, int(n))
            for r in range(int(rows)):
                prev, gap = 0.0, 0.0
                for t in range(int(n)):
                    if m[r, t] > 0:
                        gap, prev = max(gap, ts[t] - prev), ts[t]
                out[r] = max(gap, last - prev)
        else:
            raise NotImplementedError(self.name)


def _fakeCupy():
    cp = types.ModuleType("cupy")
    cp.float32, cp.float64, cp.uint32 = np.float32, np.float64, np.uint32
    cp.array = lambda a, dtype=None: _wrap(np.array(a, dtype=dtype))
    cp.asarray = cp.array
    cp.zeros = lambda s, dtype=float: _wrap(np.zeros(s, dtype=dtype))
    cp.empty = cp.zeros
    cp.stack = lambda seq: _wrap(np.stack([np.asarray(x) for x in seq]))
    cp.concatenate = lambda seq: _wrap(np.concatenate([np.asarray(x) for x in seq]))
    cp.minimum = lambda a, b: _wrap(np.minimum(a, b))
    device = type("Device", (), {"__init__": lambda self, *a: None, "use": lambda self: None})
    stream = types.SimpleNamespace(synchronize=lambda: None)
    cp.cuda = types.SimpleNamespace(Device=device, get_current_stream=lambda: stream)
    cp.RawKernel = _RawKernel
    return cp


@pytest.fixture
def gpu(monkeypatch):
    """Import GPU miners with the CPU stand-in for cupy; the modules are removed again afterwards."""
    monkeypatch.setitem(sys.modules, "cupy", _fakeCupy())
    before = set(sys.modules)
    yield _cls
    for name in set(sys.modules) - before:
        if ".cuda" in name:
            del sys.modules[name]


# --- 1, 2: import errors --------------------------------------------------------------------------------------------

def test_bug01_cuda_abstract_modules_exist(gpu):
    for family in ("fuzzyCorrelatedPattern", "fuzzyGeoreferencedFrequentPattern",
                   "fuzzyGeoreferencedPeriodicFrequentPattern"):
        assert importlib.util.find_spec(f"PAMI.{family}.cuda.abstract") is not None
    for module in ("PAMI.fuzzyCorrelatedPattern.cuda.cuFCPGrowth",
                   "PAMI.fuzzyGeoreferencedFrequentPattern.cuda.cuFFSPMiner",
                   "PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.cuda.cuFGPFPMiner"):
        assert gpu(module) is not None


def test_bug02_ffiminer_old_importable():
    module = importlib.import_module("PAMI.fuzzyFrequentPattern.basic.FFIMiner_old")
    assert hasattr(module, "FFIMiner")


# --- 3: first character used as the item ----------------------------------------------------------------------------

def test_bug03_gpu_geo_miners_use_whole_item_names(gpu, tmp_path):
    items = ("pt1", "pt2", "q3")
    nb = _neighbours(items, pairs=(("pt1", "pt2"),))
    rows = [["pt1.L", "pt2.L", "q3.L"], ["pt1.L", "pt2.L", "q3.L"], ["pt1.L", "q3.L"]]
    db = pd.DataFrame({"TS": [1, 2, 3], "Transactions": rows, "fuzzyValues": [[0.9] * len(r) for r in rows]})
    for module, args in (("PAMI.fuzzyGeoreferencedFrequentPattern.cuda.cuFFSPMiner", (1,)),
                         ("PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.cuda.cuFGPFPMiner", (1, 3))):
        miner = _mine(gpu(module)(db, nb, *args))
        patterns = _keys(miner.getPatterns())
        assert frozenset({"pt1.L", "pt2.L"}) in patterns
        assert frozenset({"pt1.L", "q3.L"}) not in patterns
        assert set(miner.getPatternsAsDataFrame()["Patterns"]) >= {"pt1.L", "pt1.L\tpt2.L"}
        miner.save(str(tmp_path / "out.txt"))
        assert "pt1.L\tpt2.L:" in (tmp_path / "out.txt").read_text()


# --- 4: periodicity of the GPU miners ---------------------------------------------------------------------------------

def test_bug04_gpu_periodicity_equals_cpu_definition(gpu):
    from PAMI.fuzzyPeriodicFrequentPattern.basic.FPFPMiner import FPFPMiner
    from PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner import FGPFPMiner
    cu = _mine(gpu("PAMI.fuzzyPeriodicFrequentPattern.cuda.cuFPFPMiner")(_temporalDb(), 1, 3))
    got = {k: (round(v[0], 4), v[1]) for k, v in _keys(cu.getPatterns()).items()}
    assert got[frozenset({"a.L"})] == (2.6, 3)
    assert frozenset({"a.L", "b.H"}) not in got     # occurs at 1 and 2 only: the period 2 -> 6 is 4
    cpu = _mine(FPFPMiner(_temporalDb(), 1, 3, numRegions=0))
    assert got == {k: (round(v[0], 4), v[1]) for k, v in _keys(cpu.getPatterns()).items()}
    cu = _mine(gpu("PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.cuda.cuFGPFPMiner")(_temporalDb(), _neighbours(),
                                                                                       1, 3))
    cpu = _mine(FGPFPMiner(_temporalDb(), _neighbours(), 1, 3, numRegions=0))
    assert {k: round(v, 4) for k, v in _keys(cu.getPatterns()).items()} == \
        {k: round(float(v), 4) for k, v in _keys(cpu.getPatterns()).items()}


# --- 5, 6: FCPGrowth ratio --------------------------------------------------------------------------------------------

def test_bug05_fcpgrowth_ratio_uses_only_the_pattern(tmp_path):
    from PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth import FCPGrowth
    path = tmp_path / "q.txt"
    path.write_text(QUANTITATIVE)
    ratios = {k: round(v[1], 4) for k, v in _keys(_mine(FCPGrowth(str(path), 1, 1e-9, numRegions=2)).getPatterns()).items()}
    assert ratios[frozenset({"b.M"})] == 0.55
    ratios = {k: round(v[1], 4) for k, v in _keys(_mine(FCPGrowth(str(path), 1, 0.4)).getPatterns()).items()}
    assert ratios[frozenset({"a.L"})] == 0.65


def test_bug06_fcpgrowth_regions_with_degree_zero_not_counted(tmp_path):
    from PAMI.fuzzyCorrelatedPattern.basic import FCPGrowth as module
    for quantity, expected in ((6, {"M"}), (11, {"H"}), (0, set()), (-2, set()), (1, {"L"}), (12, {"H"})):
        counted = {}
        regions = module._Regions("x", quantity, 3, counted)
        assert {r for (_, r) in counted} == expected
        if quantity <= 0:
            assert (regions.low, regions.middle, regions.high) == (0, 0, 0)
    # x.M occurs with a positive degree in two transactions; the four transactions with q = 11 must not count
    path = tmp_path / "q.txt"
    path.write_text("x:3\n" "x:3\n" + "x:11\n" * 4)
    miner = _mine(module.FCPGrowth(str(path), 0.1, 1e-9, numRegions=0))
    support, ratio = _keys(miner.getPatterns())[frozenset({"x.M"})]
    assert ratio == pytest.approx(support / 2)


# --- 7: two regions of one item ---------------------------------------------------------------------------------------

def _hasTwoRegions(patterns):
    return any(len({_base(label) for label in k}) < len(k) for k in _keys(patterns))


def test_bug07_no_pattern_with_two_regions_of_one_item(gpu, tmp_path):
    from PAMI.fuzzyFrequentPattern.basic.FFIMiner import FFIMiner
    from PAMI.fuzzyPeriodicFrequentPattern.basic.FPFPMiner import FPFPMiner
    from PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth import FCPGrowth
    from PAMI.fuzzyPartialPeriodicPatterns.basic.F3PMiner import F3PMiner
    path = tmp_path / "q.txt"
    path.write_text(QUANTITATIVE)
    series = tmp_path / "s.txt"
    series.write_text("1\t1\t2:a.L\ta.M\tb.L:0.8\t0.6\t0.9\n" "1\t1\t2:a.L\ta.M\tb.L:0.7\t0.9\t0.8\n")
    miners = [FFIMiner(_db(), 1, numRegions=2), FPFPMiner(_temporalDb(), 1, 6, numRegions=2), FCPGrowth(str(path), 1, 1e-9, numRegions=2),
              F3PMiner(str(series), 1, numRegions=2),
              gpu("PAMI.fuzzyFrequentPattern.cuda.cuFFIMiner")(_db(), 1),
              gpu("PAMI.fuzzyPeriodicFrequentPattern.cuda.cuFPFPMiner")(_temporalDb(), 1, 6),
              gpu("PAMI.fuzzyPartialPeriodicPatterns.cuda.cuF3PMiner")(str(series), 1)]
    for miner in miners:
        patterns = _mine(miner).getPatterns()
        assert patterns and not _hasTwoRegions(patterns), type(miner).__name__
    # what remains is the complete set: FFIMiner with k=2 equals the brute force over one region per item
    got = {k: round(v, 4) for k, v in _keys(miners[0].getPatterns()).items()}
    keep = {"a.L", "a.M", "b.M", "b.H", "c.L", "c.M"}
    expected = {}
    for n in range(1, 4):
        for c in itertools.combinations(sorted(keep), n):
            if len({_base(x) for x in c}) < n:
                continue
            s = sum(min(dict(zip(t, d))[x] for x in c) for t, d in zip(TRANSACTIONS, DEGREES) if set(c) <= set(t))
            if s >= 1:
                expected[frozenset(c)] = round(s, 4)
    assert got == expected


# --- 8: cuFCPGrowth --------------------------------------------------------------------------------------------------

def test_bug08_cufcpgrowth_tests_single_items_and_finds_long_patterns(gpu, tmp_path):
    from PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth import FCPGrowth
    path = tmp_path / "q.txt"
    path.write_text(QUANTITATIVE)
    cu = gpu("PAMI.fuzzyCorrelatedPattern.cuda.cuFCPGrowth")
    patterns = _keys(_mine(cu(str(path), 1, 0.7)).getPatterns())
    assert set(patterns) == {frozenset({"c.L"})}        # a.L (0.65) and b.M (0.55) are below minAllConf
    # patterns of three or more items are found, as by FCPGrowth
    path.write_text("a\tb\tc:1\t1\t1\n" * 4)
    got = _keys(_mine(cu(str(path), 1, 1e-9)).getPatterns())
    assert frozenset({"a.L", "b.L", "c.L"}) in got
    assert set(got) == set(_keys(_mine(FCPGrowth(str(path), 1, 1e-9)).getPatterns()))


# --- 9, 10: FCPGrowth input -------------------------------------------------------------------------------------------

def test_bug09_fcpgrowth_accepts_a_data_frame(tmp_path):
    from PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth import FCPGrowth
    path = tmp_path / "q.txt"
    path.write_text(QUANTITATIVE)
    lines = [line.split(":") for line in QUANTITATIVE.splitlines()]
    df = pd.DataFrame({"Transactions": [a.split("\t") for a, _ in lines],
                       "fuzzyValues": [[float(q) for q in b.split("\t")] for _, b in lines]})
    fromFrame = _keys(_mine(FCPGrowth(df, 1, 0.4)).getPatterns())
    assert fromFrame == _keys(_mine(FCPGrowth(str(path), 1, 0.4)).getPatterns())


def test_bug10_fcpgrowth_uses_sep_for_local_files(tmp_path):
    from PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth import FCPGrowth
    tab, comma = tmp_path / "tab.txt", tmp_path / "comma.txt"
    tab.write_text(QUANTITATIVE)
    comma.write_text(QUANTITATIVE.replace("\t", ","))
    assert _keys(_mine(FCPGrowth(str(comma), 1, 0.4, ",")).getPatterns()) == \
        _keys(_mine(FCPGrowth(str(tab), 1, 0.4)).getPatterns())


# --- 11, 12, 13: thresholds and parameters ----------------------------------------------------------------------------

def test_bug11_minsup_as_a_proportion(gpu):
    from PAMI.fuzzyPeriodicFrequentPattern.basic.FPFPMiner import FPFPMiner
    from PAMI.fuzzyGeoreferencedFrequentPattern.basic.FFSPMiner import FFSPMiner
    from PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner import FGPFPMiner
    cuFPFP = gpu("PAMI.fuzzyPeriodicFrequentPattern.cuda.cuFPFPMiner")
    cuFGPFP = gpu("PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.cuda.cuFGPFPMiner")
    nb = _neighbours()
    cases = [(lambda s: FPFPMiner(_temporalDb(), s, 3)), (lambda s: FFSPMiner(_db(), nb, s)),
             (lambda s: FGPFPMiner(_temporalDb(), nb, s, 3)), (lambda s: cuFPFP(_temporalDb(), s, 3)),
             (lambda s: cuFGPFP(_temporalDb(), nb, s, 3))]
    for make in cases:
        count = set(_keys(_mine(make(2)).getPatterns()))           # 0.4 of 5 transactions
        assert count and set(_keys(_mine(make(0.4)).getPatterns())) == count
        assert set(_keys(_mine(make("0.4")).getPatterns())) == count
    # maxPer of FGPFPMiner is a proportion too: 0.6 of 5 transactions is 3
    assert set(_keys(_mine(FGPFPMiner(_temporalDb(), nb, 1, 0.6)).getPatterns())) == \
        set(_keys(_mine(FGPFPMiner(_temporalDb(), nb, 1, 3)).getPatterns()))


def test_bug12_ffspminer_convert_of_a_string():
    from PAMI.fuzzyGeoreferencedFrequentPattern.basic.FFSPMiner import FFSPMiner
    miner = FFSPMiner(_db(), _neighbours(), 1)
    miner._dbLen = 5
    assert miner._convert("0.5") == pytest.approx(2.5)
    assert miner._convert("2") == 2


def test_bug13_fgpfpminer_sep_default_and_zero_degrees():
    from PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner import FGPFPMiner
    assert FGPFPMiner(_temporalDb(), _neighbours(), 1, 3)._sep == "\t"
    # x.L has a positive degree only at the timestamps 1 and 6, so that its periodicity is 5
    db = pd.DataFrame({"TS": [1, 2, 3, 4, 5, 6], "Transactions": [["x.L"]] * 6,
                       "fuzzyValues": [[0.9], [0.0], [0.0], [0.0], [0.0], [0.9]]})
    nb = pd.DataFrame({"items": ["x"], "Neighbours": [[]]})
    assert _mine(FGPFPMiner(db, nb, 1, 3)).getPatterns() == {}
    assert set(_mine(FGPFPMiner(db, nb, 1, 5)).getPatterns()) == {"x.L"}


# --- 14, 15: state between calls, terminal programs -------------------------------------------------------------------

def test_bug14_second_mine_gives_the_same_result(gpu, tmp_path):
    from PAMI.fuzzyFrequentPattern.basic.FFIMiner import FFIMiner
    from PAMI.fuzzyFrequentPattern.basic.MFFIMiner import MFFIMiner
    from PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth import FCPGrowth
    from PAMI.fuzzyPartialPeriodicPatterns.basic.F3PMiner import F3PMiner
    from PAMI.fuzzyPeriodicFrequentPattern.basic.FPFPMiner import FPFPMiner
    from PAMI.fuzzyGeoreferencedFrequentPattern.basic.FFSPMiner import FFSPMiner
    from PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner import FGPFPMiner
    path, series = tmp_path / "q.txt", tmp_path / "s.txt"
    path.write_text(QUANTITATIVE)
    series.write_text("1\t2\t2:a.L\tb.M\tc.L:0.8\t0.6\t1.0\n" "1\t2\t3:a.L\tb.M\tc.L:0.6\t0.2\t0.4\n"
                      "1\t2:a.L\tc.L:0.8\t0.6\n" "2\t2:b.M\tc.L:0.4\t1.0\n")
    nb = _neighbours()
    miners = [FFIMiner(_db(), 0.4), MFFIMiner(_db(), 0.4), FCPGrowth(str(path), 0.2, 0.4),
              F3PMiner(str(series), 0.3), FPFPMiner(_temporalDb(), 0.2, 0.6), FFSPMiner(_db(), nb, 0.2),
              FGPFPMiner(_temporalDb(), nb, 0.2, 0.6),
              gpu("PAMI.fuzzyFrequentPattern.cuda.cuFFIMiner")(_db(), 0.4),
              gpu("PAMI.fuzzyFrequentPattern.cuda.cuMFFIMiner")(_db(), 0.4),
              gpu("PAMI.fuzzyCorrelatedPattern.cuda.cuFCPGrowth")(str(path), 0.2, 0.4),
              gpu("PAMI.fuzzyPartialPeriodicPatterns.cuda.cuF3PMiner")(str(series), 0.3),
              gpu("PAMI.fuzzyPeriodicFrequentPattern.cuda.cuFPFPMiner")(_temporalDb(), 0.2, 0.6),
              gpu("PAMI.fuzzyGeoreferencedFrequentPattern.cuda.cuFFSPMiner")(_db(), nb, 0.2),
              gpu("PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.cuda.cuFGPFPMiner")(_temporalDb(), nb, 0.2, 0.6)]
    for miner in miners:
        first = dict(_mine(miner).getPatterns())
        second = dict(_mine(miner).getPatterns())
        assert first and first == second, type(miner).__name__


@pytest.mark.parametrize("module", [
    "PAMI.fuzzyFrequentPattern.basic.FFIMiner", "PAMI.fuzzyFrequentPattern.basic.MFFIMiner",
    "PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth", "PAMI.fuzzyPartialPeriodicPatterns.basic.F3PMiner",
    "PAMI.fuzzyPeriodicFrequentPattern.basic.FPFPMiner", "PAMI.fuzzyGeoreferencedFrequentPattern.basic.FFSPMiner",
    "PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner",
    "PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPMiner"])
def test_bug15_terminal_program_without_arguments(module):
    done = subprocess.run([sys.executable, "-m", module], capture_output=True, text=True, timeout=60)
    assert done.returncode == 1
    assert done.stdout.startswith("Usage: python -m " + module)


def test_bug14_terminal_program_mines_once(tmp_path):
    out = tmp_path / "out.txt"
    db = tmp_path / "db.txt"
    db.write_text("".join("\t".join(t) + ":" + "\t".join(map(str, d)) + "\n" for t, d in zip(TRANSACTIONS, DEGREES)))
    done = subprocess.run([sys.executable, "-m", "PAMI.fuzzyFrequentPattern.basic.FFIMiner", str(db), str(out), "0.4"],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0
    # 0.4 of 5 transactions is a minSup of 2, multiplied once
    assert "Total number of Fuzzy-Frequent Patterns: 5" in done.stdout


# --- 18: an event twice in a line -------------------------------------------------------------------------------------

def test_bug18_event_twice_in_a_line_keeps_its_larger_degree(gpu, tmp_path):
    from PAMI.fuzzyPartialPeriodicPatterns.basic.F3PMiner import F3PMiner
    series = tmp_path / "s.txt"
    series.write_text("1\t1\t2:a.L\ta.L\tb.L:0.8\t0.6\t0.9\n" "1\t2:a.L\tb.L:0.7\t0.8\n")
    for miner in (F3PMiner(str(series), 1), gpu("PAMI.fuzzyPartialPeriodicPatterns.cuda.cuF3PMiner")(str(series), 1)):
        patterns = {k: round(_support(v), 4) for k, v in _keys(_mine(miner).getPatterns()).items()}
        assert patterns[frozenset({"(1,a.L)"})] == 1.5
        assert patterns[frozenset({"(1,a.L)", "(2,b.L)"})] == 1.5


def test_f3pminer_reads_time_series_from_a_url(monkeypatch):
    from PAMI.fuzzyPartialPeriodicPatterns.basic import F3PMiner as module
    from PAMI import _databaseIO
    lines = [b"1\t2:a.L\tb.M:0.8\t0.6\n", b"1\t2:a.L\tb.M:0.6\t0.2\n"]
    monkeypatch.setattr(module._ab._validators, "url", lambda value: True)
    monkeypatch.setattr(_databaseIO, "openUrl", lambda *args, **kwargs: iter(lines))
    patterns = {k: round(float(v), 4) for k, v in _keys(_mine(module.F3PMiner("http://x/db.txt", 1)).getPatterns()).items()}
    assert patterns == {frozenset({"(1,a.L)"}): 1.4}
