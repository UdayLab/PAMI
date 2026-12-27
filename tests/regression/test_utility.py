"""Regression tests for the known bugs of the utility families.

Each test is named after the bug that it guards against; the numbers refer to the bug list of the utility group
(high utility, high utility-frequent, spatial high utility, high utility stream and relative high utility patterns).
The GPU classes cannot run here, so that their tests replace cupy with a small CPU stand-in whose kernel computes what
the CUDA kernel of the classes computes; they check the Python logic of the classes, not the kernel on a GPU.
"""

import contextlib
import functools
import http.server
import importlib
import io
import itertools
import pathlib
import random
import subprocess
import sys
import threading
import types
import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore", category=DeprecationWarning)

ROOT = pathlib.Path(__file__).resolve().parents[2]

ROWS = ["bread milk:5:3 2", "bread butter milk:13:1 8 4", "bread butter:6:2 4",
        "bread milk jam:13:1 2 10", "bread butter milk:12:2 4 6"]
SPATIAL_ROWS = ["bread milk:5:3 2:5 5", "bread butter milk:13:1 8 4:13 9 5", "bread butter:6:2 4:6 6",
                "bread milk jam:13:1 2 10:13 13 13", "bread butter milk:12:2 4 6:12 6 8"]
NEIGHBOURS = ["bread milk butter jam", "milk bread jam", "butter bread", "jam bread milk"]
HUIS = {frozenset({"bread", "milk"}): 21, frozenset({"bread", "butter"}): 21, frozenset({"butter", "milk"}): 22,
        frozenset({"bread", "butter", "milk"}): 25}
SHUIS = {frozenset({"bread", "milk"}): 21, frozenset({"bread", "butter"}): 21}
RHUIS = {frozenset({"bread", "milk"}): 21, frozenset({"bread", "butter"}): 21, frozenset({"butter", "milk"}): 22}


def _frame():
    return pd.DataFrame({"Transactions": [r.split(":")[0].split() for r in ROWS],
                         "Utilities": [[int(u) for u in r.split(":")[2].split()] for r in ROWS],
                         "UtilitySum": [int(r.split(":")[1]) for r in ROWS]})


@pytest.fixture
def files(tmp_path):
    (tmp_path / "utility.txt").write_text("\n".join(ROWS) + "\n")
    (tmp_path / "spatial.txt").write_text("\n".join(SPATIAL_ROWS) + "\n")
    (tmp_path / "neighbours.txt").write_text("\n".join(NEIGHBOURS) + "\n")
    return types.SimpleNamespace(db=str(tmp_path / "utility.txt"), sdb=str(tmp_path / "spatial.txt"),
                                 nb=str(tmp_path / "neighbours.txt"), dir=tmp_path)


def _mine(obj):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        obj.mine()
    return out.getvalue()


def _key(k):
    if isinstance(k, (tuple, list, frozenset)):
        return frozenset(k)
    return frozenset(x for x in k.strip().split("\t") if x)


def _num(v):
    return int(float(v[0] if isinstance(v, (list, tuple)) else v))


def _patterns(obj):
    return {_key(k): _num(v) for k, v in obj.getPatterns().items()}


def _cls(module, name):
    return getattr(importlib.import_module(module), name)


def _bruteHUI(db, minUtil):
    items = sorted({i for t in db for i in t})
    out = {}
    for k in range(1, len(items) + 1):
        for c in itertools.combinations(items, k):
            u = sum(sum(t[i] for i in c) for t in db if set(c) <= set(t))
            if u >= minUtil:
                out[frozenset(c)] = u
    return out


def _writeDB(db, path):
    with open(path, "w") as f:
        for t in db:
            f.write(" ".join(t) + ":" + str(sum(t.values())) + ":" + " ".join(str(v) for v in t.values()) + "\n")


@pytest.fixture
def fakeCupy(monkeypatch):
    """Replace cupy by a CPU stand-in whose RawKernel emulates the searchGPU kernel of GPUEFIM and cuREFIM."""

    class _Arr(np.ndarray):
        def get(self):
            return np.asarray(self)

    class RawKernel:
        def __init__(self, code, name):
            self.code = code

        def __call__(self, grid, block, args):
            (items, utils, iStart, iEnd, nT, cands, cSize, nC, cost, loc, sub, secRef, secs, nSec) = args
            for tid in range(int(nT)):
                start, end = int(iStart[tid]), int(iEnd[tid])
                for i in range(int(nC)):
                    c = [int(cands[i * cSize + j]) for j in range(cSize)]
                    found = foundCost = foundLoc = 0
                    for j in range(start, end):
                        if found < cSize and items[j] == c[found]:
                            found += 1
                            foundCost += int(utils[j])
                            foundLoc = j
                    if found != cSize:
                        continue
                    cost[i] += foundCost
                    for j in range(foundLoc + 1, end):
                        if secs[int(secRef[i]) * nSec + int(items[j])]:
                            foundCost += int(utils[j])
                    temp = 0
                    for j in range(foundLoc + 1, end):
                        if secs[int(secRef[i]) * nSec + int(items[j])]:
                            loc[i * nSec + int(items[j])] += foundCost
                            sub[i * nSec + int(items[j])] += foundCost - temp
                            temp += int(utils[j])

    cp = types.ModuleType("cupy")
    cp.array = lambda x, dtype=None: np.array(x, dtype=dtype).view(_Arr)
    cp.zeros = lambda n, dtype=None: np.zeros(n, dtype=dtype).view(_Arr)
    cp.RawKernel = RawKernel
    cp.cuda = types.SimpleNamespace(runtime=types.SimpleNamespace(deviceSynchronize=lambda: None))
    monkeypatch.setitem(sys.modules, "cupy", cp)
    for name in ("PAMI.highUtilityPattern.parallel.GPUEFIM", "PAMI.relativeHighUtilityPattern.parallel.cuREFIM"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield cp
    for name in ("PAMI.highUtilityPattern.parallel.GPUEFIM", "PAMI.relativeHighUtilityPattern.parallel.cuREFIM"):
        sys.modules.pop(name, None)


# ---------------------------------------------------------------------------------------------- wrong results

def test_bug01_upgrowth_state_between_objects_and_calls(files):
    # integer items (bread = 1, milk = 2, butter = 3, jam = 4), which the old code could read
    names = {"bread": "1", "milk": "2", "butter": "3", "jam": "4"}
    path = files.dir / "integers.txt"
    path.write_text("".join(" ".join(names[i] for i in r.split(":")[0].split()) + ":" + r.split(":", 1)[1] + "\n"
                            for r in ROWS))
    expected = {frozenset(names[i] for i in k): v for k, v in HUIS.items()}
    UPGrowth = _cls("PAMI.highUtilityPattern.basic.UPGrowth", "UPGrowth")
    first = UPGrowth(str(path), 20, " ")
    _mine(first)
    assert _patterns(first) == expected
    _mine(first)
    assert _patterns(first) == expected
    second = UPGrowth(str(path), 20, " ")
    _mine(second)
    assert _patterns(second) == expected


def test_bug01_upgrowth_items_with_equal_twu_keep_one_order(tmp_path):
    # b (2) and f (6) have the same TWU (64); before the fix they were inserted into the UP-tree in the order of
    # each transaction, so that {b, f} and {b, d, f} were never generated
    db = [{"f": 3, "b": 4, "e": 3}, {"a": 4, "e": 5}, {"d": 3}, {"a": 8, "c": 7, "b": 3, "f": 5, "d": 6},
          {"d": 10, "e": 7}, {"d": 6, "c": 10, "a": 5}, {"e": 8, "f": 9, "b": 3, "d": 5}]
    db = [{str("abcdef".index(i) + 1): u for i, u in t.items()} for t in db]  # integer items for the old code
    _writeDB(db, tmp_path / "db.txt")
    UPGrowth = _cls("PAMI.highUtilityPattern.basic.UPGrowth", "UPGrowth")
    m = UPGrowth(str(tmp_path / "db.txt"), 25, " ")
    _mine(m)
    assert _patterns(m) == _bruteHUI(db, 25)


def test_bug01_upgrowth_equals_brute_force(tmp_path):
    UPGrowth = _cls("PAMI.highUtilityPattern.basic.UPGrowth", "UPGrowth")
    rng = random.Random(7)
    for _ in range(25):
        db = [{i: rng.randint(1, 10) for i in rng.sample("abcdef", rng.randint(1, 5))} for _ in range(rng.randint(3, 9))]
        _writeDB(db, tmp_path / "db.txt")
        minUtil = rng.randint(1, sum(sum(t.values()) for t in db) // 3 + 1)
        m = UPGrowth(str(tmp_path / "db.txt"), minUtil, " ")
        _mine(m)
        assert _patterns(m) == _bruteHUI(db, minUtil)


def test_bug02_shufim_credits_pmu_to_the_right_item(files):
    SHUFIM = _cls("PAMI.highUtilityGeoreferencedFrequentPattern.basic.SHUFIM", "SHUFIM")
    m = SHUFIM(files.sdb, files.nb, 20, 2, " ")
    _mine(m)
    assert {_key(k): tuple(v) for k, v in m.getPatterns().items()} == {
        frozenset({"bread", "milk"}): (21, 4), frozenset({"bread", "butter"}): (21, 3)}


@pytest.mark.parametrize("module, name, spatial", [
    ("PAMI.highUtilityFrequentPattern.basic.HUFIM", "HUFIM", False),
    ("PAMI.highUtilityGeoreferencedFrequentPattern.basic.SHUFIM", "SHUFIM", True)])
def test_bug03_float_minSup_is_converted_once(files, module, name, spatial):
    cls = _cls(module, name)
    m = cls(files.sdb, files.nb, 20, 0.6, " ") if spatial else cls(files.db, 20, 0.6, " ")
    _mine(m)
    first = dict(m.getPatterns())
    _mine(m)
    assert m.getPatterns() == first
    assert {_key(k) for k in first} == {frozenset({"bread", "milk"}), frozenset({"bread", "butter"})}
    # a second object with the same thresholds gives the same result (no state shared through the class)
    other = cls(files.sdb, files.nb, 20, "3", " ") if spatial else cls(files.db, 20, "3", " ")
    _mine(other)
    assert other.getPatterns() == first


def test_bug03_hufim_terminal_reads_minSup_as_string_and_mines_once(files):
    out = files.dir / "out.txt"
    r = subprocess.run([sys.executable, "-m", "PAMI.highUtilityFrequentPattern.basic.HUFIM", files.db, str(out),
                        "20", "3", " "], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("generated successfully") == 1
    assert len(out.read_text().splitlines()) == 2


def test_bug04_tkshuim_state_between_objects_and_calls(files):
    TKSHUIM = _cls("PAMI.highUtilitySpatialPattern.topk.TKSHUIM", "TKSHUIM")
    expected = {frozenset({"butter"}): 16, frozenset({"bread", "butter"}): 21, frozenset({"milk"}): 14,
                frozenset({"bread", "milk"}): 21}
    first = TKSHUIM(files.sdb, files.nb, 4, " ")
    _mine(first)
    assert _patterns(first) == expected
    _mine(first)
    assert _patterns(first) == expected
    second = TKSHUIM(files.sdb, files.nb, 4, " ")
    _mine(second)
    assert _patterns(second) == expected


def test_bug05_tkshuim_seeded_itemsets_are_named_by_items(files):
    mod = importlib.import_module("PAMI.highUtilitySpatialPattern.topk.TKSHUIM")
    m = mod.TKSHUIM(files.sdb, files.nb, 10, " ")
    m._dataset = mod.Dataset(files.sdb, " ")
    m._utilityBinArrayLU, m._neighbours, m._heapList, m._minUtil = {}, {}, [], 0
    for line in NEIGHBOURS:
        parts = line.split(" ")
        m._neighbours[m._dataset.strToint[parts[0]]] = [m._dataset.strToint.get(x) for x in parts[1:]]
    m.useUtilityBinArrayToCalculateLocalUtilityFirstTime(m._dataset)
    names = {"bread", "milk", "butter", "jam"}
    assert m._heapList
    assert all(set(itemset.split("\t")) <= names for _, itemset in m._heapList)


def test_bug06_rhuim_state_between_objects(files):
    RHUIM = _cls("PAMI.relativeHighUtilityPattern.basic.RHUIM", "RHUIM")
    first = RHUIM(files.db, 20, 70, " ")
    _mine(first)
    second = RHUIM(files.db, 20, 70, " ")
    _mine(second)
    assert second.getPatterns() == first.getPatterns()
    assert set(second.getPatterns()) == {"butter\tbread", "butter\tmilk", "milk\tbread"}
    _mine(second)
    assert set(second.getPatterns()) == {"butter\tbread", "butter\tmilk", "milk\tbread"}


def test_bug07_13_14_parallelRHUIM_imports_instantiates_and_mines(files):
    efimParallel = _cls("PAMI.relativeHighUtilityPattern.parallel.parallelRHUIM", "efimParallel")
    m = efimParallel(files.db, 20, 0.7, " ")
    out = _mine(m)
    assert "Im with the lads" not in out
    assert _patterns(m) == RHUIS
    _mine(m)
    assert _patterns(m) == RHUIS
    assert m.getPatternsAsDataFrame().shape == (3, 3)
    m2 = efimParallel(files.db, 20, "0.7", " ", threads=2)
    _mine(m2)
    assert _patterns(m2) == RHUIS


def test_bug14_parallelRHUIM_terminal(files):
    out = files.dir / "out.txt"
    r = subprocess.run([sys.executable, "-m", "PAMI.relativeHighUtilityPattern.parallel.parallelRHUIM", files.db,
                        str(out), "20", "0.7", " "], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert len(out.read_text().splitlines()) == 3


# ---------------------------------------------------------------------------------------- broken input paths

@pytest.mark.parametrize("module, name, args, expected", [
    ("PAMI.highUtilityPattern.basic.EFIM", "EFIM", (20,), HUIS),
    ("PAMI.highUtilityPattern.basic.UPGrowth", "UPGrowth", (20,), HUIS),
    ("PAMI.relativeHighUtilityPattern.basic.RHUIM", "RHUIM", (20, 70), RHUIS)])
def test_bug08_09_10_dataframe_input(module, name, args, expected):
    m = _cls(module, name)(_frame(), *args, sep=" ")
    _mine(m)
    assert _patterns(m) == expected


def test_bug09_upgrowth_reads_item_names_and_strips_the_data_frame(files):
    UPGrowth = _cls("PAMI.highUtilityPattern.basic.UPGrowth", "UPGrowth")
    m = UPGrowth(files.db, 20, " ")
    _mine(m)
    df = m.getPatternsAsDataFrame()
    assert sorted(df["Patterns"]) == ["butter bread", "butter milk", "butter milk bread", "milk bread"]


def test_bug11_shufim_dataframe_input(files):
    SHUFIM = _cls("PAMI.highUtilityGeoreferencedFrequentPattern.basic.SHUFIM", "SHUFIM")
    m = SHUFIM(_frame(), files.nb, 20, 2, " ")
    _mine(m)
    assert _patterns(m) == SHUIS


@pytest.fixture
def server(tmp_path):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    handler.log_message = lambda *args: None
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield "http://127.0.0.1:%d/" % httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("name", ["HUPMS", "SHUGrowth"])
def test_bug12_streams_url_input(files, server, name):
    cls = _cls("PAMI.highUtilityPatternsInStreams." + name, name)
    fromFile = cls(files.db, str(files.dir / "o1.txt"), 12, 2, 1, " ")
    _mine(fromFile)
    fromUrl = cls(server + "utility.txt", str(files.dir / "o2.txt"), 12, 2, 1, " ")
    _mine(fromUrl)
    assert len(fromUrl.getPatterns()) == 4
    assert fromUrl.getPatterns() == fromFile.getPatterns()


def test_bug15_17_20_25_gpu_classes_with_a_cpu_stand_in(files, fakeCupy):
    GPUEFIM = _cls("PAMI.highUtilityPattern.parallel.GPUEFIM", "GPUEFIM")
    cuREFIM = importlib.import_module("PAMI.relativeHighUtilityPattern.parallel.cuREFIM")
    assert "found < candidateSize" in cuREFIM.searchGPU.code
    assert "found < candidateSize" in sys.modules["PAMI.highUtilityPattern.parallel.GPUEFIM"].searchGPU.code
    g = GPUEFIM(files.db, 20, " ")
    out = _mine(g)
    assert "Collections" not in out
    assert _patterns(g) == HUIS
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        g.getPatternsAsDataFrame()
    assert not [x for x in w if issubclass(x.category, DeprecationWarning)]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(io.StringIO()):
            g.startMine()
    assert [x for x in w if issubclass(x.category, DeprecationWarning)]
    c = cuREFIM.GPUEFIM(files.db, 20, "0.7", " ")
    out = _mine(c)
    assert "Collections" not in out
    assert _patterns(c) == RHUIS
    assert c.getPatternsAsDataFrame().shape == (3, 3)
    c.save(str(files.dir / "cu.txt"), fileFormat="txt")
    assert len((files.dir / "cu.txt").read_text().splitlines()) == 3


def test_bug16_efimparallel_data_frame_and_save(files):
    efimParallel = _cls("PAMI.highUtilityPattern.parallel.efimparallel", "efimParallel")
    m = efimParallel(files.db, 20, " ")
    _mine(m)
    assert m.getPatternsAsDataFrame().shape == (4, 2)
    m.save(str(files.dir / "o.txt"), fileFormat="txt")
    assert len((files.dir / "o.txt").read_text().splitlines()) == 4


# ---------------------------------------------------------------------------------- output and dependencies

def test_bug19_hdshuim_column_is_named_utility(files):
    HDSHUIM = _cls("PAMI.highUtilitySpatialPattern.basic.HDSHUIM", "HDSHUIM")
    m = HDSHUIM(files.sdb, files.nb, 20, " ")
    _mine(m)
    assert list(m.getPatternsAsDataFrame().columns) == ["Patterns", "Utility"]


def test_bug21_rhuim_minUR_as_string(files):
    RHUIM = _cls("PAMI.relativeHighUtilityPattern.basic.RHUIM", "RHUIM")
    m = RHUIM(files.db, 20, "70", " ")
    _mine(m)
    assert _patterns(m) == RHUIS


@pytest.mark.parametrize("module, name, args", [
    ("PAMI.highUtilitySpatialPattern.basic.SHUIM", "SHUIM", "spatial"),
    ("PAMI.highUtilitySpatialPattern.basic.HDSHUIM", "HDSHUIM", "spatial"),
    ("PAMI.highUtilityPattern.basic.efimParallel", "efimParallel", "plain"),
    ("PAMI.highUtilityPatternsInStreams.HUPMS", "HUPMS", "stream"),
    ("PAMI.highUtilityPatternsInStreams.SHUGrowth", "SHUGrowth", "stream")])
def test_bug22_success_message(files, module, name, args):
    cls = _cls(module, name)
    m = {"spatial": lambda: cls(files.sdb, files.nb, 20, " "), "plain": lambda: cls(files.db, 20, " "),
         "stream": lambda: cls(files.db, str(files.dir / "o.txt"), 12, 2, 1, " ")}[args]()
    assert "generated successfully using %s algorithm" % name in _mine(m)


def test_bug23_conditional_tree_prunes_every_unpromising_item():
    hupms = importlib.import_module("PAMI.highUtilityPatternsInStreams.HUPMS")
    shug = importlib.import_module("PAMI.highUtilityPatternsInStreams.SHUGrowth")
    root = types.SimpleNamespace(headerTable=types.SimpleNamespace(table={"a": [1], "b": [1], "c": [50]}))
    t = [{"transaction": ["a", "b", "c"], "utility": 60}]
    tree = hupms.HUPMS.__new__(hupms.HUPMS).createConditionalTree(root, t, 10)
    assert t[0]["transaction"] == ["c"]
    assert set(tree.headerTable.table) == {"c"}
    t = [{"transaction": ["a", "b", "c"], "utility": 60, "itemwiseUtility": [1, 2, 3]}]
    shug.SHUGrowth.__new__(shug.SHUGrowth).createConditionalTree(root, t, 10)
    assert t[0]["transaction"] == ["c"] and t[0]["itemwiseUtility"] == [3]


@pytest.mark.parametrize("name", ["HUPMS", "SHUGrowth"])
def test_bug24_stream_shorter_than_a_window(files, name):
    cls = _cls("PAMI.highUtilityPatternsInStreams." + name, name)
    m = cls(files.db, str(files.dir / "o.txt"), 12, 3, 2, " ")
    _mine(m)
    assert m.getPatterns() == {}


@pytest.mark.parametrize("module, name, attrs, spatial", [
    ("PAMI.highUtilityPattern.basic.HMiner", "HMiner", ("_mapOfTWU", "_mapFMAP"), False),
    ("PAMI.highUtilityPattern.basic.EFIM", "EFIM", ("_utilityBinArrayLU", "_utilityBinArraySU"), False),
    ("PAMI.highUtilitySpatialPattern.basic.HDSHUIM", "HDSHUIM", ("_mapOfPMU", "_mapFMAP"), True),
    ("PAMI.highUtilitySpatialPattern.basic.SHUIM", "SHUIM", ("_utilityBinArrayLU", "_utilityBinArraySU"), True)])
def test_bug26_state_is_reset_by_mine(files, module, name, attrs, spatial):
    cls = _cls(module, name)
    m = cls(files.sdb, files.nb, 20, " ") if spatial else cls(files.db, 20, " ")
    _mine(m)
    before = {a: repr(getattr(m, a)) for a in attrs}
    patterns = dict(m.getPatterns())
    _mine(m)
    assert {a: repr(getattr(m, a)) for a in attrs} == before
    assert m.getPatterns() == patterns


# ---------------------------------------------------------------------------------------- terminal programs

MODULES = ["PAMI.highUtilityPattern.basic.EFIM", "PAMI.highUtilityPattern.basic.HMiner",
           "PAMI.highUtilityPattern.basic.UPGrowth", "PAMI.highUtilityPattern.basic.efimParallel",
           "PAMI.highUtilityPattern.parallel.efimparallel", "PAMI.highUtilityFrequentPattern.basic.HUFIM",
           "PAMI.highUtilityGeoreferencedFrequentPattern.basic.SHUFIM",
           "PAMI.highUtilitySpatialPattern.basic.SHUIM", "PAMI.highUtilitySpatialPattern.basic.HDSHUIM",
           "PAMI.highUtilitySpatialPattern.topk.TKSHUIM", "PAMI.highUtilityPatternsInStreams.HUPMS",
           "PAMI.highUtilityPatternsInStreams.SHUGrowth", "PAMI.relativeHighUtilityPattern.basic.RHUIM",
           "PAMI.relativeHighUtilityPattern.parallel.parallelRHUIM"]
GPU_MODULES = ["PAMI.highUtilityPattern.parallel.GPUEFIM", "PAMI.relativeHighUtilityPattern.parallel.cuREFIM"]


@pytest.mark.parametrize("module", MODULES)
def test_terminal_wrong_arguments_print_usage_and_exit_1(module):
    r = subprocess.run([sys.executable, "-m", module], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 1
    assert "Usage: python -m " + module in r.stdout


@pytest.mark.parametrize("module", MODULES + GPU_MODULES)
def test_terminal_has_no_developer_paths_and_mines_once(module):
    source = (ROOT / (module.replace(".", "/") + ".py")).read_text()
    main = source[source.index("if __name__"):]
    assert "/Users/" not in source and "/home/" not in source
    assert main.count(".mine()") <= 1
    assert "Usage: python -m " + module in main


@pytest.mark.parametrize("module, args, lines", [
    ("PAMI.highUtilityPattern.basic.UPGrowth", ["{db}", "{out}", "20", " "], 4),
    ("PAMI.highUtilitySpatialPattern.topk.TKSHUIM", ["{sdb}", "{out}", "{nb}", "4", " "], 4),
    ("PAMI.highUtilityGeoreferencedFrequentPattern.basic.SHUFIM", ["{sdb}", "{out}", "{nb}", "20", "2", " "], 2)])
def test_terminal_mines(files, module, args, lines):
    out = files.dir / "out.txt"
    args = [a.format(db=files.db, sdb=files.sdb, nb=files.nb, out=out) for a in args]
    r = subprocess.run([sys.executable, "-m", module] + args, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert len(out.read_text().splitlines()) == lines
