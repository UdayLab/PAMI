"""Regression tests for the known bugs of the frequentPattern family (binary, closed, maximal, topk, cuda, pyspark).

Each test is named after the bug that it guards against; the bug numbers are "<section> <n>" of the bug list of the
transactional group: "first" is the section frequentPattern/binary, closed, maximal, topk, "gpu" the section
GPU (cuda) and "spark" the section Spark (pyspark).

There is no GPU here: the cupy and pycuda miners run on a CPU stand-in of cupy, pycuda and their kernels (numpy
arrays and Python copies of the CUDA kernels), which exercises all the host code of the miners.
"""

import contextlib
import importlib
import inspect
import io
import itertools
import os
import runpy
import sys
import types

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.filterwarnings("ignore:.*found in sys.modules after import of package:RuntimeWarning")

EXAMPLE = [["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"], ["bread", "milk", "jam"],
           ["bread", "butter", "milk"]]


def _db():
    return pd.DataFrame({"Transactions": [list(t) for t in EXAMPLE]})


def _quiet(call, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return call(*args, **kwargs)


def _mined(cls, *args, **kwargs):
    miner = cls(*args, **kwargs)
    _quiet(miner.mine)
    return miner


def _norm(key):
    if isinstance(key, str):
        return frozenset(x for x in key.replace("\t", " ").split(" ") if x)
    return frozenset(str(x) for x in key)


def _frequent(db, minSup):
    items = sorted({i for t in db for i in t})
    out = {}
    for k in range(1, len(items) + 1):
        for c in itertools.combinations(items, k):
            s = sum(1 for t in db if set(c) <= set(t))
            if s >= minSup:
                out[frozenset(c)] = s
    return out


def _runMain(module, argv):
    """Run a module as a terminal program; return (exit status, printed text)."""
    old = sys.argv
    sys.argv = [module] + list(argv)
    out = io.StringIO()
    status = 0
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_module(module, run_name="__main__")
    except SystemExit as e:
        status = e.code
    finally:
        sys.argv = old
    return status, out.getvalue()


# ----------------------------------------------------------------------------------------------------------------------
# frequentPattern/binary, closed, maximal, topk
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["BinaryApriori", "BinaryECLAT", "BinaryFPGrowth"])
def test_first1_binary_miners_accept_a_transactions_column_of_lists(name):
    cls = getattr(importlib.import_module("PAMI.frequentPattern.binary." + name), name)
    miner = _mined(cls, _db(), 3)
    assert {_norm(k): v for k, v in miner.getPatterns().items()} == _frequent(EXAMPLE, 3)
    # strings joined by sep still work
    strings = pd.DataFrame({"Transactions": ["\t".join(t) for t in EXAMPLE]})
    miner = _mined(cls, strings, 3)
    assert len(miner.getPatterns()) == 5


def test_first2_FAE_proportional_k_is_converted_from_the_input_on_every_mine():
    from PAMI.frequentPattern.topk.FAE import FAE
    miner = FAE(_db(), 0.6)
    _quiet(miner.mine)
    first = dict(miner.getPatterns())
    _quiet(miner.mine)
    assert len(first) == 3
    assert miner.getPatterns() == first


def test_first3_FAE_terminal_program_mines_once(tmp_path):
    inp = tmp_path / "db.txt"
    inp.write_text("".join("\t".join(t) + "\n" for t in EXAMPLE))
    out = tmp_path / "out.txt"
    status, text = _runMain("PAMI.frequentPattern.topk.FAE", [str(inp), str(out), "0.6"])
    assert status == 0
    assert text.count("successfully generated") == 1
    assert len(out.read_text().splitlines()) == 3


def test_first4_MaxFPGrowth_minSup_is_per_instance():
    from PAMI.frequentPattern.maximal import MaxFPGrowth as module
    assert not hasattr(module, "_minSup")
    a = module.MaxFPGrowth(_db(), 3)
    b = module.MaxFPGrowth(_db(), 1)
    build = a._buildTree

    def interleaved(*args):
        _quiet(b.mine)          # another miner runs while a is mining
        return build(*args)
    a._buildTree = interleaved
    _quiet(a.mine)
    got = {_norm(k): v for k, v in a.getPatterns().items()}
    assert got == {frozenset({"bread", "butter"}): 3, frozenset({"bread", "milk"}): 4}
    assert {_norm(k) for k in b.getPatterns()} == {frozenset({"bread", "butter", "milk"}),
                                                    frozenset({"bread", "milk", "jam"})}


@pytest.mark.parametrize("module,name", [("closed.CHARM", "CHARM"), ("maximal.MaxFPGrowth", "MaxFPGrowth")])
def test_first7_dataframe_patterns_have_no_trailing_space(module, name):
    cls = getattr(importlib.import_module("PAMI.frequentPattern." + module), name)
    miner = cls(_db(), 3)
    _quiet(miner.mine)
    patterns = miner.getPatternsAsDataFrame()["Patterns"].tolist()
    assert patterns and all(p == p.strip() for p in patterns)
    assert "bread butter" in patterns


@pytest.mark.parametrize("module", [
    "basic.Apriori", "basic.Aprioribitset", "basic.ECLATbitset", "basic.FPGrowth", "binary.BinaryApriori",
    "closed.CHARM", "maximal.GenMax", "maximal.MaxFPGrowth", "maximal.MaxMiner", "topk.FAE"])
def test_first_terminal_programs_print_usage_and_exit_1(module):
    status, text = _runMain("PAMI.frequentPattern." + module, [])
    assert status == 1
    assert "Usage: python -m PAMI.frequentPattern." + module in text


def test_first_terminal_programs_mine_once_and_have_no_developer_paths():
    root = os.path.dirname(importlib.import_module("PAMI.frequentPattern").__file__)
    for folder in ("basic", "binary", "closed", "maximal", "topk", "cuda", "pyspark"):
        for name in os.listdir(os.path.join(root, folder)):
            if not name.endswith(".py") or name.startswith("_"):
                continue
            source = open(os.path.join(root, folder, name)).read()
            main = source.split('if __name__ == "__main__":')[-1] if '__name__ == "__main__"' in source else ""
            assert "_ap.mine()\n        _ap.mine()" not in main, name
            assert "/Users/" not in source and "/home/tarun" not in source, name


# ----------------------------------------------------------------------------------------------------------------------
# GPU (cuda), on a CPU stand-in of cupy and pycuda
# ----------------------------------------------------------------------------------------------------------------------

def _fakeModules():
    cp = types.ModuleType("cupy")
    cp.array = lambda v, dtype=None: np.array(v, dtype=dtype)
    cp.asarray = lambda v, dtype=None: np.asarray(v, dtype=dtype)
    cp.asnumpy = np.asarray
    cp.bitwise_and = np.bitwise_and
    cp.concatenate = np.concatenate
    cp.stack = np.stack
    cp.zeros = np.zeros
    cp.intersect1d = np.intersect1d

    class Device:
        def __init__(self, n):
            pass

        def use(self):
            pass
    cp.cuda = types.SimpleNamespace(Device=Device)

    class RawKernel:
        def __init__(self, *a, **k):
            pass
    cp.RawKernel = RawKernel

    pycuda = types.ModuleType("pycuda")
    subs = {}
    for sub in ("gpuarray", "autoinit", "driver", "compiler"):
        subs[sub] = types.ModuleType("pycuda." + sub)
        setattr(pycuda, sub, subs[sub])
    ga, drv = subs["gpuarray"], subs["driver"]
    ga.to_gpu = lambda a: np.array(a)

    class Result:
        def __init__(self, v):
            self.v = v

        def get(self):
            return np.asarray(self.v)
    # like pycuda, the sum has the dtype of its input unless a dtype is given
    ga.sum = lambda a, dtype=None, stream=None: Result(np.asarray(a).sum(dtype=dtype or np.asarray(a).dtype))

    class Mem:
        def __init__(self, nbytes):
            self.arr = None

    def htod(h, a):
        h.arr = np.array(a, copy=True)

    def dtoh(a, h):
        a[...] = h.arr
    drv.mem_alloc, drv.memcpy_htod, drv.memcpy_dtoh = Mem, htod, dtoh
    drv.Context = types.SimpleNamespace(synchronize=lambda: None)
    drv.DeviceAllocation = types.SimpleNamespace(free=lambda h: None)

    def tidKernel(this, that, start, values, result, resultX, resultY, block=None, grid=None):
        T, H, S, V, R = this.arr, that.arr, start.arr, values.arr.ravel(), result.arr.ravel()
        for x in range(int(resultX)):
            for y in range(int(resultY)):
                v = V[T[x] + y]
                if v == 0:
                    continue
                for i in range(int(resultY)):
                    w = V[H[x] + i]
                    if w == 0:
                        break
                    if v == w:
                        R[S[x] + y] = v
                        break
        result.arr = R.reshape(result.arr.shape)

    class SourceModule:
        def __init__(self, code, *a, **k):
            pass

        def get_function(self, name):
            return tidKernel
    subs["compiler"].SourceModule = SourceModule
    modules = {"cupy": cp, "pycuda": pycuda}
    modules.update({"pycuda." + k: v for k, v in subs.items()})
    return modules


def _intersectKernel(grid, block, args):
    flat, offsets, left, right, supports, n = args
    for p in range(int(n)):
        a = flat[offsets[left[p]]:offsets[left[p] + 1]]
        b = flat[offsets[right[p]]:offsets[right[p] + 1]]
        supports[p] = len(np.intersect1d(a, b))


def _bitKernel(grid, block, args):
    M, left, right, supports, n, words = args
    M = M.reshape(-1, int(words))
    for p in range(int(n)):
        supports[p] = sum(bin(int(w)).count("1") for w in np.bitwise_and(M[left[p]], M[right[p]]))


@pytest.fixture
def gpu():
    """The cuda modules of PAMI imported on the CPU stand-in; sys.modules is restored afterwards."""
    saved = {k: v for k, v in sys.modules.items()
             if k in ("cupy",) or k.startswith("pycuda") or k.startswith("PAMI.frequentPattern.cuda")}
    for k in saved:
        del sys.modules[k]
    sys.modules.update(_fakeModules())
    mods = {}
    for name in ("cuApriori", "cuEclat", "cuAprioriBit", "cuEclatBit", "cudaAprioriGCT", "cudaEclatGCT",
                 "cudaAprioriTID"):
        mods[name] = getattr(importlib.import_module("PAMI.frequentPattern.cuda." + name), name)
    mods["cuApriori"]._batchedIntersectKernel = staticmethod(_intersectKernel)
    mods["cuEclat"]._batchedIntersectKernel = staticmethod(_intersectKernel)
    mods["cuAprioriBit"]._batchedSupportKernel = staticmethod(_bitKernel)
    mods["cuEclatBit"]._batchedSupportKernel = staticmethod(_bitKernel)
    try:
        yield mods
    finally:
        for k in [k for k in sys.modules
                  if k in ("cupy",) or k.startswith("pycuda") or k.startswith("PAMI.frequentPattern.cuda")]:
            del sys.modules[k]
        sys.modules.update(saved)


CUPY = ["cuApriori", "cuEclat", "cuAprioriBit", "cuEclatBit"]
ALLGPU = CUPY + ["cudaAprioriGCT", "cudaEclatGCT", "cudaAprioriTID"]


@pytest.mark.parametrize("name", CUPY)
def test_gpu1_gpu2_dataframe_and_save_of_tuple_keys(gpu, name, tmp_path):
    miner = gpu[name](_db(), 3)
    _quiet(miner.mine)
    frame = miner.getPatternsAsDataFrame()
    assert sorted(frame["Patterns"]) == ["bread", "bread butter", "bread milk", "butter", "milk"]
    out = tmp_path / "out.txt"
    miner.save(str(out))
    assert sorted(out.read_text().splitlines()) == sorted(["bread:5 ", "bread\tbutter:3 ", "bread\tmilk:4 ",
                                                           "butter:3 ", "milk:4 "])


@pytest.mark.parametrize("name", ["cuAprioriBit", "cuEclatBit", "cudaAprioriTID"])
def test_gpu3_one_key_type(gpu, name):
    miner = gpu[name](pd.DataFrame({"Transactions": [[1, 2], [1, 2, 3], [1, 3], [1, 2, 4], [1, 2, 3]]}), 3)
    _quiet(miner.mine)
    assert len({type(k) for k in miner.getPatterns()}) == 1


@pytest.mark.parametrize("name", ["cuEclat", "cuEclatBit"])
def test_gpu4_items_of_keys_in_ascending_order(gpu, name):
    # 9 is inserted before 1 and both fall in the same slot of a small set, so that the set yields 9 first
    miner = gpu[name](pd.DataFrame({"Transactions": [[9, 1], [9, 1], [9, 1, 17]]}), 2)
    _quiet(miner.mine)
    assert miner.getPatterns()[(1, 9)] == 3
    assert all(list(k) == sorted(k) for k in miner.getPatterns())


def test_gpu5_cudaAprioriGCT_without_the_unused_argument(gpu, tmp_path):
    miner = gpu["cudaAprioriGCT"](_db(), 3)
    _quiet(miner.mine)
    assert len(miner.getPatterns()) == 5
    inp = tmp_path / "db.txt"
    inp.write_text("".join("\t".join(t) + "\n" for t in EXAMPLE))
    out = tmp_path / "out.txt"
    status, text = _runMain("PAMI.frequentPattern.cuda.cudaAprioriGCT", [str(inp), str(out), "3"])
    assert status == 0 and len(out.read_text().splitlines()) == 5


@pytest.mark.parametrize("name", ["cudaAprioriGCT", "cudaEclatGCT", "cudaAprioriTID"])
def test_gpu6_items_need_not_be_integers(gpu, name):
    miner = gpu[name](_db(), 3)
    _quiet(miner.mine)
    assert {_norm(k): int(v) for k, v in miner.getPatterns().items()} == _frequent(EXAMPLE, 3)


def test_gpu7_cudaAprioriGCT_printResults(gpu):
    miner = _mined(gpu["cudaAprioriGCT"], _db(), 3)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        miner.printResults()      # used the global _ap of the terminal program (NameError)
    assert "Total number of Frequent Patterns: 5" in out.getvalue()
    assert "GPU MEM:" in out.getvalue()


@pytest.mark.parametrize("name", ALLGPU)
def test_gpu8_second_mine_with_a_proportional_minSup(gpu, name):
    miner = gpu[name](_db(), 0.6)
    _quiet(miner.mine)
    first = {_norm(k): int(v) for k, v in miner.getPatterns().items()}
    _quiet(miner.mine)
    assert first == _frequent(EXAMPLE, 3)
    assert {_norm(k): int(v) for k, v in miner.getPatterns().items()} == first
    # the threshold is converted from the user's value (in the cupy miners the stale patterns of the first run hid
    # a threshold of 15 in the second run)
    assert miner._minSup == 3


@pytest.mark.parametrize("name", ["cudaAprioriGCT", "cudaEclatGCT"])
def test_gpu9_gpu10_supports_are_32_bit_ints(gpu, name):
    n = 65536 + 10
    miner = gpu[name](pd.DataFrame({"Transactions": [["a", "b"]] * n}), 1)
    _quiet(miner.mine)
    patterns = miner.getPatterns()
    assert patterns["a"] == n and patterns["a b"] == n
    assert all(type(v) is int for v in patterns.values())


@pytest.mark.parametrize("name", ["cudaAprioriGCT", "cudaEclatGCT", "cudaAprioriTID"])
def test_gpu11_success_message(gpu, name):
    miner = gpu[name](_db(), 3)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        miner.mine()
    assert "Frequent patterns were generated successfully using %s algorithm" % name in out.getvalue()


def test_gpu11_runtime_printed_in_seconds():
    root = os.path.join(os.path.dirname(importlib.import_module("PAMI.frequentPattern").__file__), "cuda")
    for name in os.listdir(root):
        if name.endswith(".py"):
            source = open(os.path.join(root, name)).read()
            assert "ExecutionTime in ms" not in source and "ExecutionTime in s:" not in source, name


# ----------------------------------------------------------------------------------------------------------------------
# Spark (pyspark), in local mode
# ----------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def spark():
    # the workers must run the interpreter of the tests, which has the dependencies of PAMI; the pyspark shim of
    # this machine sets its own PYSPARK_PYTHON when it is imported, so the variable is set after the import
    previous = os.environ.get("PYSPARK_PYTHON")
    pytest.importorskip("pyspark")
    if getattr(sys.modules["pyspark"], "_isStandIn", False):
        pytest.skip("needs the real pyspark, not the stand-in of localSpark")
    os.environ["PYSPARK_PYTHON"] = sys.executable
    from pyspark import SparkConf, SparkContext
    active = getattr(SparkContext, "_active_spark_context", None)
    sc = active or SparkContext(conf=SparkConf().setMaster("local[1]").setAppName("test_frequent")
                                .set("spark.ui.enabled", "false"))
    sc.setLogLevel("ERROR")
    yield sc
    if active is None:
        sc.stop()
    if previous is None:
        os.environ.pop("PYSPARK_PYTHON", None)
    else:
        os.environ["PYSPARK_PYTHON"] = previous


def test_spark14_ADFPGrowth_mines_twice_in_one_process(spark):
    from PAMI.frequentPattern.pyspark.ADFPGrowth import ADFPGrowth
    miner = ADFPGrowth(_db(), 3)
    _quiet(miner.mine)
    first = dict(miner.getPatterns())
    _quiet(miner.mine)
    assert miner.getPatterns() == first and len(first) == 5
    other = ADFPGrowth(_db(), 3)
    _quiet(other.mine)
    assert other.getPatterns() == first
    # the other Spark miners still run in the same SparkContext afterwards
    from PAMI.frequentPattern.pyspark.parallelECLAT import parallelECLAT
    eclat = parallelECLAT(_db(), 3)
    _quiet(eclat.mine)
    assert len(eclat.getPatterns()) == 5


def test_spark15_parallelApriori_accepts_a_dataframe(spark):
    from PAMI.frequentPattern.pyspark.parallelApriori import parallelApriori
    miner = parallelApriori(_db(), 3, 1)
    _quiet(miner.mine)
    assert {_norm(k): v for k, v in miner.getPatterns().items()} == _frequent(EXAMPLE, 3)
    assert sorted(miner.getPatternsAsDataFrame()["Patterns"]) == ["bread", "bread butter", "bread milk", "butter",
                                                                  "milk"]


def test_spark16_parallelApriori_sorted_keys_and_subset_pruning(spark):
    from PAMI.frequentPattern.pyspark.parallelApriori import parallelApriori
    db = [["c", "b", "a"], ["c", "b", "a"], ["d", "c", "b"], ["d", "a"], ["d", "b"], ["d", "c"]]
    miner = parallelApriori(pd.DataFrame({"Transactions": db}), 2, 1)
    _quiet(miner.mine)
    patterns = miner.getPatterns()
    assert {_norm(k): v for k, v in patterns.items()} == _frequent(db, 2)
    assert all(isinstance(k, str) or list(k) == sorted(k) for k in patterns)
    # ab, ac, bc, bd and cd are frequent, ad is not: abd and acd are pruned, abc and bcd are counted
    assert sorted(tuple(sorted(c)) for c in miner.getCandidatePatterns() if len(c) == 3) == [("a", "b", "c"),
                                                                                           ("b", "c", "d")]
    assert miner._genCandidateItemsets([("a", "b"), ("a", "c"), ("b", "d")], 3) == []


@pytest.mark.parametrize("name", ["parallelECLAT", "parallelFPGrowth"])
def test_spark17_constructor_accepts_timeout_and_memoryLimitMB(name):
    pytest.importorskip("pyspark")
    cls = getattr(importlib.import_module("PAMI.frequentPattern.pyspark." + name), name)
    miner = cls(_db(), 3, timeout=5, memoryLimitMB=4096)
    assert miner.timeout == 5 and miner.memoryLimitMB == 4096


def test_spark18_ADFPGrowth_PAMI_MINING_TIMEOUT_and_memoryLimitMB(spark, monkeypatch):
    from PAMI.frequentPattern.pyspark.ADFPGrowth import ADFPGrowth
    monkeypatch.setenv("PAMI_MINING_TIMEOUT", "12")
    assert ADFPGrowth(_db(), 3)._timeout == 12 and ADFPGrowth(_db(), 3, timeout=5)._timeout == 5
    monkeypatch.setenv("PAMI_MINING_TIMEOUT", "none")
    assert ADFPGrowth(_db(), 3)._timeout is None
    monkeypatch.delenv("PAMI_MINING_TIMEOUT")
    assert ADFPGrowth(_db(), 3)._timeout == 2700
    assert "memoryLimitMB" in inspect.signature(ADFPGrowth.__init__).parameters
    with pytest.raises(MemoryError):
        _quiet(ADFPGrowth(_db(), 3, memoryLimitMB=1).mine)
    miner = ADFPGrowth(_db(), 3, memoryLimitMB=10 ** 6)
    _quiet(miner.mine)
    assert len(miner.getPatterns()) == 5
    with pytest.raises(MemoryError):
        _quiet(miner.mine, memoryLimitMB=1)


def test_spark20_private_docstrings_of_ADFPGrowth_are_valid_rst():
    pytest.importorskip("pyspark")
    docutils = pytest.importorskip("docutils.core")
    module = importlib.import_module("PAMI.frequentPattern.pyspark.ADFPGrowth")
    for name in ("_conditionalArray", "_mineConditional", "_mineWorkUnit", "_refinePlan"):
        err = io.StringIO()
        docutils.publish_doctree(inspect.cleandoc(getattr(module, name).__doc__),
                                 settings_overrides={"warning_stream": err, "report_level": 2})
        assert err.getvalue() == "", name


def test_spark_terminal_programs_exit_1_on_wrong_arguments():
    pytest.importorskip("pyspark")
    for module in ("parallelApriori", "parallelECLAT", "ADFPGrowth"):
        status, text = _runMain("PAMI.frequentPattern.pyspark." + module, [])
        assert status == 1 and "Usage" in text, module


@pytest.mark.parametrize("name", ["cudaEclatGCT", "cudaAprioriTID", "cudaAprioriGCT", "cuEclat"])
def test_gpu_constructor_accepts_and_enforces_timeout_and_memoryLimitMB(gpu, name):
    cls = gpu[name]
    miner = cls(_db(), 3, timeout=5, memoryLimitMB=10 ** 6)
    assert miner.timeout == 5 and miner.memoryLimitMB == 10 ** 6
    _quiet(miner.mine)
    assert len(miner.getPatterns()) == 5
    with pytest.raises(MemoryError):
        _quiet(cls(_db(), 3, memoryLimitMB=1).mine)
    with pytest.raises(MemoryError):
        _quiet(miner.mine, memoryLimitMB=1)
