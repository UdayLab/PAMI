"""Faults found by the review of December 2026 in the GPU and Spark miners and in the shared programs.

The CUDA kernels run on the CPU through tests/_cudaShim.py; Spark is replaced by tests/frequentPattern/pyspark/localSpark.py.
"""
import importlib
import importlib.util
import os
import random
import signal
import subprocess
import sys
import time
import types
import zipfile

import numpy as np
import pytest

from PAMI import _energy
from PAMI.coveragePattern.basic.CMine import CMine

HERE = os.path.dirname(os.path.abspath(__file__))


def _write(path, lines):
    path.write_text("".join(line + "\n" for line in lines))
    return str(path)


def _patterns(miner):
    miner.mine()
    return {frozenset(k.split("\t") if isinstance(k, str) else k): v for k, v in miner.getPatterns().items()}


@pytest.fixture
def cuda(monkeypatch):
    monkeypatch.syspath_prepend(HERE)
    shim = pytest.importorskip("_cudaShim")
    monkeypatch.setitem(sys.modules, "cupy", shim.fakeCupy())
    for name, module in shim.fakePycuda().items():
        module.__spec__ = getattr(module, "__spec__", None) or importlib.util.spec_from_loader(name, None)
        monkeypatch.setitem(sys.modules, name, module)

    class Array(np.ndarray):
        def get(self):
            return np.asarray(self)

    arrays = types.ModuleType("pycuda.gpuarray")
    arrays.to_gpu = lambda a: np.array(a).view(Array)
    arrays.sum = lambda a, dtype=None, **options: np.asarray(np.asarray(a).sum(dtype=dtype or a.dtype)).view(Array)
    monkeypatch.setitem(sys.modules, "pycuda.gpuarray", arrays)
    monkeypatch.setattr(sys.modules["pycuda"], "gpuarray", arrays, raising=False)

    def load(name):
        for part in ("", ".abstract"):
            package = name.rsplit(".", 1)[0]
            monkeypatch.delitem(sys.modules, name if not part else package + part, raising=False)
        return getattr(importlib.import_module(name), name.rsplit(".", 1)[1])
    return load


def test_overlap_at_the_threshold(tmp_path):
    # b is in 100 transactions, a and b in 29 of them: the overlap ratio is exactly 0.29
    path = _write(tmp_path / "d.txt", ["a\tb"] * 29 + ["b"] * 71 + ["a"] * 91)
    assert frozenset("ab") in _patterns(CMine(path, 0.01, 0.01, 0.29))
    assert frozenset("ab") not in _patterns(CMine(path, 0.01, 0.01, 0.28))


def test_the_gpu_miner_agrees_with_cmine(tmp_path, cuda):
    miner = cuda("PAMI.coveragePattern.cuda.cuCMine")
    path = _write(tmp_path / "d.txt", ["a\ta\tb", "a\tb", "c"])
    assert _patterns(miner(path, 1, 1, 1.0)) == _patterns(CMine(path, 1, 1, 1.0))
    path = _write(tmp_path / "e.txt", ["a"] * 7 + ["b"] * 18)
    assert _patterns(miner(path, 1, 7, 0.5)) == _patterns(CMine(path, 1, 7, 0.5))


def _outputDirMiners():
    try:
        found = importlib.util.find_spec("pyspark") is not None
    except (ValueError, ImportError):                                 # the stand-in that other tests install without PySpark
        found = False
    return [] if not found else ["PAMI.frequentPattern.pyspark._distributed", "PAMI.frequentPattern.pyspark.ADFPGrowth"]


class _Path:
    def __init__(self, path):
        self.path = path

    def getFileSystem(self, configuration):
        return self

    def exists(self, path):
        return os.path.isdir(path.path)

    def listStatus(self, path):
        return [_Name(name) for name in os.listdir(path.path)]


class _Name(str):
    def getPath(self):
        return self

    def getName(self):
        return str(self)


@pytest.mark.parametrize("module", _outputDirMiners())
def test_a_foreign_output_directory_is_refused(module, tmp_path, monkeypatch):
    module = importlib.import_module(module)
    deleted = []
    monkeypatch.setattr(module, "_deletePath", lambda sc, path: deleted.append(path))

    class Context:
        class _jvm:
            class org:
                class apache:
                    class hadoop:
                        class fs:
                            Path = _Path

        class _jsc:
            hadoopConfiguration = staticmethod(lambda: None)

    (tmp_path / "round-0").mkdir()
    module._clearOutputDir(Context, str(tmp_path))
    assert deleted == [str(tmp_path)]
    (tmp_path / "thesis.txt").write_text("x")
    with pytest.raises(ValueError, match="thesis.txt"):
        module._clearOutputDir(Context, str(tmp_path))
    assert deleted == [str(tmp_path)]


@pytest.mark.parametrize("module", _outputDirMiners())
def test_the_shipped_archive_can_be_imported(module, tmp_path):
    """The archive for workers without PAMI holds every module that it needs."""
    code = f"""
import sys
import {module} as m
class Context:
    def __init__(self): self.files = []
    def addPyFile(self, path): self.files.append(path)
c = Context()
class Workers:
    def map(self, probe): return self
    def collect(self): return [False]
Context.parallelize = lambda self, *a: Workers()
if hasattr(m, '_shipSources'): m._shipSources(c)
else: m._shipPackageModule(c, m.__name__, m.__file__)
print("ARCHIVE", c.files[-1])
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert "ARCHIVE" in done.stdout, done.stderr
    archive = done.stdout.split("ARCHIVE ")[1].strip()
    assert "PAMI/_thresholds.py" in zipfile.ZipFile(archive).namelist()
    check = f"import sys; sys.path[:] = [{archive!r}] + [p for p in sys.path if 'PAMI' not in p or 'site-packages' in p];" \
            f"import {module} as m; assert {archive!r} in m.__file__"
    done = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True, cwd=tmp_path,
                          env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(os.name != "posix", reason="signals of POSIX")
def test_a_terminated_wrapper_ends_its_miner(tmp_path):
    import psutil

    choose = random.Random(1)
    path = _write(tmp_path / "slow.txt", ["\t".join(str(i) for i in range(40) if choose.random() < .9) for _ in range(3000)])
    wrapper = subprocess.Popen([sys.executable, "-m", "PAMI", "--timeout", "50", "PAMI.frequentPattern.basic.Apriori", path,
                                str(tmp_path / "o.txt"), "2"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    children = []
    for _ in range(200):
        children = psutil.Process(wrapper.pid).children(recursive=True)
        if children:
            break
        time.sleep(0.05)
    assert children
    wrapper.send_signal(signal.SIGTERM)
    assert wrapper.wait(20) == 128 + signal.SIGTERM
    _, alive = psutil.wait_procs(children, timeout=10)
    assert not alive


def test_a_utility_that_does_not_fit_in_32_bits(tmp_path, cuda):
    miner = cuda("PAMI.highUtilityPattern.parallel.GPUEFIM")
    path = _write(tmp_path / "u.txt", ["a\tb:6000000000:3000000000\t3000000000"])
    with pytest.raises(OverflowError, match="2\\*\\*32"):
        miner(path, 1).mine()


def test_a_large_maxper_is_no_limit(tmp_path, cuda):
    path = _write(tmp_path / "t.txt", ["1\ta\tb", "2\ta", "9\ta\tb"])
    miner = cuda("PAMI.periodicFrequentPattern.cuda.cuGPFMiner")
    assert set(_patterns(miner(path, 1, 10 ** 10))) == {frozenset("a"), frozenset("b"), frozenset("ab")}


def test_items_with_a_quote_and_with_a_space(tmp_path, cuda):
    path = _write(tmp_path / "t.txt", ['1\t"a\tb', '2\t"a\tb', '3\tb'])
    miner = cuda("PAMI.periodicFrequentPattern.cuda.gPFMinerBit")
    assert frozenset(['"a', "b"]) in _patterns(miner(path, 1, 3))
    path = _write(tmp_path / "s.txt", ["red wine\tmeat\tbread"] * 3)
    miner = cuda("PAMI.frequentPattern.cuda.cudaEclatGCT")(path, 2)
    miner.mine()
    assert len(miner.getPatterns()) == 7


def test_psys_holds_the_packages_already(tmp_path, monkeypatch):
    for zone, name in (("intel-rapl:0", "package-0"), ("intel-rapl:0:0", "dram"), ("intel-rapl:1", "psys")):
        folder = tmp_path / zone
        folder.mkdir()
        for file, text in (("name", name), ("energy_uj", "1000"), ("max_energy_range_uj", "100000")):
            (folder / file).write_text(text + "\n")
    monkeypatch.setattr(_energy, "_POWERCAP", str(tmp_path))
    assert [os.path.basename(os.path.dirname(counter)) for counter, _ in _energy._raplDomains()] == [
        "intel-rapl:0", "intel-rapl:0:0"]
