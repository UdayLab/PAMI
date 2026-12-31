"""Options of the PAMI test suite used by continuous integration (see tools/ci/testgroups.py).

``--pami-group=<group>``
    Run only the tests of one data group (transactional, temporal, geo, utility, fuzzy, uncertain, sequence, graph,
    rules or general). Every test belongs to exactly one group, so running every group runs every test.
``--pami-groups``
    Print how many tests each group has; a test that no rule assigns to a data group is counted in general.
``--pami-allowed-skips=<regex>``
    Fail the run if a test, or a whole test module at its collection (``pytest.importorskip`` at module level), is
    skipped for a reason that does not match the regular expression, so that a missing dependency cannot silently
    remove tests from a job that is meant to run them all. A skipped module is reported in every job, whatever
    group its tests would have belonged to, since its tests are not collected and so have no group.
``--run-gpu``
    Run the tests marked ``gpu``, which need a real NVIDIA GPU; they are skipped otherwise.
"""

import os
import re
import sys
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_TESTS.parent / "tools" / "ci"))

# The tests that start a subprocess in a temporary folder would read a relative PYTHONPATH (such as ".") against that
# folder and import another installed PAMI; the absolute path of this repository, first, makes them test this one.
_paths = [str(Path(path).resolve()) for path in os.environ.get("PYTHONPATH", "").split(os.pathsep) if path]
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(_TESTS.parent)] + [path for path in _paths if path != str(_TESTS.parent)])
import testgroups  # noqa: E402


def pytest_addoption(parser):
    group = parser.getgroup("pami")
    group.addoption("--pami-group", choices=testgroups.GROUPS, help="run only the tests of this data group")
    group.addoption("--pami-groups", action="store_true", help="report the number of tests of every data group")
    group.addoption("--pami-allowed-skips", metavar="REGEX",
                    help="fail if a test is skipped for a reason that does not match REGEX")
    group.addoption("--run-gpu", action="store_true", help="run the tests that need a real NVIDIA GPU")


def pytest_configure(config):
    config.addinivalue_line("markers", "pami_group(name): assign the test to a data group explicitly")
    config.addinivalue_line("markers", "gpu: the test needs a real NVIDIA GPU (run with --run-gpu)")
    config._pamiBadSkips = []


def _group(item):
    marker = item.get_closest_marker("pami_group")
    relpath = Path(str(item.fspath)).resolve().relative_to(_TESTS).as_posix()
    return testgroups.groupOf(relpath, item.name, marker.args[0] if marker else None)


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-gpu"):
        skipGpu = pytest.mark.skip(reason="needs a real NVIDIA GPU (run with --run-gpu)")
        for item in items:
            if item.get_closest_marker("gpu"):
                item.add_marker(skipGpu)
    wanted = config.getoption("--pami-group")
    report = config.getoption("--pami-groups")
    if not wanted and not report:
        return
    groups = {item.nodeid: _group(item) for item in items}
    if report:
        counts = {g: 0 for g in testgroups.GROUPS}
        for g in groups.values():
            counts[g] += 1
        config._pamiReport = "PAMI data groups: " + ", ".join(f"{g}={n}" for g, n in counts.items()) + \
            f"; total={len(items)}"
    if wanted:
        keep = [item for item in items if groups[item.nodeid] == wanted]
        drop = [item for item in items if groups[item.nodeid] != wanted]
        if drop:
            config.hook.pytest_deselected(items=drop)
        items[:] = keep


@pytest.fixture(scope="session")
def realPyspark():
    """The pyspark module, if PySpark and a Java runtime are installed; otherwise the test is skipped.

    ``pytest.importorskip("pyspark")`` is not enough: when PySpark or Java is missing, tests/frequentPattern/pyspark
    installs an in-memory stand-in under the name pyspark for its own tests, which cannot start a SparkContext.
    """
    import os
    import shutil
    import subprocess
    pyspark = pytest.importorskip("pyspark")
    if getattr(pyspark, "_isStandIn", False):
        pytest.skip("needs PySpark with a Java runtime (only the in-memory stand-in of tests/frequentPattern/pyspark "
                    "is available)")
    home = os.environ.get("JAVA_HOME")
    java = os.path.join(home, "bin", "java") if home else shutil.which("java")
    try:
        works = bool(java) and subprocess.run([java, "-version"], capture_output=True, timeout=60).returncode == 0
    except Exception:
        works = False
    if not works:
        pytest.skip("needs a Java runtime for PySpark")
    return pyspark


def pytest_report_collectionfinish(config, start_path, items):
    return getattr(config, "_pamiReport", None)


def pytest_runtest_logreport(report):
    if report.skipped and not hasattr(report, "wasxfail"):
        config = _CONFIG.get("config")
        pattern = config.getoption("--pami-allowed-skips") if config else None
        if pattern:
            reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
            if not re.search(pattern, reason):
                config._pamiBadSkips.append(f"{report.nodeid}: {reason}")


def pytest_collectreport(report):
    if report.skipped:
        config = _CONFIG.get("config")
        pattern = config.getoption("--pami-allowed-skips") if config else None
        if pattern:
            reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
            if not re.search(pattern, reason):
                config._pamiBadSkips.append(f"{report.nodeid} (module skipped at collection): {reason}")


_CONFIG = {}


def pytest_sessionstart(session):
    _CONFIG["config"] = session.config


def pytest_sessionfinish(session, exitstatus):
    bad = getattr(session.config, "_pamiBadSkips", [])
    if bad:
        print("\nTests skipped for a reason that this job does not allow (install the missing dependency in the "
              "environment, or add the reason to --pami-allowed-skips):")
        for line in bad:
            print("  " + line)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(autouse=True)
def withoutIntent(monkeypatch):
    """The scripted models of the tests have no replies for the intent step of the chat, which test_chat_intent.py tests."""
    try:
        monkeypatch.setattr("PAMI.chat._intent.ENABLED", False)
    except ImportError:                                                # a miner is tested without the packages of the chat
        pass
