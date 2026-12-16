"""
The tests of this folder run on PySpark when PySpark and a Java runtime are installed, and otherwise on the small
in-memory stand-in of localSpark.py, so that the planning and mining code is always exercised.
Set PAMI_TEST_SPARK=standin to use the stand-in although PySpark is installed.
"""

import os
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import localSpark                                                # noqa: E402



def _javaWorks():
    home = os.environ.get('JAVA_HOME')
    java = os.path.join(home, 'bin', 'java') if home else shutil.which('java')
    if not java or not os.path.exists(java):
        return False
    try:                                         # macOS has a /usr/bin/java that only says that Java is missing
        return subprocess.run([java, '-version'], capture_output=True, timeout=60).returncode == 0
    except Exception:
        return False


STAND_IN = localSpark.install(force=os.environ.get('PAMI_TEST_SPARK', '').lower() == 'standin' or not _javaWorks())


def pytest_report_header(config):
    return "Spark for tests/frequentPattern/pyspark: " + ("in-memory stand-in (no PySpark with a Java runtime)"
                                                          if STAND_IN else "PySpark")


@pytest.fixture(scope='session')
def sparkContext():
    """One context for all tests. The algorithms keep a context that they did not start themselves."""
    from pyspark import SparkConf, SparkContext
    conf = SparkConf().setAppName('PAMI-tests').setMaster('local[2]').set('spark.ui.enabled', 'false')
    sc = SparkContext.getOrCreate(conf=conf)
    yield sc
    sc.stop()


@pytest.fixture
def standIn():
    return STAND_IN
