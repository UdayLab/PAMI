"""
Without a SparkContext of the user, mine() starts one and stops it at its end. The executor-side sources are shipped
only to workers that cannot import them. This file sorts before the other tests of the folder, which share one
context.
"""

import contextlib
import io
import zipfile

import pandas as pd
import pytest

from PAMI.frequentPattern.pyspark import _distributed as engine
from PAMI.frequentPattern.pyspark import parallelECLAT as eclatModule
from PAMI.frequentPattern.pyspark import parallelFPGrowth as fpgrowthModule

TRANSACTIONS = [['a', 'b', 'c']] * 6 + [['a', 'b']] * 3 + [['a']] * 2 + [['d']]
EXPECTED = {('a',): 11, ('b',): 9, ('c',): 6, ('b', 'a'): 9, ('c', 'a'): 6, ('c', 'b'): 6, ('c', 'b', 'a'): 6}


@pytest.mark.parametrize('algorithm', [fpgrowthModule.parallelFPGrowth, eclatModule.parallelECLAT])
@pytest.mark.parametrize('workersHavePAMI', [True, False])
def test_own_context_is_started_and_stopped(algorithm, workersHavePAMI, monkeypatch):
    from pyspark import SparkContext
    if SparkContext._active_spark_context is not None:
        pytest.skip("another SparkContext is active")
    shipped = []
    monkeypatch.setattr(SparkContext, 'addPyFile', lambda self, path: shipped.append(path))
    if not workersHavePAMI:
        monkeypatch.setattr(engine, '_workersHaveEngine', lambda sc: False)
    obj = algorithm(pd.DataFrame({'Transactions': ['\t'.join(t) for t in TRANSACTIONS]}), 5, 2)
    with contextlib.redirect_stdout(io.StringIO()):
        obj.mine()
    assert obj.getPatterns() == EXPECTED
    assert SparkContext._active_spark_context is None, "a context that mine() started must be stopped"
    if workersHavePAMI:
        assert shipped == [], "workers that can import the engine are left alone"
        return
    # the archive for the workers holds the engine and its helpers inside a package that extends its path
    assert len(shipped) == 1
    with zipfile.ZipFile(shipped[0]) as archive:
        names = set(archive.namelist())
        assert {'PAMI/frequentPattern/pyspark/_distributed.py', 'PAMI/frequentPattern/_tidsets.py',
                'PAMI/_candidatePatterns.py', 'PAMI/_sparkStorage.py'} <= names
        assert 'extend_path' in archive.read('PAMI/__init__.py').decode()
