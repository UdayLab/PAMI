"""
Parallel_PPFP (periodic-frequent patterns on Apache Spark) against a brute-force computation and against the
sequential PFPGrowth. The tests need PySpark and a Java runtime; they are skipped without them.
"""

import itertools
import os
import random
import shutil
import subprocess
import sys

import pytest


def _javaWorks():
    home = os.environ.get('JAVA_HOME')
    java = os.path.join(home, 'bin', 'java') if home else shutil.which('java')
    if not java or not os.path.exists(java):
        return False
    try:                                         # macOS has a /usr/bin/java that only says that Java is missing
        return subprocess.run([java, '-version'], capture_output=True, timeout=60).returncode == 0
    except Exception:
        return False


@pytest.fixture(scope='module')
def spark():
    """A SparkContext for the tests of this file; the algorithm keeps a context that it did not start itself."""
    pyspark = pytest.importorskip('pyspark')
    if getattr(sys.modules['pyspark'], '_isStandIn', False) or not _javaWorks():
        pytest.skip("needs PySpark with a Java runtime")
    os.environ.setdefault('PYSPARK_PYTHON', sys.executable)
    active = pyspark.SparkContext._active_spark_context
    conf = pyspark.SparkConf().setAppName('PAMI-tests').setMaster('local[2]').set('spark.ui.enabled', 'false')
    sc = pyspark.SparkContext.getOrCreate(conf=conf)
    yield sc
    if active is None:
        sc.stop()


ITEMS = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']


def temporalDatabase(seed=5, size=90):
    """Transactions (timestamp, items) with the timestamps 1, 2, ..., size."""
    rng = random.Random(seed)
    weights = [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    database = []
    for timestamp in range(1, size + 1):
        items = [item for item, weight in zip(ITEMS, weights) if rng.random() < weight] or ['a']
        rng.shuffle(items)
        database.append((timestamp, items))
    return database


def supportAndPeriodicity(timestamps, size):
    stamps = sorted([0, size] + list(timestamps))
    return [len(timestamps), max(b - a for a, b in zip(stamps, stamps[1:]))]


def bruteForce(database, minSup, maxPer):
    patterns = {}
    for size in range(1, len(ITEMS) + 1):
        for itemset in itertools.combinations(ITEMS, size):
            timestamps = [ts for ts, items in database if set(itemset) <= set(items)]
            support, periodicity = supportAndPeriodicity(timestamps, len(database))
            if support >= minSup and periodicity <= maxPer:
                patterns[frozenset(itemset)] = [support, periodicity]
    return patterns


def write(database, path, sep='\t'):
    with open(path, 'w') as fh:
        for timestamp, items in database:
            fh.write('%d%s%s\n' % (timestamp, sep, sep.join(items)))
    return str(path)


def mined(obj):
    obj.mine()
    return {frozenset(pattern.split('\t')): [int(values[0]), int(values[1])]
            for pattern, values in obj.getPatterns().items()}


@pytest.mark.parametrize('minSup,maxPer,groups', [(10, 12, 2), (5, 30, 3), (20, 8, 1), (3, 90, 5), (0.1, 0.2, 4)])
def test_equals_brute_force(spark, tmp_path, minSup, maxPer, groups):
    from PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth import Parallel_PPFP
    database = temporalDatabase()
    obj = Parallel_PPFP(write(database, tmp_path / 'temporal.txt'), minSup, maxPer, groups)
    if isinstance(minSup, float):                                # proportions of the number of transactions
        minSup, maxPer = minSup * len(database), maxPer * len(database)
    expected = bruteForce(database, minSup, maxPer)
    assert len(expected) > len(ITEMS), "the test must have patterns of several items"
    assert mined(obj) == expected


def test_equals_sequential_PFPGrowth(spark, tmp_path):
    from PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth import Parallel_PPFP
    from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth
    database = temporalDatabase(seed=13, size=120)
    name = write(database, tmp_path / 'temporal.csv', sep=' ')
    for minSup, maxPer in ((8, 20), ('0.05', '0.3')):
        sequential = mined(PFPGrowth(name, minSup, maxPer, ' '))
        assert mined(Parallel_PPFP(name, minSup, maxPer, 3, ' ')) == sequential and sequential


def test_no_pattern(spark, tmp_path):
    from PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth import Parallel_PPFP
    database = temporalDatabase()
    obj = Parallel_PPFP(write(database, tmp_path / 'temporal.txt'), 10, 1, 2)
    assert mined(obj) == {} and len(obj.getPatternsAsDataFrame()) == 0


def test_rdd_input_startMine_and_saving(spark, tmp_path):
    from PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth import Parallel_PPFP
    database = temporalDatabase(seed=2)
    lines = spark.parallelize(['%d\t%s' % (ts, '\t'.join(items)) for ts, items in database] + [''], 3)
    obj = Parallel_PPFP(lines, 10, 12, 2)
    obj.startMine()
    patterns = {frozenset(pattern.split('\t')): values for pattern, values in obj.getPatterns().items()}
    assert patterns == bruteForce(database, 10, 12)
    assert spark.parallelize([1, 2, 3]).count() == 3, "the context that the user started must stay alive"
    obj.save(str(tmp_path / 'patterns.csv'))
    saved = {}
    for line in open(tmp_path / 'patterns.csv'):
        pattern, support, periodicity = line.strip().rsplit(':', 2)
        saved[frozenset(pattern.split('\t'))] = [int(support), int(periodicity)]
    assert saved == patterns
    frame = obj.getPatternsAsDataFrame()
    assert list(frame.columns) == ['Patterns', 'Support', 'Periodicity'] and len(frame) == len(patterns)
    assert obj.getRuntime() > 0 and obj.getMemoryRSS() > 0
