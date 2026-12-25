"""
parallel3PGrowth (partial periodic patterns on Apache Spark) against a brute-force computation and against the
sequential PPPGrowth. The tests need PySpark and a Java runtime; they are skipped without them.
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


def temporalDatabase(seed=7, size=90):
    """Transactions (timestamp, items); some timestamps are missing, so that the times between occurrences vary."""
    rng = random.Random(seed)
    weights = [0.7, 0.6, 0.5, 0.4, 0.35, 0.3, 0.2, 0.1]
    database, timestamp = [], 0
    for _ in range(size):
        timestamp += rng.choice([1, 1, 1, 2, 4])
        items = [item for item, weight in zip(ITEMS, weights) if rng.random() < weight]
        if items:
            rng.shuffle(items)
            database.append((timestamp, items))
    return database


def periodicSupport(timestamps, period):
    timestamps = sorted(timestamps)
    return sum(1 for a, b in zip(timestamps, timestamps[1:]) if b - a <= period)


def bruteForce(database, minPS, period):
    patterns = {}
    for size in range(1, len(ITEMS) + 1):
        for itemset in itertools.combinations(ITEMS, size):
            timestamps = [ts for ts, items in database if set(itemset) <= set(items)]
            if timestamps and periodicSupport(timestamps, period) >= minPS:
                patterns[frozenset(itemset)] = periodicSupport(timestamps, period)
    return patterns


def write(database, path):
    with open(path, 'w') as fh:
        for timestamp, items in database:
            fh.write('%d\t%s\n' % (timestamp, '\t'.join(items)))
    return str(path)


def mined(obj):
    obj.mine()
    return {frozenset(pattern.split('\t')): support for pattern, support in obj.getPatterns().items()}


@pytest.mark.parametrize('minPS,period,partitions', [(3, 2, 5), (5, 4, 2), (2, 1, 3), (1, 6, 1)])
def test_equals_brute_force(spark, tmp_path, minPS, period, partitions):
    from PAMI.partialPeriodicPattern.pyspark.parallel3PGrowth import parallel3PGrowth
    database = temporalDatabase()
    obj = parallel3PGrowth(write(database, tmp_path / 'temporal.txt'), minPS, period, 2)
    obj.setPartitions(partitions)
    expected = bruteForce(database, minPS, period)
    assert len(expected) > len(ITEMS), "the test must have patterns of several items"
    assert mined(obj) == expected


def test_equals_sequential_PPPGrowth_and_thresholds_as_proportions(spark, tmp_path):
    from PAMI.partialPeriodicPattern.pyspark.parallel3PGrowth import parallel3PGrowth
    from PAMI.partialPeriodicPattern.basic.PPPGrowth import PPPGrowth
    database = temporalDatabase(seed=11)
    name = write(database, tmp_path / 'temporal.txt')
    lastTimestamp = database[-1][0]
    for minPS, period in ((4, 3), (0.03, 0.02), ('0.03', '3')):
        sequential = mined(PPPGrowth(name, minPS, period))
        parallel = parallel3PGrowth(name, minPS, period, 2)
        assert mined(parallel) == sequential and sequential
        if isinstance(minPS, float):   # proportions of the number of transactions and of the largest timestamp
            assert parallel._minPS == pytest.approx(minPS * len(database))
            assert parallel._period == pytest.approx(period * lastTimestamp)
            assert mined(parallel) == bruteForce(database, minPS * len(database), period * lastTimestamp)


def test_context_of_the_user_is_kept_and_patterns_are_saved(spark, tmp_path):
    from PAMI.partialPeriodicPattern.pyspark.parallel3PGrowth import parallel3PGrowth
    database = temporalDatabase(seed=3)
    obj = parallel3PGrowth(write(database, tmp_path / 'temporal.txt'), 3, 2, 2)
    patterns = mined(obj)
    assert spark.parallelize([1, 2, 3]).count() == 3, "the context that the user started must stay alive"
    assert mined(obj) == patterns, "a second run must not keep patterns of the first one"
    obj.save(str(tmp_path / 'patterns.csv'))
    saved = {}
    for line in open(tmp_path / 'patterns.csv'):
        pattern, support = line.strip().rsplit(':', 1)
        saved[frozenset(pattern.split('\t'))] = int(support)
    assert saved == patterns
    frame = obj.getPatternsAsDataFrame()
    assert len(frame) == len(patterns)
