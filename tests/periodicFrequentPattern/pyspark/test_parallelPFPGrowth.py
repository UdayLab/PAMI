"""
parallelPFPGrowth of PAMI.periodicFrequentPattern.pyspark (periodic-frequent patterns on Apache Spark, support
only) against a brute-force computation and against the sequential PFPGrowth. The tests need PySpark and a Java
runtime; they are skipped without them. (The class Parallel_PPFP that these tests were written for was replaced by
parallelPFPGrowth, which reports the support of each pattern but not its periodicity.)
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
    return {frozenset(pattern.split('\t')): int(support) for pattern, support in obj.getPatterns().items()}


def supports(patterns):
    return {pattern: values[0] for pattern, values in patterns.items()}


def integerDatabase(database):
    """The same database with the items a, b, ... written as 1, 2, ... (the miner reads integer items)."""
    return [(ts, [str(ITEMS.index(item) + 1) for item in items]) for ts, items in database]


def named(patterns):
    return {frozenset(ITEMS[int(item) - 1] for item in pattern): value for pattern, value in patterns.items()}


@pytest.mark.parametrize('minSup,maxPer,groups', [(10, 12, 2), (5, 30, 3), (20, 8, 1), (3, 90, 5), (0.1, 0.2, 4),
                                                  ('0.1', '0.2', 2), ('10', '12', 2)])
def test_equals_brute_force(spark, tmp_path, minSup, maxPer, groups):
    from PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth import parallelPFPGrowth
    database = temporalDatabase()
    obj = parallelPFPGrowth(write(integerDatabase(database), tmp_path / 'temporal.txt'), minSup, maxPer, groups)
    if isinstance(minSup, str):
        minSup, maxPer = (float(minSup), float(maxPer)) if '.' in minSup else (int(minSup), int(maxPer))
    if isinstance(minSup, float):          # proportions of the number of transactions and of the largest timestamp
        minSup, maxPer = minSup * len(database), maxPer * database[-1][0]
    expected = supports(bruteForce(database, minSup, maxPer))
    assert len(expected) > len(ITEMS), "the test must have patterns of several items"
    assert named(mined(obj)) == expected


def test_equals_sequential_PFPGrowth(spark, tmp_path):
    from PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth import parallelPFPGrowth
    from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth
    database = integerDatabase(temporalDatabase(seed=13, size=120))
    name = write(database, tmp_path / 'temporal.csv', sep=' ')
    for minSup, maxPer in ((8, 20), ('0.05', '0.3')):
        obj = PFPGrowth(name, minSup, maxPer, ' ')
        obj.mine()
        sequential = {frozenset(p.split('\t')): v[0] for p, v in obj.getPatterns().items()}
        assert mined(parallelPFPGrowth(name, minSup, maxPer, 3, ' ')) == sequential and sequential


def test_no_pattern(spark, tmp_path):
    from PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth import parallelPFPGrowth
    database = integerDatabase(temporalDatabase())
    obj = parallelPFPGrowth(write(database, tmp_path / 'temporal.txt'), 10, 1, 2)
    assert mined(obj) == {}
    frame = obj.getPatternsAsDataFrame()
    assert len(frame) == 0 and list(frame.columns) == ['Patterns', 'Support']


def test_startMine_and_saving(spark, tmp_path):
    from PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth import parallelPFPGrowth
    database = temporalDatabase(seed=2)
    obj = parallelPFPGrowth(write(integerDatabase(database), tmp_path / 'temporal.txt'), 10, 12, 2)
    obj.startMine()
    patterns = named({frozenset(pattern.split('\t')): support for pattern, support in obj.getPatterns().items()})
    assert patterns == supports(bruteForce(database, 10, 12))
    assert spark.parallelize([1, 2, 3]).count() == 3, "the context that the user started must stay alive"
    obj.save(str(tmp_path / 'patterns.csv'))
    saved = {}
    for line in open(tmp_path / 'patterns.csv'):
        pattern, support = line.strip().rsplit(':', 1)
        saved[frozenset(pattern.split('\t'))] = int(support)
    assert named(saved) == patterns
    frame = obj.getPatternsAsDataFrame()
    assert list(frame.columns) == ['Patterns', 'Support'] and len(frame) == len(patterns)
    assert obj.getRuntime() > 0 and obj.getMemoryRSS() > 0
