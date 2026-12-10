"""
A small in-memory stand-in for the parts of PySpark that parallelFPGrowth and parallelECLAT use.

It exists so that the tests of this folder can run on a machine without Java and PySpark. It is NOT Spark: every
"partition" is a Python list in the test process. What it does keep from Spark is what the algorithms depend on:

* the functions given to an RDD and the records that cross a shuffle are serialised and read back (cloudpickle and
  pickle), so a function that captures the algorithm object or the SparkContext fails as it would on a cluster;
* groupByKey places a key on the partition partitionFunc(key) % numPartitions;
* broadcast variables and accumulators are objects with the PySpark interface;
* saveAsTextFile writes a directory of part files and refuses to overwrite one.

When PySpark and a Java runtime are installed the tests use them instead (see conftest.py).
"""

import bz2
import glob
import gzip
import os
import pickle
import random
import shutil
import sys
import types

try:
    import cloudpickle as _cloudpickle
except ImportError:                                              # pragma: no cover
    _cloudpickle = None

_registry = {}


def _lookup(key):
    return _registry[key]


def _shipped(function):
    """What an executor receives: the function after serialisation."""
    if _cloudpickle is None:
        return function
    return _cloudpickle.loads(_cloudpickle.dumps(function))


def _shuffled(records):
    """What the reduce side of a shuffle receives."""
    return pickle.loads(pickle.dumps(records))


class StorageLevel:
    MEMORY_ONLY = 'MEMORY_ONLY'
    MEMORY_AND_DISK = 'MEMORY_AND_DISK'
    DISK_ONLY = 'DISK_ONLY'


class AccumulatorParam:
    def zero(self, value):
        raise NotImplementedError

    def addInPlace(self, value1, value2):
        raise NotImplementedError


class Accumulator:
    def __init__(self, value, param):
        self._value = value
        self._param = param
        self._key = ('accumulator', id(self))
        _registry[self._key] = self

    def add(self, term):
        self._value = self._param.addInPlace(self._value, _shuffled(term))

    @property
    def value(self):
        return self._value

    def __reduce__(self):
        return _lookup, (self._key,)


class Broadcast:
    def __init__(self, value):
        self.value = _shuffled(value)
        self._key = ('broadcast', id(self))
        _registry[self._key] = self

    def unpersist(self, blocking=False):
        pass

    def destroy(self):
        pass

    def __reduce__(self):
        return _lookup, (self._key,)


class SparkConf:
    def __init__(self, loadDefaults=True):
        self._settings = {}

    def setAppName(self, name):
        self._settings['spark.app.name'] = name
        return self

    def setMaster(self, master):
        self._settings['spark.master'] = master
        return self

    def set(self, key, value):
        self._settings[key] = value
        return self

    def setIfMissing(self, key, value):
        self._settings.setdefault(key, value)
        return self

    def get(self, key, default=None):
        return self._settings.get(key, default)


def _local(path):
    """The stand-in knows one file system; file:// URIs name its files, as they do in Hadoop."""
    return path[len('file://'):] if path.startswith('file://') else path


class _HadoopPath:
    def __init__(self, path):
        self.path = _local(path)

    def getFileSystem(self, configuration):
        if '://' in self.path:                   # as in Spark without connectors: only local files are known
            name = self.path.split('://', 1)[0]
            if configuration is None or configuration.get('fs.%s.impl' % name) is None:
                raise Exception('org.apache.hadoop.fs.UnsupportedFileSystemException: No FileSystem for scheme "%s"'
                                % name)
        return _HadoopFileSystem()

    def getName(self):
        return os.path.basename(self.path.rstrip('/'))


class _HadoopFileStatus:
    def __init__(self, path):
        self._path = path

    def getPath(self):
        return _HadoopPath(self._path)

    def isFile(self):
        return os.path.isfile(self._path)

    def getLen(self):
        return os.path.getsize(self._path)


class _HadoopStream:
    def __init__(self, path):
        self._handle = open(path, 'rb')

    def read(self):
        byte = self._handle.read(1)
        return byte[0] if byte else -1

    def close(self):
        self._handle.close()


class _HadoopFileSystem:
    def exists(self, path):
        return os.path.exists(path.path)

    def isDirectory(self, path):
        return os.path.isdir(path.path)

    def isFile(self, path):
        return os.path.isfile(path.path)

    def listStatus(self, path):
        return [_HadoopFileStatus(os.path.join(path.path, name)) for name in os.listdir(path.path)]

    def open(self, path):
        return _HadoopStream(path.path)

    def delete(self, path, recursive):
        if os.path.isdir(path.path):
            shutil.rmtree(path.path)
        elif os.path.exists(path.path):
            os.remove(path.path)
        return True

    def copyFromLocalFile(self, deleteSource, overwrite, source, target):
        if os.path.exists(target.path) and not overwrite:
            raise IOError("%s already exists" % target.path)
        shutil.copyfile(source.path, target.path)
        if deleteSource:
            os.remove(source.path)

    def copyToLocalFile(self, deleteSource, source, target, useRawLocalFileSystem=False):
        shutil.copyfile(source.path, target.path)


class _HadoopConfiguration:
    """The Hadoop settings of a context. loadableClasses stands for the connectors on the class path."""

    def __init__(self, conf):
        self._values = {key[len('spark.hadoop.'):]: value for key, value in conf._settings.items()
                        if key.startswith('spark.hadoop.')}
        self.loadableClasses = set()

    def get(self, key, default=None):
        return self._values.get(key, default)

    def set(self, key, value):
        self._values[key] = value

    def getClassByNameOrNull(self, name):
        return name if name in self.loadableClasses else None


def _namespace(**names):
    return types.SimpleNamespace(**names)


def _open(path):
    if path.endswith('.gz'):
        return gzip.open(path, 'rt', encoding='utf-8')
    if path.endswith('.bz2'):
        return bz2.open(path, 'rt', encoding='utf-8')
    return open(path, 'r', encoding='utf-8')


def _dataFiles(path):
    path = _local(path)
    files = []
    for name in sorted(glob.glob(path)) or [path]:
        if os.path.isdir(name):
            files += [os.path.join(name, f) for f in sorted(os.listdir(name)) if not f.startswith(('.', '_'))]
        else:
            files.append(name)
    files = [f for f in files if os.path.isfile(f)]
    if not files:
        raise IOError("Input path does not exist: %s" % path)
    return files


def _split(values, numSlices):
    numSlices = max(1, int(numSlices))
    values = list(values)
    return [values[k::numSlices] for k in range(numSlices)]


class SparkContext:
    _active_spark_context = None
    PACKAGE_EXTENSIONS = ('.zip', '.egg', '.jar')

    def __init__(self, master=None, appName=None, conf=None):
        self._conf = conf or SparkConf()
        self.master = master or self._conf.get('spark.master', 'local[*]')
        self.pyFiles = []
        self.jobGroups = []
        self.defaultParallelism = 2
        self.stopped = False
        self._jvm = _namespace(org=_namespace(apache=_namespace(hadoop=_namespace(fs=_namespace(Path=_HadoopPath)))))
        configuration = _HadoopConfiguration(self._conf)
        self._jsc = _namespace(hadoopConfiguration=lambda: configuration)
        SparkContext._active_spark_context = self

    def __reduce__(self):
        raise RuntimeError("It appears that you are attempting to reference SparkContext from a broadcast variable, "
                           "action, or transformation. SparkContext can only be used on the driver.")

    @classmethod
    def getOrCreate(cls, conf=None):
        if cls._active_spark_context is None:
            cls(conf=conf)
        return cls._active_spark_context

    def getConf(self):
        return self._conf

    def stop(self):
        self.stopped = True
        SparkContext._active_spark_context = None

    def setJobGroup(self, groupId, description, interruptOnCancel=False):
        self.jobGroups.append(description)

    def addPyFile(self, path):
        self.pyFiles.append(path)

    def broadcast(self, value):
        return Broadcast(value)

    def accumulator(self, value, accum_param=None):
        return Accumulator(value, accum_param)

    def parallelize(self, values, numSlices=None):
        return RDD(self, _split(_shuffled(list(values)), numSlices or 2))

    def textFile(self, name, minPartitions=None, use_unicode=True):
        lines = []
        for path in _dataFiles(name):
            with _open(path) as handle:
                lines += [line.rstrip('\n').rstrip('\r') for line in handle]
        return RDD(self, _split(lines, minPartitions or 2))

    def wholeTextFiles(self, path, minPartitions=None, use_unicode=True):
        pairs = []
        for name in _dataFiles(path):
            with _open(name) as handle:
                pairs.append(('file:' + name, handle.read()))
        return RDD(self, _split(pairs, minPartitions or 2))

    def binaryFiles(self, path, minPartitions=None):
        pairs = []
        for name in _dataFiles(path):
            with open(name, 'rb') as handle:
                pairs.append(('file:' + name, handle.read()))
        return RDD(self, _split(pairs, minPartitions or 2))

    def pickleFile(self, name, minPartitions=None):
        values = []
        for path in _dataFiles(name):
            with open(path, 'rb') as handle:
                if handle.read(3) != b'SEQ':
                    raise IOError("%s is not a SequenceFile" % path)
                values += pickle.load(handle)
        return RDD(self, _split(values, minPartitions or 2))


class RDD:
    def __init__(self, context, partitions):
        self.context = context
        self._partitions = partitions

    # ---- transformations
    def mapPartitions(self, f, preservesPartitioning=False):
        f = _shipped(f)
        return RDD(self.context, [list(f(iter(part))) for part in self._partitions])

    def map(self, f, preservesPartitioning=False):
        f = _shipped(f)
        return RDD(self.context, [[f(x) for x in part] for part in self._partitions])

    def flatMap(self, f, preservesPartitioning=False):
        f = _shipped(f)
        return RDD(self.context, [[y for x in part for y in f(x)] for part in self._partitions])

    def filter(self, f):
        f = _shipped(f)
        return RDD(self.context, [[x for x in part if f(x)] for part in self._partitions])

    def sample(self, withReplacement, fraction, seed=None):
        rng = random.Random(seed)
        return RDD(self.context, [[x for x in part if rng.random() < fraction] for part in self._partitions])

    def _byKey(self, numPartitions, partitionFunc):
        n = numPartitions or len(self._partitions)
        buckets = [{} for _ in range(n)]
        for part in self._partitions:
            for key, value in _shuffled(part):
                buckets[partitionFunc(key) % n].setdefault(key, []).append(value)
        return buckets

    def groupByKey(self, numPartitions=None, partitionFunc=hash):
        buckets = self._byKey(numPartitions, _shipped(partitionFunc))
        return RDD(self.context, [list(bucket.items()) for bucket in buckets])

    def reduceByKey(self, func, numPartitions=None, partitionFunc=hash):
        func = _shipped(func)
        out = []
        for bucket in self._byKey(numPartitions, partitionFunc):
            part = []
            for key, values in bucket.items():
                total = values[0]
                for value in values[1:]:
                    total = func(total, value)
                part.append((key, total))
            out.append(part)
        return RDD(self.context, out)

    def persist(self, storageLevel=None):
        return self

    def cache(self):
        return self

    def unpersist(self, blocking=False):
        return self

    # ---- actions
    def collect(self):
        return _shuffled([x for part in self._partitions for x in part])

    def take(self, num):
        return self.collect()[:num]

    def first(self):
        return self.collect()[0]

    def collectAsMap(self):
        return dict(self.collect())

    def count(self):
        return sum(len(part) for part in self._partitions)

    def isEmpty(self):
        return self.count() == 0

    def getNumPartitions(self):
        return len(self._partitions)

    def glom(self):
        return RDD(self.context, [[list(part)] for part in self._partitions])

    def saveAsTextFile(self, path, compressionCodecClass=None):
        path = _local(path)
        if os.path.exists(path):
            raise IOError("Output directory %s already exists" % path)
        os.makedirs(path)
        for k, part in enumerate(self._partitions):
            with open(os.path.join(path, 'part-%05d' % k), 'w', encoding='utf-8') as handle:
                for x in part:
                    handle.write(str(x) + '\n')
        open(os.path.join(path, '_SUCCESS'), 'w').close()

    def saveAsPickleFile(self, path, batchSize=10):
        path = _local(path)
        if os.path.exists(path):
            raise IOError("Output directory %s already exists" % path)
        os.makedirs(path)
        for k, part in enumerate(self._partitions):
            with open(os.path.join(path, 'part-%05d' % k), 'wb') as handle:
                handle.write(b'SEQ')
                pickle.dump(list(part), handle)
        open(os.path.join(path, '_SUCCESS'), 'w').close()


# ---------------------------------------------------------------------------------------------------------------------
# pyspark.sql, backed by pyarrow
# ---------------------------------------------------------------------------------------------------------------------

class DataType:
    pass


class StringType(DataType):
    pass


class LongType(DataType):
    pass


class DoubleType(DataType):
    pass


class ArrayType(DataType):
    def __init__(self, elementType=None, containsNull=True):
        self.elementType = elementType


class StructField:
    def __init__(self, name, dataType, nullable=True):
        self.name = name
        self.dataType = dataType


class StructType:
    def __init__(self, fields=None):
        self.fields = list(fields or [])


class DataFrame:
    def __init__(self, context, names, rows, listColumns=()):
        self._context = context
        self.columns = list(names)
        self._rows = [tuple(row) for row in rows]
        self._listColumns = set(listColumns)

    @property
    def schema(self):
        return StructType([StructField(name, ArrayType(StringType()) if name in self._listColumns else StringType())
                           for name in self.columns])

    def select(self, *names):
        index = [self.columns.index(name) for name in names]
        return DataFrame(self._context, names, [[row[k] for k in index] for row in self._rows],
                         self._listColumns & set(names))

    @property
    def rdd(self):
        return RDD(self._context, _split(self._rows, 2))

    def collect(self):
        return list(self._rows)

    def count(self):
        return len(self._rows)

    @property
    def write(self):
        return _Writer(self)


def _fromArrow(context, table):
    import pyarrow as pa
    lists = {f.name for f in table.schema if pa.types.is_list(f.type) or pa.types.is_large_list(f.type)}
    columns = [table.column(name).to_pylist() for name in table.column_names]
    return DataFrame(context, table.column_names, zip(*columns) if columns else [], lists)


class _Reader:
    def __init__(self, context):
        self._context = context

    def parquet(self, path):
        import pyarrow as pa
        import pyarrow.parquet as pq
        return _fromArrow(self._context, pa.concat_tables([pq.read_table(f) for f in _dataFiles(path)]))

    def orc(self, path):
        import pyarrow as pa
        import pyarrow.orc as orc
        return _fromArrow(self._context, pa.concat_tables([orc.read_table(f) for f in _dataFiles(path)]))


class _Writer:
    def __init__(self, frame):
        self._frame = frame

    def _table(self):
        import pyarrow as pa
        frame = self._frame
        return pa.table({name: [row[k] for row in frame._rows] for k, name in enumerate(frame.columns)})

    def _directory(self, path):
        path = _local(path)
        if os.path.exists(path):
            raise IOError("path %s already exists" % path)
        os.makedirs(path)

    def parquet(self, path):
        import pyarrow.parquet as pq
        self._directory(path)
        pq.write_table(self._table(), os.path.join(_local(path), 'part-00000.parquet'))

    def orc(self, path):
        import pyarrow.orc as orc
        self._directory(path)
        orc.write_table(self._table(), os.path.join(_local(path), 'part-00000.orc'))


class _Builder:
    def getOrCreate(self):
        return SparkSession(SparkContext.getOrCreate())

    def appName(self, name):
        return self

    def master(self, name):
        return self

    def config(self, *args, **kwargs):
        return self


class SparkSession:
    builder = _Builder()

    def __init__(self, context):
        self.sparkContext = context

    @property
    def read(self):
        return _Reader(self.sparkContext)

    def createDataFrame(self, data, schema=None):
        rows = data.collect() if isinstance(data, RDD) else list(data)
        names = [f.name for f in schema.fields]
        lists = {f.name for f in schema.fields if isinstance(f.dataType, ArrayType)}
        return DataFrame(self.sparkContext, names, rows, lists)


def install(force=False):
    """
    Registers the stand-in as the module pyspark, unless PySpark itself can be imported (force=True: always, e.g. when
    PySpark is installed but no Java runtime is). Returns True if the stand-in is in use.
    """
    if 'pyspark' in sys.modules:
        return getattr(sys.modules['pyspark'], '_isStandIn', False)
    if not force:
        try:
            import pyspark                                       # noqa: F401
            return False
        except ImportError:
            pass
    root = types.ModuleType('pyspark')
    root._isStandIn = True
    root.SparkContext, root.SparkConf, root.StorageLevel, root.RDD = SparkContext, SparkConf, StorageLevel, RDD
    root.__path__ = []
    accumulators = types.ModuleType('pyspark.accumulators')
    accumulators.AccumulatorParam = AccumulatorParam
    sql = types.ModuleType('pyspark.sql')
    sql.SparkSession, sql.DataFrame = SparkSession, DataFrame
    sql.__path__ = []
    sqlTypes = types.ModuleType('pyspark.sql.types')
    for cls in (StructType, StructField, ArrayType, StringType, DoubleType, LongType):
        setattr(sqlTypes, cls.__name__, cls)
    root.accumulators, root.sql, sql.types = accumulators, sql, sqlTypes
    sys.modules.update({'pyspark': root, 'pyspark.accumulators': accumulators, 'pyspark.sql': sql,
                        'pyspark.sql.types': sqlTypes})
    return True
