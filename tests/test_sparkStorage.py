"""
PAMI/_sparkStorage.py: the storage systems of the Spark algorithms (HDFS, Amazon S3, Azure, Google Cloud Storage and
other object stores). These tests need neither Spark nor a network: Spark is replaced by small fakes.
"""

import sys
import types

import pytest

from PAMI import _sparkStorage as storage

HADOOP_35 = ['hadoop-client-api-3.5.0.jar', 'hadoop-client-runtime-3.5.0.jar', 'spark-core_2.13-4.3.0.jar']
HADOOP_33 = ['hadoop-client-api-3.3.4.jar', 'hadoop-client-runtime-3.3.4.jar']


def test_schemes_and_local_paths():
    assert storage.scheme('/data/db.csv') == '' and storage.scheme('db.csv') == ''
    assert storage.scheme('S3A://bucket/db.csv') == 's3a'
    assert storage.scheme('abfss://container@account.dfs.core.windows.net/db.parquet') == 'abfss'
    assert storage.scheme('gcs://bucket/db.csv') == 'gs'
    assert storage.scheme(None) == '' and storage.scheme('a b://x') == ''
    for path in ('hdfs://namenode:8020/db.csv', 's3a://b/db.csv', 's3://b/db.csv', 'gs://b/db.csv', 'oss://b/db.csv',
                 'abfs://c@a.dfs.core.windows.net/db.csv', 'wasbs://c@a.blob.core.windows.net/db.csv',
                 'cosn://b/db.csv', 'obs://b/db.csv', 'tos://b/db.csv'):
        assert storage.isRemote(path), path
    for path in ('/data/db.csv', 'file:///data/db.csv', 'relative/db.csv', 'C:\\data\\db.csv'):
        assert not storage.isRemote(path), path
    assert storage.localPath('file:///data/db.csv') == '/data/db.csv'
    assert storage.normalize('gcs://bucket/a/b.csv') == 'gs://bucket/a/b.csv'
    assert storage.normalize('s3://bucket/a.csv') == 's3://bucket/a.csv'
    assert storage.normalize('/data/db.csv') == '/data/db.csv' and storage.normalize(None) is None


def test_hadoop_version_from_the_jars_of_spark():
    assert storage.hadoopVersion(HADOOP_35) == '3.5.0'
    assert storage.hadoopVersion(['hadoop-common-3.3.6.jar']) == '3.3.6'
    assert storage.hadoopVersion(['hadoop-client-api-3.4.1-amzn-2.jar']) == '3.4.1'
    assert storage.hadoopVersion(['spark-core_2.13-4.3.0.jar']) is None


@pytest.mark.parametrize('path,package', [
    ('s3a://bucket/db.csv', 'org.apache.hadoop:hadoop-aws:3.5.0'),
    ('s3://bucket/db.csv', 'org.apache.hadoop:hadoop-aws:3.5.0'),
    ('abfss://c@a.dfs.core.windows.net/db.csv', 'org.apache.hadoop:hadoop-azure:3.5.0'),
    ('wasbs://c@a.blob.core.windows.net/db.csv', 'org.apache.hadoop:hadoop-azure:3.5.0'),
    ('gs://bucket/db.csv', 'org.apache.hadoop:hadoop-gcp:3.5.0'),
    ('gcs://bucket/db.csv', 'org.apache.hadoop:hadoop-gcp:3.5.0'),
    ('oss://bucket/db.csv', 'org.apache.hadoop:hadoop-aliyun:3.5.0'),
    ('cosn://bucket/db.csv', 'org.apache.hadoop:hadoop-cos:3.5.0'),
    ('obs://bucket/db.csv', 'org.apache.hadoop:hadoop-huaweicloud:3.5.0'),
    ('tos://bucket/db.csv', 'org.apache.hadoop:hadoop-tos:3.5.0'),
])
def test_connector_of_every_storage_system(path, package):
    assert storage.connectorPackages([path], HADOOP_35) == [package]


def test_connectors_are_requested_only_when_needed():
    # local files and HDFS are built into Spark
    assert storage.connectorPackages(['/data/db.csv', 'file:///db.csv', 'hdfs://nn/db.csv'], HADOOP_35) == []
    # one package per connector, in the version of the Hadoop of this Spark
    paths = ['s3a://in/db.csv', 's3a://out/patterns', 'abfss://c@a.dfs.core.windows.net/x']
    assert storage.connectorPackages(paths, HADOOP_33) == ['org.apache.hadoop:hadoop-aws:3.3.4',
                                                           'org.apache.hadoop:hadoop-azure:3.3.4']
    # a connector that is installed is not requested again
    assert storage.connectorPackages(['s3a://b/db.csv'], HADOOP_35 + ['hadoop-aws-3.5.0.jar']) == []
    assert storage.connectorPackages(['gs://b/db.csv'], HADOOP_35 + ['gcs-connector-4.0.12-shaded.jar']) == []
    # Hadoop has its own Google Cloud Storage connector since 3.5 only: nothing is guessed for an older Hadoop
    assert storage.connectorPackages(['gs://b/db.csv'], HADOOP_33) == []
    assert storage.connectorPackages(['obs://b/db.csv'], HADOOP_33) == []
    # without a known Hadoop version, and for an unknown scheme, nothing is requested
    assert storage.connectorPackages(['s3a://b/db.csv'], ['spark-core_2.13-4.3.0.jar']) == []
    assert storage.connectorPackages(['dbfs://x/db.csv'], HADOOP_35) == []


def test_fs_keys_of_sparkConf_are_hadoop_settings():
    settings = storage._settings({'fs.s3a.endpoint': 'https://minio:9000', 'fs.s3a.path.style.access': True,
                                  'spark.executor.memory': '4g', 'spark.hadoop.fs.s3a.connection.maximum': 64})
    assert settings == {'spark.hadoop.fs.s3a.endpoint': 'https://minio:9000',
                        'spark.hadoop.fs.s3a.path.style.access': 'true', 'spark.executor.memory': '4g',
                        'spark.hadoop.fs.s3a.connection.maximum': '64'}
    assert storage._settings(None) == {}


# ---------------------------------------------------------------------------------------------------------------------
# fakes of the SparkContext
# ---------------------------------------------------------------------------------------------------------------------

class Configuration:
    def __init__(self, values=None, loadable=()):
        self.values = dict(values or {})
        self.loadable = set(loadable)

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value):
        self.values[key] = value

    def getClassByNameOrNull(self, name):
        return name if name in self.loadable else None


class Context:
    """A SparkContext whose Hadoop knows the file systems of `schemes`."""

    def __init__(self, configuration=None, schemes=('file', 'hdfs'), conf=None):
        self.configuration = configuration or Configuration()
        self.conf = conf
        self.stopped = False
        self.moved = []
        outer = self

        class Path:
            def __init__(self, name):
                self.name = name

            def getFileSystem(self, hadoopConfiguration):
                scheme = self.name.split('://', 1)[0] if '://' in self.name else 'file'
                registered = hadoopConfiguration.get('fs.%s.impl' % scheme) is not None
                if scheme not in schemes and not registered:
                    raise Exception('org.apache.hadoop.fs.UnsupportedFileSystemException: No FileSystem for scheme '
                                    '"%s"' % scheme)
                return outer

        fs = types.SimpleNamespace(Path=Path)
        self._jvm = types.SimpleNamespace(org=types.SimpleNamespace(apache=types.SimpleNamespace(
            hadoop=types.SimpleNamespace(fs=fs))))
        self._jsc = types.SimpleNamespace(hadoopConfiguration=lambda: self.configuration)

    # the calls of Hadoop's FileSystem that uploadFile uses
    def exists(self, path):
        return False

    def copyFromLocalFile(self, deleteSource, overwrite, source, target):
        self.moved.append((source.name, target.name))

    def stop(self):
        self.stopped = True


def test_registration_of_file_systems_that_do_not_register_themselves():
    oss = 'org.apache.hadoop.fs.aliyun.oss.AliyunOSSFileSystem'
    s3a = 'org.apache.hadoop.fs.s3a.S3AFileSystem'
    gcp = 'org.apache.hadoop.fs.gs.GoogleHadoopFileSystem'
    google = 'com.google.cloud.hadoop.fs.gcs.GoogleHadoopFileSystem'
    sc = Context(Configuration(loadable={oss, s3a, gcp, 'org.apache.hadoop.fs.gs.Gs'}), schemes=('file', 'hdfs', 's3a'))
    storage.prepare(sc, ['oss://bucket/db.csv', 's3://bucket/db.csv', 's3a://bucket/x', 'gs://bucket/y', '/local'])
    values = sc.configuration.values
    assert values['fs.oss.impl'] == oss
    assert values['fs.s3.impl'] == s3a                    # s3:// is read with S3A when nothing else is configured
    assert values['fs.gs.impl'] == gcp and values['fs.AbstractFileSystem.gs.impl'] == 'org.apache.hadoop.fs.gs.Gs'
    # the connector of Google is preferred when both can be loaded, and an existing setting is never changed
    both = Context(Configuration(loadable={gcp, google}))
    storage.prepare(both, ['gs://bucket/y'])
    assert both.configuration.values['fs.gs.impl'] == google
    emr = Context(Configuration({'fs.s3.impl': 'com.amazon.ws.emr.hadoop.fs.EmrFileSystem'}, loadable={s3a}))
    storage.prepare(emr, ['s3://bucket/db.csv'])
    assert emr.configuration.values['fs.s3.impl'] == 'com.amazon.ws.emr.hadoop.fs.EmrFileSystem'


def test_hadoop_settings_are_applied_to_a_running_context():
    sc = Context(schemes=('file', 's3a'))
    storage.prepare(sc, ['s3a://bucket/db.csv'], storage._settings({'fs.s3a.endpoint': 'https://minio:9000',
                                                                   'spark.executor.memory': '4g'}))
    assert sc.configuration.values == {'fs.s3a.endpoint': 'https://minio:9000'}


def test_missing_connector_is_explained(monkeypatch):
    monkeypatch.setattr(storage, '_jarNames', lambda directory=None: HADOOP_35)
    sc = Context()
    with pytest.raises(RuntimeError) as error:
        storage.prepare(sc, ['s3a://bucket/db.csv'])
    message = str(error.value)
    assert "no connector for 's3a://'" in message and 'org.apache.hadoop:hadoop-aws:3.5.0' in message
    assert 'spark.jars.packages' in message
    with pytest.raises(RuntimeError, match='hadoop-gcp:3.5.0.*gcs-connector'):
        storage.fileSystem(sc, 'gs://bucket/db.csv')
    with pytest.raises(RuntimeError, match="no file system for 'ceph://'"):
        storage.fileSystem(sc, 'ceph://bucket/db.csv')
    assert storage.fileSystem(sc, 'hdfs://namenode/db.csv')[0] is sc          # built in: no error


# ---------------------------------------------------------------------------------------------------------------------
# starting Spark
# ---------------------------------------------------------------------------------------------------------------------

@pytest.fixture
def spark(monkeypatch):
    """A module pyspark in which no context is active; starting one records its settings."""
    class SparkConf:
        def __init__(self):
            self.values = {}

        def setAppName(self, name):
            return self.set('spark.app.name', name)

        def set(self, key, value):
            self.values[key] = value
            return self

        def setIfMissing(self, key, value):
            self.values.setdefault(key, value)
            return self

        def get(self, key, default=None):
            return self.values.get(key, default)

    class SparkContext:
        _active_spark_context = None
        _gateway = None
        schemes = ('file', 'hdfs', 's3a', 'abfss', 'gs')

        @classmethod
        def getOrCreate(cls, conf=None):
            hadoop = {k[len('spark.hadoop.'):]: v for k, v in conf.values.items() if k.startswith('spark.hadoop.')}
            cls._active_spark_context = Context(Configuration(hadoop), cls.schemes, conf)
            return cls._active_spark_context

    module = types.ModuleType('pyspark')
    module.SparkConf, module.SparkContext = SparkConf, SparkContext
    monkeypatch.setitem(sys.modules, 'pyspark', module)
    monkeypatch.setattr(storage, '_jarNames', lambda directory=None: HADOOP_35)
    monkeypatch.setattr(storage, '_managedInstallation', lambda: False)
    monkeypatch.delenv('PAMI_SPARK_PACKAGES', raising=False)
    monkeypatch.delenv('PYSPARK_GATEWAY_PORT', raising=False)
    return module


def test_new_context_gets_the_connectors_of_its_paths(spark, capsys):
    paths = ['s3a://in/db.parquet', 'abfss://c@a.dfs.core.windows.net/out', '/local/file']
    sc, created = storage.sparkContext('miner', 4, paths, {'fs.s3a.endpoint.region': 'eu-west-1'})
    assert created
    values = sc.conf.values
    assert values['spark.master'] == 'local[4]' and values['spark.app.name'] == 'miner'
    assert values['spark.jars.packages'] == 'org.apache.hadoop:hadoop-aws:3.5.0,org.apache.hadoop:hadoop-azure:3.5.0'
    assert values['spark.hadoop.fs.s3a.endpoint.region'] == 'eu-west-1'
    out = capsys.readouterr().out
    assert 'hadoop-aws:3.5.0' in out and 's3a://' in out and 'eu-west-1' not in out
    # the context is active now: it is used as it is
    again, created = storage.sparkContext('other', 2, ['s3a://in/x'], {'fs.s3a.connection.maximum': 32})
    assert again is sc and not created and sc.configuration.values['fs.s3a.connection.maximum'] == '32'


def test_local_and_hdfs_paths_start_spark_without_packages(spark, capsys):
    sc, created = storage.sparkContext('miner', None, ['/data/db.csv', 'hdfs://namenode:8020/data/db.csv'])
    assert created and 'spark.jars.packages' not in sc.conf.values and sc.conf.values['spark.master'] == 'local[*]'
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize('case', ['user packages', 'user jars', 'switched off', 'java is running', 'spark-submit',
                                  'managed cluster', 'configured master'])
def test_nothing_is_requested_when_the_user_or_the_platform_manages_the_class_path(spark, monkeypatch, case):
    sparkConf = {}
    if case == 'user packages':
        sparkConf = {'spark.jars.packages': 'org.example:connector:1.0'}
    elif case == 'user jars':
        sparkConf = {'spark.jars': '/opt/jars/hadoop-aws.jar'}
    elif case == 'switched off':
        monkeypatch.setenv('PAMI_SPARK_PACKAGES', 'off')
    elif case == 'java is running':
        monkeypatch.setattr(spark.SparkContext, '_gateway', object())
    elif case == 'spark-submit':
        monkeypatch.setenv('PYSPARK_GATEWAY_PORT', '25333')
    elif case == 'managed cluster':
        monkeypatch.setattr(storage, '_managedInstallation', lambda: True)
    elif case == 'configured master':
        sparkConf = {'spark.master': 'yarn'}
    sc, _ = storage.sparkContext('miner', 4, ['s3a://in/db.csv'], sparkConf)
    packages = sc.conf.values.get('spark.jars.packages')
    if case == 'configured master':
        assert sc.conf.values['spark.master'] == 'yarn' and packages == 'org.apache.hadoop:hadoop-aws:3.5.0'
    elif case == 'user packages':
        assert packages == 'org.example:connector:1.0'
    else:
        assert packages is None


def test_saveRemote_writes_locally_and_moves_the_file(spark, tmp_path):
    written = []

    def saveLocal(name):
        written.append(name)
        open(name, 'w').write('a\tb:3\n')

    storage.saveRemote(saveLocal, 'gcs://bucket/out/patterns.csv', 'miner')
    sc = spark.SparkContext._active_spark_context
    assert sc.moved == [(written[0], 'gs://bucket/out/patterns.csv')]
    assert written[0].endswith('patterns.csv') and sc.stopped, "a context started for the transfer is stopped"
    # an active context of the user is used and kept
    sc.stopped = False
    storage.saveRemote(saveLocal, 's3a://bucket/patterns.csv')
    assert sc.moved[-1][1] == 's3a://bucket/patterns.csv' and not sc.stopped


def test_managed_installation_is_recognised(tmp_path, monkeypatch):
    monkeypatch.delenv('SPARK_HOME', raising=False)
    monkeypatch.setenv('SPARK_CONF_DIR', str(tmp_path))
    assert not storage._managedInstallation()
    (tmp_path / 'spark-defaults.conf').write_text('spark.eventLog.enabled true\n')
    assert not storage._managedInstallation()
    (tmp_path / 'spark-defaults.conf').write_text('spark.driver.extraClassPath /usr/lib/hadoop/*\n')
    assert storage._managedInstallation()
