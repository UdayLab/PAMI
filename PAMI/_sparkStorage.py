# Storage systems for the Apache Spark algorithms of PAMI.
#
# A Spark algorithm of PAMI reads its database and writes its patterns through Hadoop's FileSystem interface, so a
# path may name a file of any system that Hadoop can reach:
#
#   local files                   /data/db.csv   file:///data/db.csv
#   HDFS                          hdfs://namenode:8020/data/db.csv        (also webhdfs://, viewfs://)
#   Amazon S3                     s3a://bucket/data/db.csv                (s3:// and s3n:// are read with S3A too)
#   S3-compatible stores          s3a://bucket/...  with the endpoint of the store (MinIO, Ceph, Cloudflare R2,
#                                 DigitalOcean Spaces, Wasabi, Backblaze B2, IBM Cloud Object Storage, ...)
#   Azure Data Lake Storage Gen2  abfss://container@account.dfs.core.windows.net/data/db.csv     (also abfs://)
#   Azure Blob Storage            wasbs://container@account.blob.core.windows.net/data/db.csv    (also wasb://)
#   Google Cloud Storage          gs://bucket/data/db.csv                 (gcs:// is accepted and read as gs://)
#   Alibaba Cloud OSS             oss://bucket/data/db.csv
#   Tencent Cloud COS             cosn://bucket/data/db.csv
#   Huawei Cloud OBS              obs://bucket/data/db.csv
#   Volcano Engine TOS            tos://bucket/data/db.csv
#
# Three things are needed to reach an object store, and this module takes care of the first two:
#
# 1. The connector (a jar of Hadoop). Managed clusters (Amazon EMR, Databricks, Google Dataproc, Azure Synapse and
#    HDInsight, ...) have theirs installed. A plain installation of PySpark (pip install pyspark) has none, so when an
#    algorithm starts Spark itself and a path needs a connector that is not installed, the connector of the Hadoop
#    version of this Spark is requested from Maven Central (spark.jars.packages; it is downloaded once and cached).
#    Set the environment variable PAMI_SPARK_PACKAGES=off, or give spark.jars / spark.jars.packages yourself, to
#    turn this off. A connector can only be added when Spark starts: if a SparkContext (or its Java process) is
#    already running without it, the error message says which package to start Spark with.
# 2. The registration of the file system. Some connectors must be named in the Hadoop configuration (fs.oss.impl,
#    fs.cosn.impl, fs.obs.impl, fs.tos.impl, fs.gs.impl; and fs.s3.impl for s3:// paths outside EMR). A setting that
#    is missing is added when the class of the connector can be loaded; an existing setting is never changed.
# 3. The credentials. They are yours to configure, and they should not be written into a program: use the mechanism
#    of the platform (an instance or pod role on AWS, a managed identity on Azure, a service account on Google
#    Cloud, the environment variables AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY, or core-site.xml). Settings that
#    cannot be given that way (the endpoint of an S3-compatible store, the name of a credentials provider, ...) can
#    be passed to an algorithm as sparkConf, a dict of Spark settings; a key that starts with "fs." is a Hadoop
#    setting. The values of sparkConf are never printed.
#
# The module needs only the Python standard library to be imported; PySpark is imported when a function needs it.

__copyright__ = """
Copyright (C)  2021 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU Affero General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU Affero General Public License for more details.

     You should have received a copy of the GNU Affero General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import os as _os
import re as _re

# schemes that are written differently elsewhere (fsspec, gsutil) -> the scheme of Hadoop
_aliases = {'gcs': 'gs'}

# The connectors of Apache Hadoop: Maven artifact org.apache.hadoop:<artifact>:<version of Hadoop>, the first version
# of Hadoop that has the artifact, and the names of jars that show that a connector is installed.
_connectors = {
    'aws': {'name': 'Amazon S3 and S3-compatible stores', 'artifact': 'hadoop-aws', 'since': (3, 0),
            'jars': ('hadoop-aws-', 'emrfs-')},
    'azure': {'name': 'Azure Data Lake Storage Gen2 and Azure Blob Storage', 'artifact': 'hadoop-azure',
              'since': (3, 0), 'jars': ('hadoop-azure-',)},
    'google': {'name': 'Google Cloud Storage', 'artifact': 'hadoop-gcp', 'since': (3, 5),
               'jars': ('hadoop-gcp-', 'gcs-connector-'),
               'alternative': 'com.google.cloud.bigdataoss:gcs-connector (the connector of Google; choose the '
                              'version for your Hadoop)'},
    'aliyun': {'name': 'Alibaba Cloud OSS', 'artifact': 'hadoop-aliyun', 'since': (3, 0),
               'jars': ('hadoop-aliyun-',)},
    'tencent': {'name': 'Tencent Cloud COS', 'artifact': 'hadoop-cos', 'since': (3, 3), 'jars': ('hadoop-cos-',)},
    'huawei': {'name': 'Huawei Cloud OBS', 'artifact': 'hadoop-huaweicloud', 'since': (3, 4),
               'jars': ('hadoop-huaweicloud-',)},
    'volcano': {'name': 'Volcano Engine TOS', 'artifact': 'hadoop-tos', 'since': (3, 5), 'jars': ('hadoop-tos-',)},
}

# scheme -> (connector, classes of the FileSystem, classes of the AbstractFileSystem). Where a scheme has two
# classes, the first one that can be loaded is used.
_schemes = {
    's3a': ('aws', ('org.apache.hadoop.fs.s3a.S3AFileSystem',), ('org.apache.hadoop.fs.s3a.S3A',)),
    's3': ('aws', ('org.apache.hadoop.fs.s3a.S3AFileSystem',), ('org.apache.hadoop.fs.s3a.S3A',)),
    's3n': ('aws', ('org.apache.hadoop.fs.s3a.S3AFileSystem',), ('org.apache.hadoop.fs.s3a.S3A',)),
    'abfs': ('azure', ('org.apache.hadoop.fs.azurebfs.AzureBlobFileSystem',), ('org.apache.hadoop.fs.azurebfs.Abfs',)),
    'abfss': ('azure', ('org.apache.hadoop.fs.azurebfs.SecureAzureBlobFileSystem',),
              ('org.apache.hadoop.fs.azurebfs.Abfss',)),
    'wasb': ('azure', ('org.apache.hadoop.fs.azure.NativeAzureFileSystem',), ('org.apache.hadoop.fs.azure.Wasb',)),
    'wasbs': ('azure', ('org.apache.hadoop.fs.azure.NativeAzureFileSystem$Secure',),
              ('org.apache.hadoop.fs.azure.Wasbs',)),
    'gs': ('google', ('com.google.cloud.hadoop.fs.gcs.GoogleHadoopFileSystem',
                      'org.apache.hadoop.fs.gs.GoogleHadoopFileSystem'),
           ('com.google.cloud.hadoop.fs.gcs.GoogleHadoopFS', 'org.apache.hadoop.fs.gs.Gs')),
    'oss': ('aliyun', ('org.apache.hadoop.fs.aliyun.oss.AliyunOSSFileSystem',),
            ('org.apache.hadoop.fs.aliyun.oss.OSS',)),
    'cosn': ('tencent', ('org.apache.hadoop.fs.cosn.CosNFileSystem', 'org.apache.hadoop.fs.CosFileSystem'),
             ('org.apache.hadoop.fs.cosn.CosN', 'org.apache.hadoop.fs.CosN')),
    'obs': ('huawei', ('org.apache.hadoop.fs.obs.OBSFileSystem',), ('org.apache.hadoop.fs.obs.OBS',)),
    'tos': ('volcano', ('org.apache.hadoop.fs.tosfs.TosFileSystem',), ('org.apache.hadoop.fs.tosfs.TosFS',)),
}


# ----------------------------------------------------------------------------------------------------------------------
# paths
# ----------------------------------------------------------------------------------------------------------------------

def scheme(path):
    """The scheme of a path in lower case ('s3a', 'hdfs', ...); '' for a path of the local file system."""
    if not isinstance(path, str) or '://' not in path:
        return ''
    name = path.split('://', 1)[0].lower()
    return _aliases.get(name, name) if _re.fullmatch(r'[a-z][a-z0-9+.\-]*', name) else ''


def isRemote(path):
    """True for a path of HDFS or of an object store; False for a local path (with or without file://)."""
    return scheme(path) not in ('', 'file')


def localPath(path):
    """A local path without its file:// prefix."""
    return path[len('file://'):] if path.startswith('file://') else path


def normalize(path):
    """The path as Hadoop names it: gcs://bucket/... becomes gs://bucket/... . Other paths are returned as they are."""
    if isinstance(path, str) and '://' in path:
        name, rest = path.split('://', 1)
        if name.lower() in _aliases:
            return _aliases[name.lower()] + '://' + rest
    return path


# ----------------------------------------------------------------------------------------------------------------------
# connectors
# ----------------------------------------------------------------------------------------------------------------------

def _jarsDirectory():
    """The directory with the jars of Spark: $SPARK_HOME/jars, or the jars of a pip-installed PySpark."""
    home = _os.environ.get('SPARK_HOME')
    if home and _os.path.isdir(_os.path.join(home, 'jars')):
        return _os.path.join(home, 'jars')
    try:
        import pyspark as _pyspark
        directory = _os.path.join(_os.path.dirname(_os.path.abspath(_pyspark.__file__)), 'jars')
        return directory if _os.path.isdir(directory) else None
    except Exception:
        return None


def _jarNames(directory=None):
    directory = directory or _jarsDirectory()
    try:
        return sorted(_os.listdir(directory)) if directory else []
    except OSError:
        return []


def hadoopVersion(jars=None):
    """The version of the Hadoop client of this Spark, e.g. '3.5.0', from the names of its jars (None if unknown)."""
    for name in (_jarNames() if jars is None else jars):
        found = _re.match(r'hadoop-(?:client-api|client-runtime|common)-(\d+\.\d+\.\d+)(?:[.\-][\w.\-]+)?\.jar$', name)
        if found:
            return found.group(1)
    return None


def connectorPackages(paths, jars=None):
    """
    The Maven coordinates of the connectors that the paths need and that are not among the jars of Spark.

    :param paths: file names; paths of the local file system and of HDFS need no connector
    :param jars: names of the jars of Spark (default: the jars of this installation)
    :return: list of coordinates, e.g. ['org.apache.hadoop:hadoop-aws:3.5.0']
    """
    jars = _jarNames() if jars is None else list(jars)
    version = hadoopVersion(jars)
    if version is None:
        return []
    number = tuple(int(part) for part in version.split('.')[:2])
    packages = []
    for path in paths:
        entry = _schemes.get(scheme(path))
        if entry is None:
            continue
        connector = _connectors[entry[0]]
        if number < connector['since'] or any(name.startswith(connector['jars']) for name in jars):
            continue
        package = 'org.apache.hadoop:%s:%s' % (connector['artifact'], version)
        if package not in packages:
            packages.append(package)
    return packages


def _managedInstallation():
    """True when Spark has a spark-defaults.conf that manages the class path (a cluster installation)."""
    directories = [_os.environ.get('SPARK_CONF_DIR')]
    if _os.environ.get('SPARK_HOME'):
        directories.append(_os.path.join(_os.environ['SPARK_HOME'], 'conf'))
    for directory in directories:
        name = _os.path.join(directory, 'spark-defaults.conf') if directory else None
        if name and _os.path.isfile(name):
            try:
                with open(name, encoding='utf-8-sig') as handle:
                    text = handle.read()
            except OSError:
                continue
            if 'extraClassPath' in text or 'spark.jars' in text:
                return True
    return False


def _help(path):
    """What to do when Spark has no file system for the scheme of a path."""
    name = scheme(path)
    entry = _schemes.get(name)
    if entry is None:
        return ("Spark has no file system for '%s://' paths. Start Spark with the Hadoop connector of this storage "
                "system (spark.jars.packages) and name its class in the Hadoop setting fs.%s.impl." % (name, name))
    connector = _connectors[entry[0]]
    version = hadoopVersion() or '<version of your Hadoop>'
    package = 'org.apache.hadoop:%s:%s' % (connector['artifact'], version)
    text = ("Spark has no connector for '%s://' paths (%s). A connector can only be added when Spark starts. Start "
            "a new Python process and either let the algorithm start Spark itself, or start Spark with the package "
            "%s, e.g. sparkConf={'spark.jars.packages': '%s'} or spark-submit --packages %s."
            % (name, connector['name'], package, package, package))
    if connector.get('alternative'):
        text += " Another connector for this system: %s." % connector['alternative']
    return text


# ----------------------------------------------------------------------------------------------------------------------
# the SparkContext
# ----------------------------------------------------------------------------------------------------------------------

def _settings(sparkConf):
    """sparkConf as Spark settings: a key that starts with 'fs.' is a Hadoop setting (spark.hadoop.fs. ...)."""
    out = {}
    for key, value in dict(sparkConf or {}).items():
        key = str(key)
        if isinstance(value, bool):
            value = 'true' if value else 'false'
        out['spark.hadoop.' + key if key.startswith('fs.') else key] = str(value)
    return out


def sparkContext(appName, numWorkers=None, paths=(), sparkConf=None):
    """
    The active SparkContext, or a new one that can reach the given paths.

    A new context gets the settings of sparkConf, the master local[numWorkers] unless a master is configured
    (spark-submit, sparkConf or spark-defaults.conf), and the connectors that the paths need and Spark does not have.
    An active context is used as it is; only the Hadoop settings of sparkConf are applied to it.

    :param appName: name of the application, for a new context
    :param numWorkers: number of local cores when no master is configured (None: all cores)
    :param paths: the files that will be read or written
    :param sparkConf: dict of Spark settings; a key that starts with 'fs.' is a Hadoop setting
    :return: (SparkContext, True if this call created it)
    """
    from pyspark import SparkConf, SparkContext
    settings = _settings(sparkConf)
    paths = [normalize(path) for path in paths if isinstance(path, str)]
    sc = getattr(SparkContext, '_active_spark_context', None)
    created = sc is None
    if created:
        conf = SparkConf().setAppName(appName)
        for key, value in settings.items():
            conf.set(key, value)
        conf.setIfMissing('spark.master', 'local[%d]' % int(numWorkers) if numWorkers else 'local[*]')
        javaIsRunning = getattr(SparkContext, '_gateway', None) is not None or 'PYSPARK_GATEWAY_PORT' in _os.environ
        automatic = _os.environ.get('PAMI_SPARK_PACKAGES', '').lower() not in ('off', '0', 'false', 'no')
        if automatic and not javaIsRunning and not conf.get('spark.jars.packages', None) \
                and not conf.get('spark.jars', None) and not _managedInstallation():
            packages = connectorPackages(paths)
            if packages:
                conf.set('spark.jars.packages', ','.join(packages))
                print("%s: starting Spark with %s for %s (downloaded once from Maven Central)"
                      % (appName, ', '.join(packages),
                         ', '.join(sorted({scheme(p) + '://' for p in paths if scheme(p) in _schemes}))))
        sc = SparkContext.getOrCreate(conf=conf)
    prepare(sc, paths, settings)
    return sc, created


def prepare(sc, paths=(), settings=None):
    """
    Makes the paths usable in a SparkContext: applies the Hadoop settings (spark.hadoop.*) of `settings`, registers
    the file system of a scheme whose connector is installed but not named in the Hadoop configuration, and checks
    that every path has a file system. A missing connector raises a RuntimeError that says how to add it.
    """
    configuration = sc._jsc.hadoopConfiguration()
    for key, value in (settings or {}).items():
        if key.startswith('spark.hadoop.'):
            configuration.set(key[len('spark.hadoop.'):], value)
    for name in sorted({scheme(path) for path in paths}):
        entry = _schemes.get(name)
        if entry is None:
            continue
        for key, classes in (('fs.%s.impl' % name, entry[1]), ('fs.AbstractFileSystem.%s.impl' % name, entry[2])):
            if configuration.get(key) is None:
                for className in classes:
                    if configuration.getClassByNameOrNull(className) is not None:
                        configuration.set(key, className)
                        break
    checked = set()
    for path in paths:
        if isRemote(path) and scheme(path) not in checked:
            checked.add(scheme(path))
            fileSystem(sc, path)


# ----------------------------------------------------------------------------------------------------------------------
# files, through Hadoop's FileSystem
# ----------------------------------------------------------------------------------------------------------------------

def fileSystem(sc, path):
    """
    Hadoop's FileSystem of a path (local, HDFS or an object store) and the path as a Hadoop Path.
    :raises RuntimeError: when Spark has no connector for the scheme of the path (the message says how to add it)
    """
    target = sc._jvm.org.apache.hadoop.fs.Path(path)
    try:
        return target.getFileSystem(sc._jsc.hadoopConfiguration()), target
    except Exception as error:
        text = str(error)
        if isRemote(path) and ('No FileSystem for scheme' in text or 'ClassNotFoundException' in text
                               or 'NoClassDefFoundError' in text):
            raise RuntimeError(_help(path)) from error
        raise


def deletePath(sc, path):
    """Deletes a file or a directory."""
    fs, target = fileSystem(sc, path)
    if fs.exists(target):
        fs.delete(target, True)


def temporaryFile(name):
    """Name of a file in a new temporary directory of the driver."""
    import tempfile as _tempfile
    return _os.path.join(_tempfile.mkdtemp(prefix='pami-spark-'), _os.path.basename(name.rstrip('/')) or 'file')


def uploadFile(sc, local, remote):
    """Moves a file of the driver to a path of HDFS or of an object store, replacing what is there."""
    fs, target = fileSystem(sc, remote)
    if fs.exists(target):
        fs.delete(target, True)
    fs.copyFromLocalFile(True, True, sc._jvm.org.apache.hadoop.fs.Path(local), target)


def downloadFile(sc, remote):
    """Copies a file of HDFS or of an object store to a temporary file of the driver and returns its name."""
    fs, source = fileSystem(sc, remote)
    local = temporaryFile(remote)
    fs.copyToLocalFile(False, source, sc._jvm.org.apache.hadoop.fs.Path(local), True)
    return local


def saveRemote(saveLocal, outFile, appName='PAMI', sparkConf=None):
    """
    Saves a file on HDFS or in an object store: saveLocal(name) writes it on the driver, and the file is then moved
    to outFile. The active SparkContext is used; without one, a context is started for the transfer and stopped.

    :param saveLocal: function that writes the file with the given local name
    :param outFile: path of HDFS or of an object store
    """
    outFile = normalize(outFile)
    local = temporaryFile(outFile)
    saveLocal(local)
    sc, created = sparkContext(appName, None, [outFile], sparkConf)
    try:
        uploadFile(sc, local, outFile)
    finally:
        if created:
            sc.stop()
