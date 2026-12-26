"""
To run an algorithm of the registry on an example database given in any input form, and to call its output
functions.

The input forms are a file in each of the formats in databases.FORMATS, a URL ('url') and a pandas dataframe
('dataframe'). The output functions are save() in each of the formats in OUTPUT_FORMATS, getPatterns(),
getPatternsAsDataFrame(), printResults(), getMemoryUSS(), getMemoryRSS() and getRuntime().
"""

import contextlib as _contextlib
import functools as _functools
import http.server as _httpServer
import inspect as _inspect
import io as _io
import os as _os
import threading as _threading

from PAMI.extras.inputOutputExamples import databases as _db
from PAMI.extras.inputOutputExamples import registry as _registry

#: the forms in which a database can be given to an algorithm
INPUT_FORMS = _db.FORMATS + ('url', 'dataframe')
#: the formats in which save(outFile, fileFormat) writes the patterns
OUTPUT_FORMATS = ('csv', 'tsv', 'txt', 'parquet', 'feather', 'json', 'jsonl', 'xlsx')
#: the algorithms that find subgraphs; their output functions are save(oFile), which writes a text file, and
#: the function in this dictionary, which returns the subgraphs as text
GRAPH_OUTPUT = {'GSpan': 'getFrequentSubgraphs', 'TKG': 'getKSubgraphs'}


def isGraphMiner(algorithm):
    return algorithm.name in GRAPH_OUTPUT


def inputFormsOf(algorithm):
    """The input forms that apply to the kind of database of the algorithm"""
    if algorithm.kind in _db.TEXT_ONLY_KINDS:
        return ('txt',)
    return INPUT_FORMS


def _acceptsSep(cls):
    try:
        return 'sep' in _inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return False


def construct(algorithm, database, companions, sep=_db.SEP, outputFile=None):
    """
    To create the object of an algorithm

    :param algorithm: an entry of registry.ALGORITHMS
    :param database: the database: a file name, a URL or a dataframe
    :param companions: dictionary from the kind of a second input file (such as 'neighbours') to its name
    :param sep: separator of the values in the text files
    :param outputFile: the file that the algorithms of highUtilityPatternsInStreams write while they run
    :return: the object, ready to mine
    """
    cls = _registry.load(algorithm)
    if algorithm.name == 'PositionMining':
        # PositionMining(minsup, datapath): the minimum support comes first
        return cls(4, database)
    arguments = []
    for argument in algorithm.arguments:
        if argument == '@output':
            arguments.append(outputFile)
        elif argument == '@sep':
            arguments.append(sep)
        elif isinstance(argument, str) and argument.startswith('@'):
            arguments.append(companions[argument[1:]])
        else:
            arguments.append(argument)
    keywords = dict(algorithm.keywords)
    if _acceptsSep(cls) and '@sep' not in algorithm.arguments:
        keywords['sep'] = sep
    return cls(database, *arguments, **keywords)


def mine(obj):
    """To run the mining process of an object, without its messages on the standard output"""
    with _contextlib.redirect_stdout(_io.StringIO()):
        if hasattr(obj, 'mine'):
            obj.mine()
        else:
            obj.startMine()
    return obj


def patterns(obj, algorithm):
    """
    The patterns found by an object, in a form that can be compared between runs: a dictionary from the text of
    a pattern to the text of its value. A graph miner gives its subgraphs as text, which becomes one entry per
    subgraph.
    """
    if isGraphMiner(algorithm):
        text = getattr(obj, GRAPH_OUTPUT[algorithm.name])()
        if not isinstance(text, str):
            text = '\n'.join(map(str, text))
        blocks = [block for block in text.split('t # ') if block.strip()]
        return {block.split('\n', 1)[-1].strip(): block.split('*', 1)[-1].split('\n')[0].strip() for block in blocks}
    found = obj.getPatterns()
    return {str(pattern): str(value) for pattern, value in found.items()}


def inputFor(algorithm, files, form, baseUrl=None):
    """
    The database and the second input files of an algorithm, in an input form

    :param algorithm: an entry of registry.ALGORITHMS
    :param files: dictionary from (kind, format) to a file name, as databases.writeAll returns it
    :param form: an element of INPUT_FORMS
    :param baseUrl: the URL of the folder of the files; needed for the form 'url'
    :return: (database, companions, sep)
    """
    kinds = _registry.companionKinds(algorithm)
    if form == 'dataframe':
        return _db.dataFrame(algorithm.kind), {kind: files[kind, 'txt'] for kind in kinds}, _db.SEP
    if form == 'url':
        def url(kind):
            return baseUrl.rstrip('/') + '/' + _os.path.basename(files[kind, 'txt'])
        return url(algorithm.kind), {kind: url(kind) for kind in kinds}, _db.SEP
    sep = _db.sepOf(form)
    if algorithm.kind in _db.TABLE_KINDS and form != 'csv':
        sep = _db.TABLE_SEP[algorithm.kind] if form in ('txt', 'tsv') else _db.SEP
    return files[algorithm.kind, form], {kind: files[kind, form] for kind in kinds}, sep


def runOn(algorithm, files, form, workFolder, baseUrl=None):
    """
    To run an algorithm on its example database given in an input form

    :return: the object after mining
    """
    database, companions, sep = inputFor(algorithm, files, form, baseUrl)
    stream = _os.path.join(workFolder, '%s-%s-stream.txt' % (algorithm.name, form))
    return mine(construct(algorithm, database, companions, sep, stream))


def outputs(obj, algorithm, folder):
    """
    To call every output function of an object

    :param obj: the object after mining
    :param algorithm: its entry of registry.ALGORITHMS
    :param folder: the folder in which the files of patterns are saved, as patterns.<format>
    :return: dictionary from the name of each output function (and 'save:<format>') to its result; for save,
             the result is the name of the file
    """
    _os.makedirs(folder, exist_ok=True)
    results = {}
    if isGraphMiner(algorithm):
        name = _os.path.join(folder, 'patterns.txt')
        obj.save(name)
        results['save:txt'] = name
        results[GRAPH_OUTPUT[algorithm.name]] = getattr(obj, GRAPH_OUTPUT[algorithm.name])()
    else:
        for fileFormat in OUTPUT_FORMATS:
            name = _os.path.join(folder, 'patterns.' + fileFormat)
            obj.save(name, fileFormat=fileFormat)
            results['save:' + fileFormat] = name
        results['getPatterns'] = obj.getPatterns()
        results['getPatternsAsDataFrame'] = obj.getPatternsAsDataFrame()
        printed = _io.StringIO()
        with _contextlib.redirect_stdout(printed):
            obj.printResults()
        results['printResults'] = printed.getvalue()
    for name in ('getMemoryUSS', 'getMemoryRSS', 'getRuntime'):
        results[name] = getattr(obj, name)()
    return results


class _QuietHandler(_httpServer.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@_contextlib.contextmanager
def serve(folder):
    """
    To serve the files of a folder over HTTP on the local computer, so that the algorithms can read them from a
    URL. It yields the URL of the folder.
    """
    handler = _functools.partial(_QuietHandler, directory=folder)
    server = _httpServer.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = _threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield 'http://127.0.0.1:%d/' % server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


def _limit(seconds, megabytes):
    import resource
    import signal

    def stop(*args):
        raise TimeoutError('no result within %d seconds' % seconds)
    signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    limit = megabytes * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def _describe(error):
    import traceback
    frames = [frame for frame in traceback.extract_tb(error.__traceback__) if 'inputOutputExamples' not in frame.filename]
    where = ' (%s, line %d)' % (_os.path.relpath(frames[-1].filename, _os.path.dirname(_os.path.dirname(
        _os.path.dirname(__file__)))), frames[-1].lineno) if frames else ''
    return '%s: %s%s' % (type(error).__name__, str(error).strip().splitlines()[0][:150] if str(error).strip() else '',
                         where)


def _task(job):
    """
    One run in a fresh process: job is (name of the algorithm, what to do, folder of the files, URL of the folder).
    What to do is an input form, 'twice' (mining the text file twice in the same process) or 'outputs' (calling
    every output function, with the files of patterns saved in <folder>/outputs/<name>).
    """
    import warnings
    warnings.filterwarnings('ignore')
    name, what, folder, baseUrl, seconds, megabytes = job
    try:
        _limit(seconds, megabytes)
        algorithm = _registry.byName()[name]
        files = {(kind, fileFormat): _os.path.join(folder, '%s.%s' % (kind, fileFormat))
                 for kind in [algorithm.kind] + _registry.companionKinds(algorithm) for fileFormat in _db.formatsOf(kind)}
        if what == 'twice':
            first = patterns(runOn(algorithm, files, 'txt', folder), algorithm)
            return name, what, 'ok', (first, patterns(runOn(algorithm, files, 'txt', folder), algorithm))
        if what == 'outputs':
            results = outputs(runOn(algorithm, files, 'txt', folder), algorithm,
                              _os.path.join(folder, 'outputs', name))
            frame = results.get('getPatternsAsDataFrame')
            summary = {key: (value if key.startswith('save:') else type(value).__name__) for key, value in results.items()}
            summary['rows'] = None if frame is None else len(frame)
            summary['columns'] = None if frame is None else [str(column) for column in frame.columns]
            summary['patterns'] = len(results['getPatterns']) if 'getPatterns' in results else None
            return name, what, 'ok', summary
        return name, what, 'ok', patterns(runOn(algorithm, files, what, folder, baseUrl), algorithm)
    except BaseException as error:
        return name, what, 'error', _describe(error)


def runIsolated(jobs, folder, baseUrl=None, processes=None, seconds=120, megabytes=4096):
    """
    To run many (algorithm name, what to do) jobs, each in a fresh process, since some algorithms keep state
    between runs in one process. The example databases must already be in the folder.

    :return: dictionary from (name, what) to (status, result), where status is 'ok' or 'error'
    """
    import multiprocessing
    context = multiprocessing.get_context('spawn')
    with context.Pool(processes or max(1, (_os.cpu_count() or 2) - 1), maxtasksperchild=1) as pool:
        done = pool.map(_task, [(name, what, folder, baseUrl, seconds, megabytes) for name, what in jobs], chunksize=1)
    return {(name, what): (status, result) for name, what, status, result in done}
