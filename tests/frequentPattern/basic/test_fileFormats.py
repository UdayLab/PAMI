"""
Tests for reading a transactional database from, and saving the patterns in, every supported file format.

Run with:  pytest tests/frequentPattern/basic/test_fileFormats.py
"""
import functools
import http.server
import itertools
import json
import random
import threading

import pandas as pd
import pytest

from PAMI import _databaseIO as dbIO
from PAMI.frequentPattern.basic import Apriori, Aprioribitset, ECLAT, ECLATDiffset, ECLATbitset, FPGrowth

pytest.importorskip("pyarrow")
pytest.importorskip("openpyxl")

ALGORITHMS = {
    'Apriori': Apriori.Apriori,
    'Aprioribitset': Aprioribitset.Aprioribitset,
    'ECLAT': ECLAT.ECLAT,
    'ECLATDiffset': ECLATDiffset.ECLATDiffset,
    'ECLATbitset': ECLATbitset.ECLATbitset,
    'FPGrowth': FPGrowth.FPGrowth,
}
EXTENSIONS = ['csv', 'tsv', 'txt', 'parquet', 'feather', 'json', 'jsonl', 'xlsx']
MIN_SUP = 8


def makeDatabase(seed=11, size=60):
    """A small database whose items are a mix of numbers and words, some of them holding a space."""
    rng = random.Random(seed)
    items = ['1', '2', '3', '25', 'bread', 'milk', 'green tea', 'jam']
    return [rng.sample(items, rng.randint(1, 5)) for _ in range(size)]


def bruteForce(database, minSup):
    """Every frequent pattern with its support, found by counting."""
    items = sorted({item for transaction in database for item in transaction})
    sets = [set(transaction) for transaction in database]
    patterns = {}
    for length in range(1, len(items) + 1):
        for candidate in itertools.combinations(items, length):
            support = sum(1 for transaction in sets if set(candidate) <= transaction)
            if support >= minSup:
                patterns[frozenset(candidate)] = support
    return patterns


def mined(algorithm, source, minSup=MIN_SUP, sep='\t'):
    obj = ALGORITHMS[algorithm](source, minSup, sep)
    obj.mine()
    return obj, {frozenset(pattern): support for pattern, support in obj.getPatterns().items()}


@pytest.fixture(scope='module')
def database():
    return makeDatabase()


@pytest.fixture(scope='module')
def expected(database):
    return bruteForce(database, MIN_SUP)


@pytest.fixture(scope='module')
def files(database, tmp_path_factory):
    """The same database stored once in every file format."""
    folder = tmp_path_factory.mktemp('databases')
    paths = {}
    for extension in EXTENSIONS:
        paths[extension] = str(folder / ('database.' + extension))
        dbIO.writeTransactionalDatabase(database, paths[extension])
    return paths


def test_format_is_detected_from_the_extension():
    assert dbIO.getFileFormat('db.csv') == 'csv'
    assert dbIO.getFileFormat('/some/folder/DB.PARQUET') == 'parquet'
    assert dbIO.getFileFormat('db.pq') == 'parquet'
    assert dbIO.getFileFormat('db.arrow') == 'feather'
    assert dbIO.getFileFormat('db.ndjson') == 'jsonl'
    assert dbIO.getFileFormat('db.xlsx') == 'xlsx'
    assert dbIO.getFileFormat('db.dat') == 'txt'
    assert dbIO.getFileFormat('db') == 'txt'


@pytest.mark.parametrize('extension', EXTENSIONS)
def test_database_round_trip(extension, files, database):
    assert dbIO.readTransactionalDatabase(files[extension]) == database


@pytest.mark.parametrize('algorithm', list(ALGORITHMS))
@pytest.mark.parametrize('extension', EXTENSIONS)
def test_every_algorithm_reads_every_format(algorithm, extension, files, expected):
    _, patterns = mined(algorithm, files[extension])
    assert patterns == expected
    assert len(patterns) > 10


@pytest.mark.parametrize('algorithm', list(ALGORITHMS))
def test_default_save_is_the_pami_text_format(algorithm, files, expected, tmp_path):
    obj, _ = mined(algorithm, files['csv'])
    out = str(tmp_path / 'patterns.csv')
    obj.save(out)
    saved = {}
    with open(out) as f:
        for line in f:
            items, support = line.rstrip('\n').rsplit(':', 1)
            saved[frozenset(items.split('\t'))] = int(support)
    assert saved == expected


@pytest.mark.parametrize('algorithm', list(ALGORITHMS))
@pytest.mark.parametrize('fileFormat', ['parquet', 'feather', 'json', 'jsonl', 'xlsx'])
def test_patterns_are_saved_in_the_requested_format(algorithm, fileFormat, files, expected, tmp_path):
    obj, _ = mined(algorithm, files['csv'])
    out = str(tmp_path / ('patterns.' + fileFormat))
    obj.save(out, fileFormat=fileFormat)
    if fileFormat == 'parquet':
        frame = pd.read_parquet(out)
        saved = {frozenset(p): int(s) for p, s in zip(frame['Patterns'], frame['Support'])}
        assert list(frame.columns) == ['Patterns', 'Support']
    elif fileFormat == 'feather':
        frame = pd.read_feather(out)
        saved = {frozenset(p): int(s) for p, s in zip(frame['Patterns'], frame['Support'])}
    elif fileFormat == 'json':
        with open(out) as f:
            saved = {frozenset(r['Patterns']): r['Support'] for r in json.load(f)}
    elif fileFormat == 'jsonl':
        with open(out) as f:
            saved = {frozenset(r['Patterns']): r['Support'] for r in map(json.loads, f)}
    else:
        import openpyxl
        rows = list(openpyxl.load_workbook(out, read_only=True).worksheets[0].iter_rows(values_only=True))
        assert rows[0][:2] == ('Support', 'Pattern')
        saved = {frozenset(str(v) for v in row[1:] if v is not None): row[0] for row in rows[1:]}
    assert saved == expected


def test_separator_and_format_of_text_output(files, tmp_path):
    obj, _ = mined('FPGrowth', files['csv'])
    out = str(tmp_path / 'patterns.txt')
    obj.save(out, ',', 'txt')
    with open(out) as f:
        assert all('\t' not in line for line in f)


def test_unknown_output_format_is_rejected(files, tmp_path):
    obj, _ = mined('FPGrowth', files['csv'])
    with pytest.raises(ValueError, match='supported file formats'):
        obj.save(str(tmp_path / 'patterns.xyz'), fileFormat='xyz')


@pytest.mark.parametrize('algorithm', list(ALGORITHMS))
def test_missing_input_file_raises(algorithm, tmp_path):
    with pytest.raises(FileNotFoundError):
        ALGORITHMS[algorithm](str(tmp_path / 'nothing.parquet'), MIN_SUP).mine()


@pytest.mark.parametrize('algorithm', list(ALGORITHMS))
def test_dataframe_input_with_strings_and_with_lists(algorithm, database, expected):
    strings = pd.DataFrame({'Transactions': ['\t'.join(t) for t in database]})
    lists = pd.DataFrame({'Transactions': database})
    assert mined(algorithm, strings)[1] == expected
    assert mined(algorithm, lists)[1] == expected


def test_other_layouts_of_a_parquet_file_are_accepted(database, tmp_path):
    # a column of strings holding the items joined by the separator
    joined = str(tmp_path / 'joined.parquet')
    pd.DataFrame({'Transactions': ['\t'.join(t) for t in database]}).to_parquet(joined)
    assert dbIO.readTransactionalDatabase(joined) == database
    # one item per column, padded with empty cells: the layout written by PAMI.extras.convert.CSV2Parquet
    width = max(len(t) for t in database)
    wide = str(tmp_path / 'wide.parquet')
    frame = pd.DataFrame([t + [''] * (width - len(t)) for t in database])
    frame.columns = [str(i) for i in range(width)]
    frame.to_parquet(wide)
    assert dbIO.readTransactionalDatabase(wide) == database
    # items stored as numbers
    numbers = str(tmp_path / 'numbers.parquet')
    pd.DataFrame({'Transactions': [[1, 2, 3], [2, 3], [25]]}).to_parquet(numbers)
    assert dbIO.readTransactionalDatabase(numbers) == [['1', '2', '3'], ['2', '3'], ['25']]


def test_other_layouts_of_json_and_excel_are_accepted(database, tmp_path):
    import openpyxl
    named = str(tmp_path / 'named.json')
    with open(named, 'w') as f:
        json.dump({'Transactions': ['\t'.join(t) for t in database]}, f)
    assert dbIO.readTransactionalDatabase(named) == database
    objects = str(tmp_path / 'objects.jsonl')
    with open(objects, 'w') as f:
        for transaction in database:
            f.write(json.dumps({'Transactions': transaction}) + '\n')
    assert dbIO.readTransactionalDatabase(objects) == database
    # an Excel sheet with a header and one string per transaction, and a sheet holding numbers
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(['Transactions'])
    for transaction in database:
        sheet.append(['\t'.join(transaction)])
    header = str(tmp_path / 'header.xlsx')
    workbook.save(header)
    assert dbIO.readTransactionalDatabase(header) == database
    workbook = openpyxl.Workbook()
    for row in ([1, 2, 3], [2, 3], [25, 'bread']):
        workbook.active.append(row)
    numbers = str(tmp_path / 'numbers.xlsx')
    workbook.save(numbers)
    assert dbIO.readTransactionalDatabase(numbers) == [['1', '2', '3'], ['2', '3'], ['25', 'bread']]


@pytest.mark.parametrize('algorithm', list(ALGORITHMS))
def test_other_separators_and_windows_line_endings(algorithm, database, expected, tmp_path):
    path = str(tmp_path / 'comma.csv')
    with open(path, 'w', newline='') as f:
        for transaction in database:
            f.write(','.join(transaction) + '\r\n')
    assert mined(algorithm, path, sep=',')[1] == expected


@pytest.mark.parametrize('algorithm', list(ALGORITHMS))
def test_an_item_repeated_in_a_transaction_is_counted_once(algorithm, tmp_path):
    path = str(tmp_path / 'repeated.txt')
    with open(path, 'w') as f:
        f.write('a\ta\tb\n' 'a\tb\tb\n' 'a\tc\n')
    assert mined(algorithm, path, minSup=2)[1] == {frozenset(['a']): 3, frozenset(['b']): 2, frozenset(['a', 'b']): 2}


@pytest.mark.parametrize('extension', ['csv', 'parquet', 'json', 'xlsx'])
def test_url_input(extension, files, expected):
    folder = files[extension].rsplit('/', 1)[0]
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=folder)
    handler.log_message = lambda *args: None
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = 'http://127.0.0.1:%d/database.%s' % (server.server_address[1], extension)
        assert mined('FPGrowth', url)[1] == expected
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize('extension', ['parquet', 'json', 'xlsx'])
def test_conversion_between_formats(extension, files, database, tmp_path):
    out = str(tmp_path / ('converted.' + extension))
    dbIO.convertTransactionalDatabase(files['csv'], out)
    assert dbIO.readTransactionalDatabase(out) == database
