# Shared helpers to read a transactional database from, and to save the discovered patterns in,
# several popular file formats.
#
# **Importing these helpers into a python program**
#
#             from PAMI import _databaseIO as dbIO
#
#             transactions = dbIO.readTransactionalDatabase('sampleDB.parquet')
#
#             dbIO.writeTransactionalDatabase(transactions, 'sampleDB.json')
#
#             dbIO.convertTransactionalDatabase('sampleDB.csv', 'sampleDB.parquet')
#
#             dbIO.savePatterns(patterns, 'patterns.parquet', fileFormat='parquet')
#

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

import ast as _ast
import importlib as _importlib
import io as _io
import json as _json
import os as _os
import re as _re
from sys import intern as _intern
from urllib.parse import urlparse as _urlparse
from urllib.request import urlopen as _urlopen

import pandas as _pd
import validators as _validators

"""
**How a transactional database is stored in each file format**

==========  ===================  ==========================================================================
format      file extensions      representation of the database
==========  ===================  ==========================================================================
csv         .csv                 one transaction per line; the items are separated by the separator
tsv         .tsv                 same as csv
txt         .txt (and others)    same as csv
parquet     .parquet .pq         one row per transaction; one column ``Transactions`` of type list<string>
feather     .feather .arrow      same as parquet
json        .json                an array of transactions; every transaction is an array of items
jsonl       .jsonl .ndjson       one transaction per line; every line is a JSON array of items
xlsx        .xlsx .xlsm          one transaction per row; one item per cell; no header row
==========  ===================  ==========================================================================

A file whose extension is not listed above is read as a text file, which is the native format of PAMI.

The readers are tolerant. Besides the representation listed above, a parquet, feather or Excel file
(and a dataframe) may also hold

  - a column named ``Transactions`` whose values are strings of items joined by the separator, or
  - one item per column, in which case the empty cells of a row are ignored.

**How the patterns are stored in each file format**

==========  ==========================================================================================
format      representation of the patterns
==========  ==========================================================================================
csv         one pattern per line: the items joined by the separator, then ``:support``
tsv, txt    same as csv
parquet     one row per pattern: column ``Patterns`` of type list<string> and column ``Support``
feather     same as parquet
json        an array of objects: ``{"Patterns": [items], "Support": support}``
jsonl       one object per line: ``{"Patterns": [items], "Support": support}``
xlsx        one pattern per row: the ``Support`` in the first cell, then one item per cell
==========  ==========================================================================================
"""

textFormats = ('csv', 'tsv', 'txt')
supportedFormats = textFormats + ('parquet', 'feather', 'json', 'jsonl', 'xlsx')

_extensions = {
    '.csv': 'csv', '.tsv': 'tsv', '.txt': 'txt',
    '.parquet': 'parquet', '.pq': 'parquet',
    '.feather': 'feather', '.arrow': 'feather',
    '.json': 'json',
    '.jsonl': 'jsonl', '.ndjson': 'jsonl',
    '.xlsx': 'xlsx', '.xlsm': 'xlsx',
}

_aliases = {
    'text': 'txt', 'pq': 'parquet', 'arrow': 'feather', 'ndjson': 'jsonl', 'excel': 'xlsx', 'xlsm': 'xlsx',
}

_excelMaxRows = 1048576
_excelMaxColumns = 16384


def getFileFormat(fileName):
    """
    To find the format of a file from its extension

    :param fileName: name or path of the file
    :type fileName: str
    :return: one of the names in ``supportedFormats``. A file with an unknown extension is a text file.
    :rtype: str
    """
    extension = _os.path.splitext(str(fileName))[1].lower()
    return _extensions.get(extension, 'txt')


def checkFileFormat(fileFormat):
    """
    To validate the file format specified by the user

    :param fileFormat: name of the file format, such as 'csv', 'parquet' or '.json'
    :type fileFormat: str
    :return: the name of the format as listed in ``supportedFormats``
    :rtype: str
    """
    name = str(fileFormat).strip().lower().lstrip('.')
    name = _aliases.get(name, name)
    if name not in supportedFormats:
        raise ValueError("Unknown file format '%s'. The supported file formats are: %s"
                         % (fileFormat, ', '.join(supportedFormats)))
    return name


def _require(module, fileFormat):
    """
    To import the package needed by a file format, and to tell the user how to get it when it is missing
    """
    try:
        return _importlib.import_module(module)
    except ImportError:
        package = module.split('.')[0]
        raise ImportError("The %s file format needs the '%s' package. Please install it with: pip install %s"
                          % (fileFormat, package, package)) from None


def _toItem(value):
    """
    To convert a value found in a file into an item. Missing values become an empty string.
    """
    if value is None:
        return ''
    if isinstance(value, bytes):
        return value.decode('utf-8').rstrip()
    if isinstance(value, float):
        if value != value:
            return ''
        if value.is_integer():
            return str(int(value))
    elif value is _pd.NA or value is _pd.NaT:
        return ''
    return str(value).rstrip()


def _toTransaction(values):
    """
    To convert the values of a line, row or array into a transaction. Every item is a string. The empty
    values are dropped, and an item is kept only once because a transaction is a set of items.
    """
    items = {}
    for value in values:
        value = value.rstrip() if type(value) is str else _toItem(value)
        if value:
            items[_intern(value) if type(value) is str else value] = None
    return list(items)


def _textTransaction(line, sep):
    """
    To convert a line of a text file into a transaction. It gives the result of _toTransaction(line.split(sep)).
    An item that occurs in many transactions is stored once in memory, because the strings are interned.
    """
    items = dict.fromkeys(map(_intern, map(str.rstrip, line.split(sep))))
    items.pop('', None)
    return list(items)


def _isListLike(value):
    if isinstance(value, (str, bytes)):
        # numpy.str_ and numpy.bytes_ subclass str and bytes, and they would otherwise pass as arrays
        return False
    return isinstance(value, (list, tuple, set, frozenset)) or (hasattr(value, '__iter__') and hasattr(value, 'dtype'))


def _plainItems(cell):
    """The items of a cell of a data frame as a list of str; a cell that holds no list, or nested lists, as it is."""
    if not _isListLike(cell) or all(type(item) is str for item in cell) or \
            any(isinstance(item, dict) or _isListLike(item) for item in cell):
        return cell
    return [item if type(item) is str else _toItem(item) for item in cell]


def fuzzyTransactions(transactions, degrees, sep, algorithm):
    """
    To check the transactions of a fuzzy database: every fuzzy item needs one degree

    :return: the lists of the transactions and of their degrees; the cells of a data frame may be strings
    """
    split = lambda cell: [part.strip() for part in cell.split(sep) if part.strip()] if isinstance(cell, str) else list(cell)
    allItems, allDegrees = [], []
    for number, (items, values) in enumerate(zip(transactions, degrees), start=1):
        items, values = split(items), split(values)
        if len(items) != len(values):
            raise ValueError(f"{algorithm}: transaction {number} has {len(items)} fuzzy items and {len(values)} values; "
                             "every item needs one")
        if len(set(items)) < len(items):
            raise ValueError(f"{algorithm}: transaction {number} lists an item more than once")
        allItems.append(items)
        allDegrees.append(values)
    return allItems, allDegrees


def itemLists(cells, sep):
    """To split the cells of a data frame that are strings of items, instead of taking them for lists of characters"""
    return [[part.strip() for part in cell.split(sep) if part.strip()] if isinstance(cell, str) else cell
            for cell in cells]


def cellItems(cell, sep):
    """To give the items (or values) of one cell of a data frame: a list, or a str joined by sep; a missing cell has none"""
    if isinstance(cell, str):
        return [part.strip() for part in cell.split(sep) if part.strip()]
    if cell is None or not _isListLike(cell):
        return [] if cell is None or _pd.isna(cell) else [cell]
    return list(cell)


def plainInput(value):
    """
    To give the input of a miner the form in which every algorithm reads it. A path becomes a str. In a data frame,
    the items of ``Transactions``, and those of the frames of neighbours, weights and minimum supports, become str as
    in a file, so that the items of two inputs match. The frame of the user is never changed: a frame that needs a change is copied.
    """
    if isinstance(value, _os.PathLike):
        return _os.fspath(value)
    if not isinstance(value, _pd.DataFrame):
        return value
    frame = value
    if 'MIS' in frame.columns and 'Items' in frame.columns and 'items' not in frame.columns:
        frame = frame.rename(columns={'Items': 'items'})                 # as the programs of calculateMISValues name it
    names = set(map(str, frame.columns)) if len(frame.columns) < 20 else {'Transactions'}
    columns = [name for name in ('Transactions', 'Neighbours') if name in names and name in frame.columns]
    if 'items' in names and names & {'Neighbours', 'MIS', 'weight', 'weights'}:
        columns.append('items')
    for name in columns:
        cells = frame[name].tolist()
        plain = [cell if type(cell) is str else _toItem(cell) for cell in cells] if name == 'items' else \
            [_plainItems(cell) for cell in cells]
        if any(new is not old for new, old in zip(plain, cells)):
            frame = frame.assign(**{name: _pd.Series(plain, index=frame.index, dtype=object)})
    return frame


def _toTransactions(values, sep):
    """
    To convert a sequence of records into transactions. A record is either an array of items, or a
    string of items joined by the separator.
    """
    transactions = []
    for value in values:
        if isinstance(value, str):
            transactions.append(_toTransaction(value.split(sep)))
        elif _isListLike(value):
            transactions.append(_toTransaction(value))
        elif isinstance(value, dict):
            transactions.append(_toTransactions([_transactionsEntry(value)], sep)[0])
        else:
            transactions.append(_toTransaction([value]))
    return transactions


def _transactionsEntry(record):
    """
    To get the value stored under the name 'Transactions' in a JSON object
    """
    for key, value in record.items():
        if str(key).lower() == 'transactions':
            return value
    raise ValueError("A JSON object must store the items under the name 'Transactions'")


def _fromDataFrame(dataFrame, sep, algorithm=None, shown=None):
    """
    To read the transactions of a dataframe: the column Transactions (in any case), or the single column of a
    frame of one column, holds a transaction in every cell, as a list of items or a string of items joined by the
    separator; a frame of several columns without the column Transactions holds one item in every cell.

    ``shown`` names the file that the frame was read from in the message of the error, such as "the file 'a.parquet'".

    :raises ValueError: if a frame of several columns has no column Transactions and a cell holds a list, a tuple
        or an array, which would otherwise be read as a single item
    """
    if dataFrame.empty:
        return []
    column = None
    for name in dataFrame.columns:
        if str(name).lower() == 'transactions':
            column = name
            break
    if column is None and len(dataFrame.columns) == 1:
        column = dataFrame.columns[0]
    if column is not None:
        return _toTransactions(dataFrame[column].tolist(), sep)
    rows = list(dataFrame.itertuples(index=False, name=None))
    if any(_isListLike(value) for row in rows for value in row):
        raise ValueError(missingColumnsMessage(
            algorithm or 'readTransactionalDatabase', 'transactional', list(dataFrame.columns), ['Transactions'],
            ('Transactions',), note='; %s without it must have a single column, or one item in every cell' % (
                'a file' if shown else 'a DataFrame'), frame=shown))
    return [_toTransaction(row) for row in rows]


def _readText(source, sep):
    if isinstance(source, str):
        with open(source, 'r', encoding='utf-8-sig') as f:
            return [_textTransaction(line, sep) for line in f]
    return [_textTransaction(line.decode('utf-8-sig'), sep) for line in source]


def _readParquet(source, sep, algorithm=None, shown=None):
    _require('pyarrow', 'parquet')
    return _fromDataFrame(_pd.read_parquet(source), sep, algorithm, shown)


def _readFeather(source, sep, algorithm=None, shown=None):
    _require('pyarrow', 'feather')
    return _fromDataFrame(_pd.read_feather(source), sep, algorithm, shown)


def _readJson(source, sep):
    if isinstance(source, str):
        with open(source, 'r', encoding='utf-8') as f:
            data = _json.load(f)
    else:
        data = _json.loads(source.read().decode('utf-8'))
    if isinstance(data, dict):
        data = _transactionsEntry(data)
    return _toTransactions(data, sep)


def _readJsonLines(source, sep):
    if isinstance(source, str):
        with open(source, 'r', encoding='utf-8') as f:
            records = [_json.loads(line) for line in f if line.strip()]
    else:
        records = [_json.loads(line.decode('utf-8')) for line in source if line.strip()]
    return _toTransactions(records, sep)


def _readExcel(source, sep):
    openpyxl = _require('openpyxl', 'xlsx')
    workbook = openpyxl.load_workbook(source, read_only=True, data_only=True)
    try:
        rows = workbook.worksheets[0].iter_rows(values_only=True)
        first = next(rows, None)
        if first is None:
            return []
        header = [value for value in first if value is not None]
        if len(header) == 1 and str(header[0]).strip().lower() == 'transactions':
            # a column of strings; every string holds the items joined by the separator
            return _toTransactions(['' if row[0] is None else str(row[0]) for row in rows if row], sep)
        return [_toTransaction(first)] + [_toTransaction(row) for row in rows]
    finally:
        workbook.close()


_readers = {
    'csv': _readText, 'tsv': _readText, 'txt': _readText,
    'parquet': _readParquet, 'feather': _readFeather,
    'json': _readJson, 'jsonl': _readJsonLines, 'xlsx': _readExcel,
}


def readTransactionalDatabase(iFile, sep='\t', algorithm=None):
    """
    To read a transactional database. The file format is detected from the extension of the file.

    :param iFile: name of the input file, or the URL of the input file, or a dataframe
    :type iFile: str or pd.DataFrame
    :param sep: separator of the items in a text file. It is also the separator of the items when a
                column or an array stores a transaction as one string. The default separator is tab space.
    :type sep: str
    :param algorithm: the name of the miner that reads the database, which begins the message of an error
    :type algorithm: str
    :return: the transactions; every transaction is a list of items, and every item is a string
    :rtype: list
    :raises ValueError: if a DataFrame of several columns has no column Transactions and holds a list, a tuple or
        an array in a cell
    """
    if isinstance(iFile, _pd.DataFrame):
        return _fromDataFrame(iFile, sep, algorithm)
    if isinstance(iFile, _os.PathLike):
        iFile = _os.fspath(iFile)
    if not isinstance(iFile, str):
        raise TypeError("The input must be a file name, a URL or a dataframe. Received: %s" % type(iFile).__name__)
    if _validators.url(iFile):
        fileFormat = getFileFormat(_urlparse(iFile).path)
        with _urlopen(iFile) as response:
            source = _io.BytesIO(response.read())
    else:
        if not _os.path.isfile(iFile):
            raise FileNotFoundError("File Not Found: %s" % iFile)
        fileFormat = getFileFormat(iFile)
        source = iFile
    if fileFormat in ('parquet', 'feather'):
        return _readers[fileFormat](source, sep, algorithm, 'the file %r' % iFile)
    return _readers[fileFormat](source, sep)


def _checkExcelSize(numberOfRows, numberOfColumns):
    if numberOfRows > _excelMaxRows or numberOfColumns > _excelMaxColumns:
        raise ValueError("An Excel sheet can hold at most %d rows and %d columns. Please choose another file format."
                         % (_excelMaxRows, _excelMaxColumns))


def _excelRow(sheet, values):
    """To keep a text that begins with = a text; Excel would take it for a formula, and its value would be lost"""
    if not any(isinstance(value, str) and value.startswith('=') for value in values):
        return values
    from openpyxl.cell import WriteOnlyCell
    row = []
    for value in values:
        if isinstance(value, str) and value.startswith('='):
            cell = WriteOnlyCell(sheet, value=value)
            cell.data_type = 's'
            value = cell
        row.append(value)
    return row


def _jsonDefault(value):
    """
    To let the json module store the numbers created by numpy, and the sets and tuples used by some algorithms
    """
    if hasattr(value, 'item') and not hasattr(value, '__len__'):
        return value.item()
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, (set, frozenset)):
        try:
            return sorted(value)
        except TypeError:
            return list(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError("Object of type %s is not JSON serializable" % type(value).__name__)


def _cellValue(value):
    """
    To turn a measure of a pattern into a value that fits in one cell of a table
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, 'item') and not hasattr(value, '__len__'):
        return value.item()
    return str(value)


def writeTransactionalDatabase(transactions, oFile, fileFormat=None, sep='\t'):
    """
    To store a transactional database in a file, using the best representation of the chosen file format

    :param transactions: the transactions; every transaction is a list of items
    :type transactions: list
    :param oFile: name of the output file
    :type oFile: str
    :param fileFormat: format of the output file. By default, it is detected from the extension of the file.
    :type fileFormat: str
    :param sep: separator of the items in a text file. The default separator is tab space.
    :type sep: str
    :return: None
    """
    fileFormat = getFileFormat(oFile) if fileFormat is None else checkFileFormat(fileFormat)
    transactions = [[str(item) for item in transaction] for transaction in transactions]
    if fileFormat in textFormats:
        with open(oFile, 'w', encoding='utf-8') as f:
            for transaction in transactions:
                f.write(sep.join(transaction) + "\n")
    elif fileFormat in ('parquet', 'feather'):
        pyarrow = _require('pyarrow', fileFormat)
        table = pyarrow.table({'Transactions': pyarrow.array(transactions, type=pyarrow.list_(pyarrow.string()))})
        if fileFormat == 'parquet':
            _require('pyarrow.parquet', fileFormat).write_table(table, oFile)
        else:
            _require('pyarrow.feather', fileFormat).write_feather(table, oFile)
    elif fileFormat == 'json':
        with open(oFile, 'w', encoding='utf-8') as f:
            _json.dump(transactions, f, ensure_ascii=False, separators=(',', ':'))
    elif fileFormat == 'jsonl':
        with open(oFile, 'w', encoding='utf-8') as f:
            for transaction in transactions:
                f.write(_json.dumps(transaction, ensure_ascii=False, separators=(',', ':')) + "\n")
    elif fileFormat == 'xlsx':
        openpyxl = _require('openpyxl', fileFormat)
        _checkExcelSize(len(transactions), max((len(transaction) for transaction in transactions), default=0))
        workbook = openpyxl.Workbook(write_only=True)
        sheet = workbook.create_sheet('Transactions')
        for transaction in transactions:
            sheet.append(_excelRow(sheet, transaction))
        workbook.save(oFile)


def convertTransactionalDatabase(iFile, oFile, sep='\t', fileFormat=None):
    """
    To convert a transactional database from one file format into another

    :param iFile: name of the input file, or the URL of the input file, or a dataframe
    :type iFile: str or pd.DataFrame
    :param oFile: name of the output file
    :type oFile: str
    :param sep: separator of the items in a text file. The default separator is tab space.
    :type sep: str
    :param fileFormat: format of the output file. By default, it is detected from the extension of the file.
    :type fileFormat: str
    :return: None
    """
    writeTransactionalDatabase(readTransactionalDatabase(iFile, sep), oFile, fileFormat, sep)


def _toItems(pattern):
    """
    To get the items of a pattern. A pattern is a tuple of items, or a string of items joined by tab space.
    """
    if isinstance(pattern, str):
        return pattern.split('\t')
    return [str(item) for item in pattern]


def _toMeasures(value):
    """
    To get the measures of a pattern as a list. A pattern holds one measure (such as its support) or several.
    """
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _writePatternRows(rows, measures, oFile, fileFormat):
    """
    To store the patterns in a parquet, feather, json, jsonl or xlsx file

    :param rows: one tuple per pattern: (list of the items, list of the measures)
    :param measures: names of the measures
    """
    if fileFormat in ('parquet', 'feather'):
        pyarrow = _require('pyarrow', fileFormat)
        columns = {'Patterns': pyarrow.array([items for items, _ in rows], type=pyarrow.list_(pyarrow.string()))}
        for index, name in enumerate(measures):
            column = [_cellValue(values[index]) for _, values in rows]
            try:
                columns[str(name)] = pyarrow.array(column)
            except (pyarrow.ArrowInvalid, pyarrow.ArrowTypeError):
                columns[str(name)] = pyarrow.array([None if value is None else str(value) for value in column])
        table = pyarrow.table(columns)
        if fileFormat == 'parquet':
            _require('pyarrow.parquet', fileFormat).write_table(table, oFile)
        else:
            _require('pyarrow.feather', fileFormat).write_feather(table, oFile)
    elif fileFormat in ('json', 'jsonl'):
        records = []
        for items, values in rows:
            record = {'Patterns': items}
            record.update(zip([str(name) for name in measures], values))
            records.append(record)
        with open(oFile, 'w', encoding='utf-8') as f:
            if fileFormat == 'json':
                _json.dump(records, f, ensure_ascii=False, separators=(',', ':'), default=_jsonDefault)
            else:
                for record in records:
                    f.write(_json.dumps(record, ensure_ascii=False, separators=(',', ':'), default=_jsonDefault) + "\n")
    elif fileFormat == 'xlsx':
        openpyxl = _require('openpyxl', fileFormat)
        _checkExcelSize(len(rows) + 1, len(measures) + max((len(items) for items, _ in rows), default=0))
        workbook = openpyxl.Workbook(write_only=True)
        sheet = workbook.create_sheet('Patterns')
        sheet.append([str(name) for name in measures] + ['Pattern'])
        for items, values in rows:
            sheet.append(_excelRow(sheet, [_cellValue(value) for value in values] + items))
        workbook.save(oFile)


def savePatterns(patterns, oFile, fileFormat='csv', sep='\t', measures=('Support',)):
    """
    To save the discovered patterns in a file

    :param patterns: the discovered patterns. The key is a pattern, and the value is its support. The value
                     can also be a list holding several measures of the pattern.
    :type patterns: dict
    :param oFile: name of the output file
    :type oFile: str
    :param fileFormat: format of the output file: csv, tsv, txt, parquet, feather, json, jsonl or xlsx.
                       The default format is csv.
    :type fileFormat: str
    :param sep: separator of the items of a pattern in a text file. The default separator is tab space.
    :type sep: str
    :param measures: names of the measures stored with every pattern
    :type measures: tuple
    :return: None
    """
    fileFormat = checkFileFormat(fileFormat)
    if fileFormat in textFormats:
        with open(oFile, 'w', encoding='utf-8') as f:
            for pattern, value in patterns.items():
                items = pattern if isinstance(pattern, str) else sep.join([str(item) for item in pattern])
                f.write("%s:%s\n" % (items, ":".join([str(measure) for measure in _toMeasures(value)])))
        return
    rows = [(_toItems(pattern), _toMeasures(value)) for pattern, value in patterns.items()]
    _writePatternRows(rows, list(measures), oFile, fileFormat)


def isTextFormat(fileFormat):
    """
    To check whether the file format specified by the user is one of the text formats (csv, tsv or txt)

    :param fileFormat: name of the file format
    :type fileFormat: str
    :return: True for a text format
    :rtype: bool
    """
    return checkFileFormat(fileFormat) in textFormats


def isTextFile(fileName):
    """
    To check whether a file is read as text (csv, tsv, txt or an unknown extension), judging by its extension

    :param fileName: name or URL of the file
    :type fileName: str
    :return: True for a text file
    :rtype: bool
    """
    return getFileFormat(_urlparse(fileName).path if _validators.url(fileName) else fileName) in textFormats


def readDataFrame(iFile, **options):
    """
    To read a table, whose first row holds the names of the columns, as a dataframe. The format of the file is
    detected from its extension. It is used by the algorithms whose input is a table rather than a list of
    transactions, such as a binary matrix with one column per item.

    :param iFile: name or URL of the input file
    :type iFile: str
    :param options: options given to pandas.read_csv when the file is a text file
    :return: the table
    :rtype: pd.DataFrame
    """
    isUrl = bool(_validators.url(iFile))
    fileFormat = getFileFormat(_urlparse(iFile).path if isUrl else iFile)
    if not isUrl and not _os.path.isfile(iFile):
        raise FileNotFoundError("File Not Found: %s" % iFile)
    if fileFormat in textFormats:
        return _pd.read_csv(iFile, **options)
    source = iFile
    if isUrl:
        with _urlopen(iFile) as response:
            source = _io.BytesIO(response.read())
    if fileFormat == 'parquet':
        _require('pyarrow', fileFormat)
        return _pd.read_parquet(source)
    if fileFormat == 'feather':
        _require('pyarrow', fileFormat)
        return _pd.read_feather(source)
    if fileFormat == 'json':
        return _pd.read_json(source)
    if fileFormat == 'jsonl':
        return _pd.read_json(source, lines=True)
    _require('openpyxl', fileFormat)
    return _pd.read_excel(source)


def saveTable(dataFrame, oFile, fileFormat):
    """
    To save a dataframe as it is, with the names of its columns, in a parquet, feather, json, jsonl or xlsx
    file. It is used for the results that are tables rather than patterns, such as association rules.

    :param dataFrame: the table
    :type dataFrame: pd.DataFrame
    :param oFile: name of the output file
    :type oFile: str
    :param fileFormat: format of the output file
    :type fileFormat: str
    :return: None
    """
    fileFormat = checkFileFormat(fileFormat)
    if fileFormat in textFormats:
        dataFrame.to_csv(oFile, sep='\t' if fileFormat == 'tsv' else ',', index=False)
    elif fileFormat == 'parquet':
        _require('pyarrow', fileFormat)
        dataFrame.to_parquet(oFile, index=False)
    elif fileFormat == 'feather':
        _require('pyarrow', fileFormat)
        dataFrame.reset_index(drop=True).to_feather(oFile)
    elif fileFormat == 'json':
        dataFrame.to_json(oFile, orient='records', force_ascii=False)
    elif fileFormat == 'jsonl':
        dataFrame.to_json(oFile, orient='records', lines=True, force_ascii=False)
    else:
        _require('openpyxl', fileFormat)
        _checkExcelSize(len(dataFrame) + 1, len(dataFrame.columns))
        _tableToExcel(dataFrame, oFile)


def _tableToExcel(dataFrame, oFile):
    """To write a table to an Excel file in which a text that begins with = stays a text"""
    with _pd.ExcelWriter(oFile, engine='openpyxl') as writer:
        dataFrame.to_excel(writer, index=False)
        for row in writer.book.active.iter_rows(min_row=1):
            for cell in row:
                if cell.data_type == 'f':
                    cell.data_type = 's'


def patternItems(key, sequence=False, sep=None):
    """
    To give the items of a key of getPatterns() as a list of str. Items are joined by a tab, never by a space, since an
    item may hold spaces. A pattern of the sequence miners may be the text of a list, such as "['a', '-1', 'b']", or
    items joined by a space, or by the separator ``sep`` of the database and ended by -2.
    """
    if not isinstance(key, str):
        return [str(item) for item in key] if _isListLike(key) else [str(key)]
    if '\t' in key:
        return [item for item in key.split('\t') if item]
    if sequence:
        if key[:1] in ('[', '('):
            try:
                found = _ast.literal_eval(key)
            except (ValueError, SyntaxError):
                found = None
            if isinstance(found, (list, tuple)):
                return [str(item) for item in found]
        if sep and key.endswith(sep + '-2'):
            return [item for item in key.split(sep) if item]
        if key.endswith(' -2'):
            return key.split()
    return [key] if key else []


def patternFrame(miner):
    """
    To give getPatternsAsDataFrame() of a miner with every pattern as the list of its items, read from the keys of
    getPatterns(): the items of a pattern joined by a space cannot be told apart if an item holds a space.
    """
    frame, keys = miner.getPatternsAsDataFrame(), list(miner.getPatterns())
    if keys and len(keys) == len(frame):
        sequence = 'equen' in type(miner).__module__
        frame = frame.copy()
        frame[frame.columns[0]] = _pd.Series([patternItems(key, sequence, getattr(miner, '_sep', None)) for key in keys], index=frame.index, dtype=object)
    return frame


def saveDataFrame(dataFrame, oFile, fileFormat='csv', sep='\t'):
    """
    To save the patterns held in a dataframe, as returned by getPatternsAsDataFrame(). The first column
    holds the patterns, and every other column holds one measure of the patterns.

    :param dataFrame: the discovered patterns
    :type dataFrame: pd.DataFrame
    :param oFile: name of the output file
    :type oFile: str
    :param fileFormat: format of the output file: csv, tsv, txt, parquet, feather, json, jsonl or xlsx.
    :type fileFormat: str
    :param sep: separator of the items of a pattern in a text file. The default separator is tab space.
    :type sep: str
    :return: None
    """
    fileFormat = checkFileFormat(fileFormat)
    if not isinstance(dataFrame, _pd.DataFrame) or len(dataFrame.columns) == 0:
        dataFrame = _pd.DataFrame(columns=['Patterns', 'Support'])
    names = list(dataFrame.columns)
    patterns = dataFrame[names[0]].tolist()
    # the items of a pattern are joined by tab space in some algorithms and by a space in the others
    tab = any(isinstance(pattern, str) and '\t' in pattern for pattern in patterns)
    rows = []
    for pattern, values in zip(patterns, dataFrame[names[1:]].values.tolist()):
        if isinstance(pattern, str):
            items = [item for item in (pattern.split('\t') if tab else pattern.split()) if item]
        elif _isListLike(pattern):
            items = [str(item) for item in pattern]
        else:
            items = [str(pattern)]
        rows.append((items, values))
    if fileFormat in textFormats:
        with open(oFile, 'w', encoding='utf-8') as f:
            for items, values in rows:
                f.write("%s:%s\n" % (sep.join(items), ":".join([str(value) for value in values])))
        return
    _writePatternRows(rows, names[1:], oFile, fileFormat)


"""
**Databases other than the transactional database**

Every database of PAMI is a text file holding one record per line. A line is made of one or more sections
separated by ':', and a section is made of values separated by the separator:

==================  =====================================  ==================================================
database            line of the text file                  columns of a parquet, feather, json or jsonl file
==================  =====================================  ==================================================
transactional       items                                  Transactions
temporal            timestamp items                        TS, Transactions
utility             items:utilitySum:utilities             Transactions, UtilitySum, Utilities
utilityTemporal     timestamp items:utilitySum:utilities   TS, Transactions, UtilitySum, Utilities
uncertain           items:probabilities                    Transactions, Probabilities
uncertainTemporal   timestamp items:probabilities          TS, Transactions, Probabilities
fuzzy               items:fuzzyValues                      Transactions, FuzzyValues
fuzzyTemporal       timestamp items:fuzzyValues            TS, Transactions, FuzzyValues
==================  =====================================  ==================================================

In a parquet or feather file ``Transactions`` is of type list<string>, ``TS`` is an integer, ``UtilitySum`` is
a number, and the other columns are of type list<double>. In a json or jsonl file every record is an object
with the same names. In an Excel file a temporal database holds the timestamp in the first cell of a row and
one item in every other cell; the other databases hold a header row with the names of the columns and, in
every cell, the values joined by the separator.

When a file is read, a record is turned back into a line of text with one rule, so files written by other
programs are accepted too: when a column named ``Transactions`` exists, the value of the ``TS`` column is put
in front of the items, and every other column becomes one section of the line, in the order of the columns.
Otherwise every non-empty value of the record is a value of the line.
"""

databaseSchemas = {
    'transactional': ('Transactions',),
    'temporal': ('TS', 'Transactions'),
    'utility': ('Transactions', 'UtilitySum', 'Utilities'),
    'utilityTemporal': ('TS', 'Transactions', 'UtilitySum', 'Utilities'),
    'uncertain': ('Transactions', 'Probabilities'),
    'uncertainTemporal': ('TS', 'Transactions', 'Probabilities'),
    'fuzzy': ('Transactions', 'FuzzyValues'),
    'fuzzyTemporal': ('TS', 'Transactions', 'FuzzyValues'),
}

_timestampNames = ('ts', 'timestamp', 'timestamps')
_scalarColumns = ('TS', 'UtilitySum')


def _joinValues(value, sep, dropEmpty=False):
    """
    To turn the value of a column into a section of a line
    """
    if isinstance(value, str):
        return str(value)
    if _isListLike(value):
        values = [item if type(item) is str else _toItem(item) for item in value]
        if dropEmpty:
            values = [item for item in values if item]
        return sep.join(values)
    return _toItem(value)


def _recordToLine(names, values, sep):
    """
    To turn a record that has named columns into a line of the text format
    """
    timestamp = ''
    sections = []
    for name, value in zip(names, values):
        if str(name).lower() in _timestampNames:
            timestamp = _toItem(value)
        else:
            sections.append(_joinValues(value, sep))
    line = ':'.join(sections)
    return timestamp + sep + line if timestamp else line


def _hasTransactions(names):
    # a file of patterns saved by an algorithm holds the items in a column named Patterns
    return any(str(name).lower() in ('transactions', 'patterns') for name in names)


def _listCellsMessage(source, names):
    return ("%s has no column 'Transactions' (or 'Patterns', in any case); it has %r; a file of several columns "
            "whose cells hold lists needs it, since its other columns are the sections of a line that follow the "
            "items" % (source, names))


def _frameToLines(dataFrame, sep, source=None):
    """
    To turn the rows of a dataframe into lines of the text format. ``source``, the name of the file that the frame
    was read from, makes a frame of several columns without the column Transactions (or Patterns) an error if a
    cell holds a list, since its cells would otherwise become items such as "['a' 'b']".
    """
    names = list(dataFrame.columns)
    rows = dataFrame.itertuples(index=False, name=None)
    if _hasTransactions(names):
        return [_recordToLine(names, row, sep) for row in rows]
    if len(names) == 1:
        return [_joinValues(row[0], sep, True) for row in rows]
    if set(names) == {'items', 'Neighbours'}:                     # a neighbourhood: every item and its neighbours
        return [_joinValues([item, *(near if _isListLike(near) else str(near).split(sep))], sep, True)
                for item, near in zip(dataFrame['items'].tolist(), dataFrame['Neighbours'].tolist())]
    rows = list(rows)
    if source is not None and any(_isListLike(value) for row in rows for value in row):
        raise ValueError(_listCellsMessage(source, names))
    return [_joinValues(row, sep, True) for row in rows]


def _recordsToLines(records, sep, source='the file'):
    """
    To turn the records of a json or jsonl file into lines of the text format
    """
    lines = []
    for record in records:
        if isinstance(record, dict):
            names = list(record)
            if _hasTransactions(names):
                lines.append(_recordToLine(names, [record[name] for name in names], sep))
            elif len(names) > 1 and any(_isListLike(value) for value in record.values()):
                raise ValueError(_listCellsMessage(source, names))
            else:
                lines.append(_joinValues(list(record.values()), sep, True))
        else:
            lines.append(_joinValues(record, sep, True))
    return lines


def _nativeLines(fileFormat, source, sep):
    """
    To read a parquet, feather, json, jsonl or xlsx file as the lines of the text format of PAMI
    """
    shown = 'the file %r' % source if isinstance(source, str) else 'the %s file' % fileFormat
    if fileFormat == 'parquet':
        _require('pyarrow', fileFormat)
        return _frameToLines(_pd.read_parquet(source), sep, shown)
    if fileFormat == 'feather':
        _require('pyarrow', fileFormat)
        return _frameToLines(_pd.read_feather(source), sep, shown)
    if fileFormat == 'json':
        if isinstance(source, str):
            with open(source, 'r', encoding='utf-8') as f:
                data = _json.load(f)
        else:
            data = _json.loads(source.read().decode('utf-8'))
        if isinstance(data, dict):
            return _frameToLines(_pd.DataFrame(data), sep, shown)
        return _recordsToLines(data, sep, shown)
    if fileFormat == 'jsonl':
        if isinstance(source, str):
            with open(source, 'r', encoding='utf-8') as f:
                records = [_json.loads(line) for line in f if line.strip()]
        else:
            records = [_json.loads(line.decode('utf-8')) for line in source if line.strip()]
        return _recordsToLines(records, sep, shown)
    if fileFormat == 'xlsx':
        openpyxl = _require('openpyxl', fileFormat)
        workbook = openpyxl.load_workbook(source, read_only=True, data_only=True)
        try:
            rows = workbook.worksheets[0].iter_rows(values_only=True)
            first = next(rows, None)
            if first is None:
                return []
            names = [value for value in first if value is not None]
            if _hasTransactions(names) and all(isinstance(name, str) for name in names):
                return [_recordToLine(names, ['' if value is None else value for value in row], sep) for row in rows]
            if len(names) > 1 and names[-1] == 'Pattern':
                # patterns saved by an algorithm: the measures, then one item of the pattern in every cell
                count = len(names) - 1
                return [sep.join([_toItem(value) for value in row[count:] if value is not None]) + ':' +
                        ':'.join([_toItem(value) for value in row[:count]]) for row in rows]
            return [_joinValues(first, sep, True)] + [_joinValues(row, sep, True) for row in rows]
        finally:
            workbook.close()
    raise ValueError("Unknown file format '%s'" % fileFormat)


def openDatabase(iFile, sep='\t'):
    """
    To open a database for reading, whatever its file format. It is used in place of open(iFile, 'r').

    The format of the file is detected from its extension. A text file (csv, tsv, txt or any unknown
    extension) is opened as it is. A parquet, feather, json, jsonl or xlsx file is read completely and is
    presented as the lines of the text format of PAMI, so that the caller reads every format the same way.

    A pandas dataframe is accepted as well and is presented as lines in the same way: a column ``TS`` (or
    ``Timestamp`` or ``Timestamps``, in any case) is put in front of the items, and the column ``Transactions``
    (or ``Patterns``, in any case) may hold either lists of items or strings of items joined by the separator.
    Every other column, ``Transactions`` included, becomes one section of the line in the order of the columns,
    so that ``Transactions`` must precede the columns of the values. A dataframe without such a column gives one
    line per row, with one item in every cell, unless it has a single column, whose cells are then whole lines
    or lists of the values of a line.

    :param iFile: name of the input file, or a dataframe
    :type iFile: str or pd.DataFrame
    :param sep: separator of the values in a line. The default separator is tab space.
    :type sep: str
    :return: a file object that yields the lines of the database
    """
    if isinstance(iFile, _pd.DataFrame):
        return _io.StringIO(''.join([line + '\n' for line in _frameToLines(iFile, sep)]))
    fileFormat = getFileFormat(iFile)
    if fileFormat in textFormats:
        return open(iFile, 'r', encoding='utf-8-sig')              # without the byte order mark of Excel or Notepad
    if not _os.path.isfile(iFile):
        raise FileNotFoundError("File Not Found: %s" % iFile)
    return _io.StringIO(''.join([line + '\n' for line in _nativeLines(fileFormat, iFile, sep)]))


class _AnyCase(tuple):
    """Alternative names of a column that match in any case, as :func:`openDatabase` reads them; a message names
    only the first ``shown`` of them."""

    def __new__(cls, names, shown):
        self = super().__new__(cls, names)
        self.shown = shown
        return self


# the columns as openDatabase finds them: the timestamp and the items under these names, in any case
TIMESTAMP = _AnyCase(('TS', 'Timestamp', 'Timestamps'), 3)
TRANSACTIONS = _AnyCase(('Transactions', 'Patterns'), 1)
# the columns of a utility database, in the order of the sections of a line, as the miners look them up
UTILITY = (TRANSACTIONS, 'UtilitySum', 'Utilities')

# the columns that a DataFrame given to a miner must have, by the kind of its database; an entry is a name or a
# tuple of alternative names
dataFrameColumns = {
    'transactional': ('Transactions',),
    'temporal': (TIMESTAMP, TRANSACTIONS),
    'utility': ('Transactions', 'UtilitySum', 'Utilities'),
    'uncertain': ('Transactions', 'uncertain'),
    'uncertain temporal': ('Transactions', 'uncertain'),
    'fuzzy': ('Transactions', 'fuzzyValues'),
    'fuzzy temporal': ('TS', 'Transactions', 'fuzzyValues'),
    'neighbourhood': ('items', 'Neighbours'),
}


def _hasColumn(names, column):
    if isinstance(column, _AnyCase):
        wanted = {name.lower() for name in column}
        return any(str(name).lower() in wanted for name in names)
    alternatives = column if isinstance(column, tuple) else (column,)
    return any(name in alternatives for name in names)


def findColumn(dataFrame, column):
    """
    To find the column of a DataFrame that matches an entry of ``dataFrameColumns``, such as ``TIMESTAMP``.

    :return: the name of the first matching column, or None
    """
    for name in dataFrame.columns:
        if _hasColumn([name], column):
            return name
    return None


def _columnText(column):
    if isinstance(column, _AnyCase):
        if column.shown > 1:
            return '%r (or %s, in any case)' % (column[0], ' or '.join(map(repr, column[1:column.shown])))
        column = column[:column.shown]
    if isinstance(column, tuple):
        return repr(column[0]) + (' (or %s)' % ' or '.join(map(repr, column[1:])) if len(column) > 1 else '')
    return repr(column)


def _listText(columns):
    texts = [_columnText(column) for column in columns]
    return texts[0] if len(texts) == 1 else ', '.join(texts[:-1]) + ' and ' + texts[-1]


def checkColumns(dataFrame, algorithm, database, columns=None, argument='iFile', cells=False, note=''):
    """
    To check that a DataFrame given to a miner has the columns that the miner reads, so that a missing column
    raises an error instead of giving no pattern. Any other input, such as the name of a file, is not checked.

    :param dataFrame: the input of the miner
    :param algorithm: the name of the miner, which begins the message
    :type algorithm: str
    :param database: the kind of database, such as 'fuzzy', a key of ``dataFrameColumns`` unless columns is given
    :type database: str
    :param columns: the columns needed, each a name or a tuple of alternative names; by default those of database
    :param argument: the name of the parameter of the miner that holds the DataFrame, which the message names
        unless it is iFile
    :type argument: str
    :param cells: True if the miner reads the DataFrame as :func:`openDatabase` does, which turns a frame of a
        single column into one line per cell, whatever the cell holds (a whole line such as "1\\ta\\tb" or a list
        such as [1, 'a', 'b']), and a frame without the column of the items into one line per row, with one item
        in every cell. Such a frame is then accepted if it has a single column, or if it has no column of the
        items (Transactions or Patterns, in any case) and none of its cells holds a list, whereas a frame of several
        columns that lacks a needed column is rejected if it holds lists or has the column of the items, since
        :func:`openDatabase` then reads its columns as the sections of a line.
    :type cells: bool
    :param note: text appended to the message, such as another accepted layout
    :type note: str
    :raises ValueError: if a column is missing, naming the missing columns, those found and those expected, or if a
        frame accepted without its timestamp column has a line whose first value is a string that does not begin
        with a digit, which the miner would read as the timestamp
    """
    if not isinstance(dataFrame, _pd.DataFrame):
        return
    if columns is None:
        columns = dataFrameColumns[database]
    names = list(dataFrame.columns)
    missing = [column for column in columns if not _hasColumn(names, column)]
    if not missing:
        return
    if cells and (len(names) == 1 or (not _hasColumn(names, TRANSACTIONS) and not any(
            _isListLike(value) for row in dataFrame.itertuples(index=False, name=None) for value in row))):
        if any(column is TIMESTAMP for column in missing):
            _checkLeadingTimestamps(dataFrame, algorithm, argument, len(names) == 1)
        return
    raise ValueError(missingColumnsMessage(algorithm, database, names, missing, columns, argument, note))


_leadingInteger = _re.compile(r'\s*[+-]?\d')


def _checkLeadingTimestamps(dataFrame, algorithm, argument, single):
    """
    To check that every line of a DataFrame without a timestamp column, read as the lines of a temporal database,
    begins with a timestamp, so that a frame of transactions without timestamps raises a clear error and not the
    error of ``int()``. Only a first value that is a string not beginning with a digit is rejected.
    """
    for position, row in enumerate(dataFrame.itertuples(index=False, name=None)):
        value = row[0]
        if single and _isListLike(value):
            value = next(iter(value), None)
        if isinstance(value, str) and value.strip() and not _leadingInteger.match(value):
            frame = 'the DataFrame' if argument == 'iFile' else 'the DataFrame %s' % argument
            raise ValueError(
                '%s: %s has no timestamp column, so that its lines are read as those of a temporal database, whose '
                'first value must be an int timestamp; the line of row %d begins with %r instead. Begin each line '
                'with its timestamp, or give the DataFrame a column %s' % (
                    algorithm, frame, position, value.split()[0] if value.split() else value, _columnText(TIMESTAMP)))


def sectionColumns(dataFrame, algorithm, database, columns, optional=(), argument='iFile', note=''):
    """
    To arrange a DataFrame given to a miner that reads it as the lines of :func:`openDatabase`, so that its columns
    become the sections of a line in the order that the miner reads them. Any other input, such as the name of a
    file, is returned as it is, and so is a DataFrame of a single column, which is read as whole lines (or lists of
    the values of a line).

    The columns are looked up by their names, as EFIM looks them up, and a column found by its name is always read
    as that column. If a column of ``columns`` is not found, the columns not found are read by their positions in
    the order of ``columns`` and ``optional``, provided that the DataFrame has as many columns as the miner reads
    (those of ``columns``, followed by some of ``optional``) and that the column at the position of every column
    not found matches none of the names; a column named TS and a column named Transactions are thus never read as
    another column, whatever their positions.

    :param dataFrame: the input of the miner
    :param algorithm: the name of the miner, which begins the message
    :type algorithm: str
    :param database: the kind of database, such as 'utility', which the message names
    :type database: str
    :param columns: the columns that the miner reads, each a name or a tuple of alternative names, in the order of
        the sections of a line, the first name of each being the name given to a column read by position
    :type columns: tuple
    :param optional: the columns that may follow those of ``columns``, in the same form
    :type optional: tuple
    :param argument: the name of the parameter of the miner that holds the DataFrame, which the message names
        unless it is iFile
    :type argument: str
    :param note: text appended to the message
    :type note: str
    :return: the DataFrame with the columns in the order of ``columns`` and ``optional``, or the input itself
    :raises ValueError: if a column of ``columns`` is missing and cannot be read by position, naming the missing
        columns, those found and those expected
    """
    if not isinstance(dataFrame, _pd.DataFrame):
        return dataFrame
    names = list(dataFrame.columns)
    if len(names) == 1:
        return dataFrame
    found = [findColumn(dataFrame, column) for column in columns]
    extra = [findColumn(dataFrame, column) for column in optional]
    if None not in found:
        return dataFrame[found + [name for name in extra if name is not None]]
    canonical = [column[0] if isinstance(column, tuple) else column for column in tuple(columns) + tuple(optional)]
    matched = {name for name in found + extra if name is not None}
    if len(columns) <= len(names) <= len(columns) + len(optional):
        chosen = []
        for index, name in enumerate(found + extra):
            if name is None and index < len(names) and names[index] not in matched:
                name = names[index]
            if name is not None:
                chosen.append((canonical[index], name))
            elif index < len(columns):
                break
        else:
            return dataFrame[[name for _, name in chosen]].set_axis([column for column, _ in chosen], axis=1)
    missingColumns = [column for column, name in zip(columns, found) if name is None]
    raise ValueError(missingColumnsMessage(algorithm, database, names, missingColumns, columns, argument, note))


def missingColumnsMessage(algorithm, database, names, missing, columns, argument='iFile', note='', frame=None):
    """
    The message of the error raised when a DataFrame given to a miner lacks a column, as :func:`checkColumns`
    writes it. ``frame``, such as "the file 'a.parquet'", names the frame in place of the DataFrame argument.
    """
    if frame is None:
        frame = 'the DataFrame' if argument == 'iFile' else 'the DataFrame %s' % argument
    article = 'an' if database.startswith(('a', 'e', 'i', 'o', 'uncertain')) else 'a'
    return '%s: %s has no column%s %s; it has %r; %s %s database needs the column%s %s%s' % (
        algorithm, frame, 's' if len(missing) > 1 else '', _listText(missing), names, article, database,
        's' if len(columns) > 1 else '', _listText(columns), note)


def openUrl(url, sep='\t'):
    """
    To open the database stored at a URL for reading, whatever its file format. It is used in place of
    urlopen(url), and yields the lines of the database as bytes.

    :param url: URL of the input file
    :type url: str
    :param sep: separator of the values in a line. The default separator is tab space.
    :type sep: str
    :return: a file object that yields the lines of the database as bytes
    """
    fileFormat = getFileFormat(_urlparse(url).path)
    if fileFormat in textFormats:
        return _urlopen(url)
    with _urlopen(url) as response:
        source = _io.BytesIO(response.read())
    return _io.BytesIO(''.join([line + '\n' for line in _nativeLines(fileFormat, source, sep)]).encode('utf-8'))


def wholeUtility(value):
    """
    To give a utility as an int. The miners whose bounds need whole numbers use it, so that a fraction is refused and
    not cut: sums of fractions are rounded, and patterns at the threshold would be lost.
    """
    try:
        number = int(value)
        if isinstance(value, str) or number == value:
            return number
    except ValueError:
        if isinstance(value, str) and value.strip().removesuffix('.0').lstrip('+-').isdigit():
            return int(value.strip().removesuffix('.0'))
    raise ValueError("The utility %s is no whole number. Express the utilities in a smaller unit, such as cents." % (value,))


def timesOfItems(times, items):
    """
    To give the time of every item of a line ``times:items:values``. A single time holds for all items of the line;
    otherwise every item needs its own.

    :param times: the times of the line
    :type times: list
    :param items: the items of the line
    :type items: list
    :return: a list with one time for every item
    """
    if len(times) == 1:
        return times * len(items)
    if len(times) != len(items):
        raise ValueError("A line has %d times and %d items (%s). Give one time for the whole line, or one for every item." %
                         (len(times), len(items), ", ".join(map(str, items[:5])) + ("..." if len(items) > 5 else "")))
    return times


def _toNumber(text):
    text = text.strip()
    try:
        return int(text)
    except ValueError:
        return float(text)


def _lineToRecord(line, schema, sep):
    """
    To split a line of the text format into the columns of the given schema
    """
    sections = line.rstrip('\r\n').split(':')
    first = [value for value in (item.rstrip() for item in sections[0].split(sep)) if value]
    record = {}
    names = list(schema)
    if names[0] == 'TS':
        record['TS'] = _toNumber(first[0]) if first else None
        first = first[1:]
        names = names[1:]
    record['Transactions'] = first
    for name, section in zip(names[1:], sections[1:]):
        if name in _scalarColumns:
            record[name] = _toNumber(section)
        else:
            record[name] = [float(value) for value in section.split(sep) if value.strip()]
    return record


def writeDatabase(records, oFile, databaseType='transactional', fileFormat=None, sep='\t'):
    """
    To store a database in a file, using the best representation of the chosen file format

    :param records: one dictionary per record, whose names are the columns of the database type
    :type records: list
    :param oFile: name of the output file
    :type oFile: str
    :param databaseType: one of the names in ``databaseSchemas``, such as 'temporal' or 'utility'
    :type databaseType: str
    :param fileFormat: format of the output file. By default, it is detected from the extension of the file.
    :type fileFormat: str
    :param sep: separator of the values in a text file. The default separator is tab space.
    :type sep: str
    :return: None
    """
    if databaseType not in databaseSchemas:
        raise ValueError("Unknown database type '%s'. The supported database types are: %s"
                         % (databaseType, ', '.join(databaseSchemas)))
    schema = databaseSchemas[databaseType]
    fileFormat = getFileFormat(oFile) if fileFormat is None else checkFileFormat(fileFormat)
    if databaseType == 'transactional':
        writeTransactionalDatabase([record['Transactions'] for record in records], oFile, fileFormat, sep)
        return
    if fileFormat in textFormats:
        with open(oFile, 'w', encoding='utf-8') as f:
            for record in records:
                f.write(_recordToLine(schema, [record[name] for name in schema], sep) + "\n")
    elif fileFormat in ('parquet', 'feather'):
        pyarrow = _require('pyarrow', fileFormat)
        columns = {}
        for name in schema:
            values = [record[name] for record in records]
            if name == 'Transactions':
                columns[name] = pyarrow.array([[str(item) for item in value] for value in values],
                                              type=pyarrow.list_(pyarrow.string()))
            elif name in _scalarColumns:
                columns[name] = pyarrow.array(values)
            else:
                columns[name] = pyarrow.array([[float(item) for item in value] for value in values],
                                              type=pyarrow.list_(pyarrow.float64()))
        table = pyarrow.table(columns)
        if fileFormat == 'parquet':
            _require('pyarrow.parquet', fileFormat).write_table(table, oFile)
        else:
            _require('pyarrow.feather', fileFormat).write_feather(table, oFile)
    elif fileFormat in ('json', 'jsonl'):
        rows = [{name: record[name] for name in schema} for record in records]
        with open(oFile, 'w', encoding='utf-8') as f:
            if fileFormat == 'json':
                _json.dump(rows, f, ensure_ascii=False, separators=(',', ':'), default=_jsonDefault)
            else:
                for row in rows:
                    f.write(_json.dumps(row, ensure_ascii=False, separators=(',', ':'), default=_jsonDefault) + "\n")
    elif fileFormat == 'xlsx':
        openpyxl = _require('openpyxl', fileFormat)
        workbook = openpyxl.Workbook(write_only=True)
        sheet = workbook.create_sheet('Database')
        if databaseType == 'temporal':
            _checkExcelSize(len(records), 1 + max((len(record['Transactions']) for record in records), default=0))
            for record in records:
                sheet.append(_excelRow(sheet, [record['TS']] + [str(item) for item in record['Transactions']]))
        else:
            _checkExcelSize(len(records) + 1, len(schema))
            sheet.append(list(schema))
            for record in records:
                sheet.append(_excelRow(sheet, [record[name] if name in _scalarColumns else _joinValues(record[name], sep)
                                               for name in schema]))
        workbook.save(oFile)


def convertDatabase(iFile, oFile, databaseType='transactional', sep='\t', fileFormat=None):
    """
    To convert a database of any type from one file format into another

    :param iFile: name of the input file. Its format is detected from its extension.
    :type iFile: str
    :param oFile: name of the output file
    :type oFile: str
    :param databaseType: one of the names in ``databaseSchemas``, such as 'temporal' or 'utility'
    :type databaseType: str
    :param sep: separator of the values in a text file. The default separator is tab space.
    :type sep: str
    :param fileFormat: format of the output file. By default, it is detected from the extension of the file.
    :type fileFormat: str
    :return: None
    """
    if databaseType not in databaseSchemas:
        raise ValueError("Unknown database type '%s'. The supported database types are: %s"
                         % (databaseType, ', '.join(databaseSchemas)))
    if databaseType == 'transactional':             # an item may hold a colon, which separates no section here
        convertTransactionalDatabase(iFile, oFile, sep, fileFormat)
        return
    with openDatabase(iFile, sep) as f:
        records = [_lineToRecord(line, databaseSchemas[databaseType], sep) for line in f]
    writeDatabase(records, oFile, databaseType, fileFormat, sep)
