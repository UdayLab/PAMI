"""
Small example databases of every kind that the algorithms of PAMI read, and the functions that store them in
every supported file format.

A database is generated from a fixed seed, so that the same files, and hence the same patterns, are produced on
every run. The databases of items hold 40 records over the eight items a, b, ..., h.

**Kinds of databases** (one line of the text file, with <TAB> standing for the separator)

- transactional: ``a<TAB>c<TAB>f``; read by FPGrowth, CMine and CoMine, for example.
- temporal: ``3<TAB>a<TAB>c<TAB>f``, the timestamp first; read by PFPGrowth, PPPGrowth and LPPGrowth.
- utility: ``a<TAB>c:9:4<TAB>5``, the items, the transaction utility and the utility of every item; read by EFIM.
- utilityNumbered: ``1<TAB>3:9:4<TAB>5``, a utility database whose items are numbers; read by UPGrowth.
- utilityTemporal: ``3<TAB>a<TAB>c:9:4<TAB>5``, a utility database with timestamps.
- utilityBounded: ``a<TAB>c:9:4<TAB>5:9<TAB>9``, a utility database with a fourth section that holds an upper
  bound of the utility of every item; read by SHUIM, SHUFIM and TKSHUIM.
- uncertain: ``a<TAB>c:0.5<TAB>0.9``, the items and their existential probabilities; read by PUFGrowth.
- uncertainBracketed: ``a(0.5)<TAB>c(0.9)``, every item followed by its probability; read by CUFPTree and TUFP.
- uncertainTemporal: ``3<TAB>a<TAB>c:0.5<TAB>0.9``; read by UPFPGrowth.
- fuzzy: ``a<TAB>c:4<TAB>11``, the items and their quantities; read by FFIMiner and FFSPMiner.
- fuzzyMemberships: ``a<TAB>c:0.33<TAB>0.92``, the items and their fuzzy memberships in [0, 1]; read by
  FuzzyCMine and MFFIMiner.
- fuzzyTemporal: ``3<TAB>a<TAB>c:4<TAB>11``; read by FPFPMiner and FGPFPMiner.
- fuzzyTimeSections: ``3:a<TAB>c:4<TAB>11``, the timestamp in a section of its own; read by F3PMiner.
- neighbours: ``a<TAB>b<TAB>c<TAB>d``, an item followed by its neighbours; the second input of the
  georeferenced (spatial) algorithms.
- weights: ``a<TAB>0.6``, an item and its weight; the second input of WFIM, WUFIM and WFRIMiner.
- minimumSupports: ``a<TAB>8``, an item and its minimum support; the second input of CFPGrowth and MSECLAT.
- sequence: ``a<TAB>c<TAB>-1<TAB>b<TAB>-1``, every itemset closed by -1; read by GSP, SPADE and SPAM.
- sequenceColons: ``a c:b:``, every itemset closed by a colon; read by PrefixSpan.
- binaryMatrix: a header of item names, then one row of 0 and 1 per transaction; read by BinaryApriori.
- dnaSequences: a table with an identifier and a string of the letters A, C, G and T; read by PositionMining.
- graph: ``t # 0``, then ``v <vertex> <label>`` and ``e <vertex> <vertex> <label>`` lines; read by GSpan and TKG.

**How each kind is stored in each file format**

The kinds in SCHEMA_KINDS have a schema of named columns (``PAMI._databaseIO.databaseSchemas``), so a parquet,
feather, json, jsonl or xlsx file holds one column per section of the line. The kinds in LINE_KINDS have no
named sections; there a record is stored as the array of the values of its line, and an xlsx row holds one value
per cell. The two tables in TABLE_KINDS are read with pandas, so every format holds them as a table with named
columns. A graph database spans several lines per record, so it can only be stored in a text file.

The text files with the extensions txt and tsv separate the values by a tab, and the csv files by a comma; the
separator is given to the algorithm with its ``sep`` argument (see sepOf).
"""

import os as _os
import random as _random

from PAMI import _databaseIO as _dbIO

ITEMS = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']
SIZE = 40
SEED = 2026
SEP = '\t'

#: every file format in which an input database can be stored
FORMATS = ('txt', 'csv', 'tsv', 'parquet', 'feather', 'json', 'jsonl', 'xlsx')
#: the formats that are not plain text
BINARY_FORMATS = ('parquet', 'feather', 'json', 'jsonl', 'xlsx')

#: the kinds that have a schema of named columns in PAMI._databaseIO, with the name of that schema
SCHEMA_OF = {'transactional': 'transactional', 'temporal': 'temporal', 'utility': 'utility',
             'utilityNumbered': 'utility', 'utilityTemporal': 'utilityTemporal', 'uncertain': 'uncertain',
             'uncertainTemporal': 'uncertainTemporal', 'fuzzy': 'fuzzy', 'fuzzyMemberships': 'fuzzy',
             'fuzzyTemporal': 'fuzzyTemporal'}
SCHEMA_KINDS = tuple(SCHEMA_OF)
#: the kinds whose records are stored as arrays of values
LINE_KINDS = ('utilityBounded', 'uncertainBracketed', 'fuzzyTimeSections', 'neighbours', 'weights',
              'minimumSupports', 'sequence', 'sequenceColons')
#: the kinds that are tables with named columns, read with pandas
TABLE_KINDS = ('binaryMatrix', 'dnaSequences')
#: the kinds that only a text file can hold, since a record spans several lines
TEXT_ONLY_KINDS = ('graph',)
KINDS = SCHEMA_KINDS + LINE_KINDS + TABLE_KINDS + TEXT_ONLY_KINDS


def sepOf(fileFormat):
    """The separator of the values in a file of this format: a comma in a csv file, otherwise a tab"""
    return ',' if fileFormat == 'csv' else SEP


def formatsOf(kind):
    """The file formats in which a database of this kind can be stored"""
    return ('txt',) if kind in TEXT_ONLY_KINDS else FORMATS


def _transactions(rng, items=ITEMS):
    return [rng.sample(items, rng.randint(2, 5)) for _ in range(SIZE)]


def _timestamps(rng):
    stamps, now = [], 0
    for _ in range(SIZE):
        now += rng.choice([1, 1, 1, 2, 3])
        stamps.append(now)
    return stamps


def records(kind, seed=SEED):
    """
    The records of a database whose kind has a schema of named columns

    :param kind: one of SCHEMA_KINDS
    :param seed: seed of the random generator
    :return: one dictionary per record, whose keys are the column names of the schema
    """
    schema = SCHEMA_OF[kind]
    rng = _random.Random(seed)
    names = [str(number) for number in range(1, len(ITEMS) + 1)] if kind == 'utilityNumbered' else ITEMS
    transactions = _transactions(rng, names)
    stamps = _timestamps(rng)
    rows = []
    for stamp, row in zip(stamps, transactions):
        record = {'Transactions': row}
        if 'emporal' in schema:
            record['TS'] = stamp
        if schema.startswith('utility'):
            record['Utilities'] = [rng.randint(1, 9) for _ in row]
            record['UtilitySum'] = sum(record['Utilities'])
        elif schema.startswith('uncertain'):
            record['Probabilities'] = [round(rng.uniform(0.4, 1.0), 2) for _ in row]
        elif schema.startswith('fuzzy'):
            values = [rng.randint(1, 12) for _ in row]
            record['FuzzyValues'] = [round(value / 12, 2) for value in values] if kind == 'fuzzyMemberships' else values
        rows.append(record)
    return rows


def _neighbours():
    # every item is a neighbour of the next three items in the circular order a, b, ..., h, and vice versa
    relation = {item: set() for item in ITEMS}
    for index, item in enumerate(ITEMS):
        for step in (1, 2, 3):
            other = ITEMS[(index + step) % len(ITEMS)]
            relation[item].add(other)
            relation[other].add(item)
    return [[item] + sorted(relation[item]) for item in ITEMS]


def _sequences(seed):
    rng = _random.Random(seed)
    return [[sorted(rng.sample(ITEMS[:6], rng.randint(1, 2))) for _ in range(rng.randint(2, 4))]
            for _ in range(SIZE)]


def _graphs(seed):
    rng = _random.Random(seed)
    rows = []
    for graphId in range(12):
        rows.append('t # %d' % graphId)
        size = rng.randint(3, 5)
        for vertex in range(size):
            rows.append('v %d %d' % (vertex, rng.randint(1, 3)))
        edges = {(vertex - 1, vertex) for vertex in range(1, size)}
        if size > 3:
            edges.add((0, size - 1))
        for first, second in sorted(edges):
            rows.append('e %d %d %d' % (first, second, rng.randint(1, 2)))
    return rows


#: separator of the columns of the text file of a table, whatever the extension: BinaryApriori splits the
#: lines of a txt file on white space, and PositionMining reads its file with pandas.read_csv
TABLE_SEP = {'binaryMatrix': '\t', 'dnaSequences': ','}


def table(kind, seed=SEED):
    """The example database of a table kind (binaryMatrix or dnaSequences) as a pandas dataframe"""
    import pandas as pd
    if kind == 'binaryMatrix':
        transactions = [record['Transactions'] for record in records('transactional', seed)]
        return pd.DataFrame([[int(item in row) for item in ITEMS] for row in transactions], columns=ITEMS)
    if kind == 'dnaSequences':
        rng = _random.Random(seed)
        sequences = [''.join(rng.choice('ACGT') for _ in range(rng.randint(20, 30))) for _ in range(12)]
        return pd.DataFrame({'Id': range(1, len(sequences) + 1), 'Sequence': sequences})
    raise ValueError("'%s' is not a table" % kind)


def tableSep(kind, fileFormat):
    """The separator of the columns of the text file of a table"""
    return ',' if fileFormat == 'csv' else TABLE_SEP[kind]


def lines(kind, seed=SEED, sep=SEP):
    """
    The lines of the text file of a database

    :param kind: one of KINDS
    :param seed: seed of the random generator
    :param sep: separator of the values in a line
    :return: list of lines, without line ends
    """
    if kind in SCHEMA_KINDS:
        schema = _dbIO.databaseSchemas[SCHEMA_OF[kind]]
        return [_dbIO._recordToLine(schema, [record[name] for name in schema], sep) for record in records(kind, seed)]
    if kind == 'utilityBounded':
        # the upper bound of the utility of an item in a transaction is the utility of the transaction
        return ['%s:%s' % (line, sep.join([line.split(':')[1]] * len(line.split(':')[2].split(sep))))
                for line in lines('utility', seed, sep)]
    if kind == 'uncertainBracketed':
        return [sep.join('%s(%s)' % pair for pair in zip(record['Transactions'], record['Probabilities']))
                for record in records('uncertain', seed)]
    if kind == 'fuzzyTimeSections':
        return ['%s:%s:%s' % (record['TS'], sep.join(record['Transactions']), sep.join(map(str, record['FuzzyValues'])))
                for record in records('fuzzyTemporal', seed)]
    if kind == 'neighbours':
        return [sep.join(row) for row in _neighbours()]
    if kind == 'weights':
        return ['%s%s%s' % (item, sep, weight) for item, weight in zip(ITEMS, [0.6, 0.9, 0.4, 0.8, 0.5, 0.7, 0.3, 1.0])]
    if kind == 'minimumSupports':
        return ['%s%s%d' % (item, sep, support) for item, support in zip(ITEMS, [8, 6, 10, 7, 9, 6, 8, 7])]
    if kind == 'sequence':
        return [sep.join(sep.join(itemset + ['-1']) for itemset in sequence) for sequence in _sequences(seed)]
    if kind == 'sequenceColons':
        return [''.join(' '.join(itemset) + ':' for itemset in sequence) for sequence in _sequences(seed)]
    if kind == 'graph':
        return _graphs(seed)
    if kind in TABLE_KINDS:
        frame = table(kind, seed)
        sep = TABLE_SEP[kind] if sep == SEP else sep
        return [sep.join(map(str, frame.columns))] + [sep.join(map(str, row)) for row in frame.itertuples(index=False)]
    raise ValueError("Unknown kind of database '%s'. The kinds are: %s" % (kind, ', '.join(KINDS)))


def _writeLines(rows, oFile, fileFormat, sep):
    """To store records that are arrays of values, in a file of any format"""
    if fileFormat in _dbIO.textFormats:
        with open(oFile, 'w', encoding='utf-8') as f:
            f.write(''.join(line + '\n' for line in rows))
        return
    values = [line.split(sep) for line in rows]
    if fileFormat in ('parquet', 'feather'):
        import pyarrow
        data = pyarrow.table({'Values': pyarrow.array(values, type=pyarrow.list_(pyarrow.string()))})
        if fileFormat == 'parquet':
            import pyarrow.parquet
            pyarrow.parquet.write_table(data, oFile)
        else:
            import pyarrow.feather
            pyarrow.feather.write_feather(data, oFile)
    elif fileFormat in ('json', 'jsonl'):
        import json
        with open(oFile, 'w', encoding='utf-8') as f:
            if fileFormat == 'json':
                json.dump(values, f, ensure_ascii=False, separators=(',', ':'))
            else:
                f.write(''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n' for row in values))
    elif fileFormat == 'xlsx':
        import openpyxl
        workbook = openpyxl.Workbook(write_only=True)
        sheet = workbook.create_sheet('Database')
        for row in values:
            sheet.append(row)
        workbook.save(oFile)
    else:
        raise ValueError("Unknown file format '%s'" % fileFormat)


def _writeTable(frame, oFile, fileFormat, sep):
    if fileFormat in _dbIO.textFormats:
        frame.to_csv(oFile, index=False, sep=sep)
    elif fileFormat == 'parquet':
        frame.to_parquet(oFile, index=False)
    elif fileFormat == 'feather':
        frame.to_feather(oFile)
    elif fileFormat == 'json':
        frame.to_json(oFile, orient='records')
    elif fileFormat == 'jsonl':
        frame.to_json(oFile, orient='records', lines=True)
    elif fileFormat == 'xlsx':
        _dbIO.saveTable(frame, oFile, fileFormat)
    else:
        raise ValueError("Unknown file format '%s'" % fileFormat)


def writeDatabase(kind, oFile, seed=SEED):
    """
    To store the example database of a kind in a file, whose format is taken from its extension. A csv file
    separates the values by a comma, and every other text file by a tab.

    :param kind: one of KINDS
    :param oFile: name of the output file
    :param seed: seed of the random generator
    :return: oFile
    """
    fileFormat = _dbIO.getFileFormat(oFile)
    if fileFormat not in formatsOf(kind):
        raise ValueError("A database of kind '%s' cannot be stored in a %s file" % (kind, fileFormat))
    sep = sepOf(fileFormat)
    if kind in TABLE_KINDS:
        _writeTable(table(kind, seed), oFile, fileFormat, tableSep(kind, fileFormat))
    elif kind in SCHEMA_KINDS and fileFormat not in _dbIO.textFormats:
        if kind == 'transactional':
            _dbIO.writeTransactionalDatabase([record['Transactions'] for record in records(kind, seed)], oFile)
        else:
            _dbIO.writeDatabase(records(kind, seed), oFile, SCHEMA_OF[kind])
    else:
        _writeLines(lines(kind, seed, sep), oFile, fileFormat, sep)
    return oFile


def dataFrame(kind, seed=SEED):
    """
    The example database of a kind as a pandas dataframe, in the representation that the algorithms read: a
    transactional database has a column ``Transactions`` of item lists, and a temporal one a column ``TS`` as
    well. A table is the table itself. The other kinds have one column ``Transactions`` of text lines.
    """
    import pandas as pd
    if kind in TABLE_KINDS:
        return table(kind, seed)
    if kind == 'transactional':
        return pd.DataFrame({'Transactions': [record['Transactions'] for record in records(kind, seed)]})
    if kind == 'temporal':
        rows = records(kind, seed)
        return pd.DataFrame({'TS': [row['TS'] for row in rows], 'Transactions': [row['Transactions'] for row in rows]})
    return pd.DataFrame({'Transactions': lines(kind, seed)})


def writeAll(folder, seed=SEED, kinds=KINDS):
    """
    To store the example database of every kind in every format in which it can be stored

    :param folder: output folder, created when missing
    :param seed: seed of the random generator
    :param kinds: the kinds of databases to store
    :return: dictionary from (kind, format) to the name of the file
    """
    _os.makedirs(folder, exist_ok=True)
    files = {}
    for kind in kinds:
        for fileFormat in formatsOf(kind):
            files[kind, fileFormat] = writeDatabase(kind, _os.path.join(folder, '%s.%s' % (kind, fileFormat)), seed)
    return files
