"""
Tests that the algorithms outside frequentPattern/basic read their databases from every supported file format
and save their patterns in every supported file format.

One algorithm is taken for every kind of database. The patterns found in a parquet, feather, json, jsonl or xlsx
file must be the patterns found in the text file the database was converted from.

Run with:  pytest tests/fileFormats/test_databaseFormats.py
"""
import contextlib
import io
import json
import random

import pandas as pd
import pytest

from PAMI import _databaseIO as dbIO
from PAMI.AssociationRules.basic import confidence
from PAMI.frequentPattern.basic import FPGrowth
from PAMI.frequentPattern.closed import CHARM
from PAMI.fuzzyFrequentPattern.basic import FFIMiner
from PAMI.georeferencedFrequentPattern.basic import SpatialECLAT
from PAMI.highUtilityPattern.basic import EFIM, HMiner
from PAMI.partialPeriodicPattern.basic import PPPGrowth
from PAMI.periodicFrequentPattern.basic import PFPGrowth
from PAMI.uncertainFrequentPattern.basic import PUFGrowth
from PAMI.uncertainPeriodicFrequentPattern.basic import UPFPGrowth

pytest.importorskip("pyarrow")
pytest.importorskip("openpyxl")

FORMATS = ['parquet', 'feather', 'json', 'jsonl', 'xlsx']
ITEMS = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']

# name: (kind of database, class, arguments after the input file; 'N' stands for the file of neighbours)
ALGORITHMS = {
    'CHARM': ('transactional', CHARM.CHARM, (8,)),
    'SpatialECLAT': ('transactional', SpatialECLAT.SpatialECLAT, ('N', 5)),
    'PFPGrowth': ('temporal', PFPGrowth.PFPGrowth, (6, 30)),
    'PPPGrowth': ('temporal', PPPGrowth.PPPGrowth, (5, 6)),
    'EFIM': ('utility', EFIM.EFIM, (40,)),
    'HMiner': ('utility', HMiner.HMiner, (40,)),
    'PUFGrowth': ('uncertain', PUFGrowth.PUFGrowth, (5,)),
    'UPFPGrowth': ('uncertainTemporal', UPFPGrowth.UPFPGrowth, (4, 30)),
    'FFIMiner': ('fuzzy', FFIMiner.FFIMiner, (4,)),
}


def makeRecords(kind, seed=7, size=60):
    """A small database of the given kind, as a list of records."""
    rng = random.Random(seed)
    records, timestamp = [], 0
    for _ in range(size):
        row = rng.sample(ITEMS, rng.randint(2, 5))
        timestamp += rng.choice([1, 1, 1, 2, 3])
        record = {'Transactions': row}
        if 'emporal' in kind:
            record['TS'] = timestamp
        if kind.startswith('utility'):
            record['Utilities'] = [rng.randint(1, 9) for _ in row]
            record['UtilitySum'] = sum(record['Utilities'])
        elif kind.startswith('uncertain'):
            record['Probabilities'] = [round(rng.uniform(0.4, 1.0), 2) for _ in row]
        elif kind.startswith('fuzzy'):
            record['FuzzyValues'] = [rng.randint(1, 12) for _ in row]
        records.append(record)
    return records


@pytest.fixture(scope='module')
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp('databases')


@pytest.fixture(scope='module')
def databases(folder):
    """Every kind of database stored as a text file and in every other format."""
    paths = {}
    for kind in dbIO.databaseSchemas:
        records = makeRecords(kind)
        for extension in ['txt'] + FORMATS:
            paths[kind, extension] = str(folder / ('%s.%s' % (kind, extension)))
            dbIO.writeDatabase(records, paths[kind, extension], kind)
    neighbours = [[item] + [ITEMS[(index + step) % len(ITEMS)] for step in (1, 2, 3)] for index, item in enumerate(ITEMS)]
    for extension in ['txt'] + FORMATS:
        paths['neighbours', extension] = str(folder / ('neighbours.' + extension))
        dbIO.writeTransactionalDatabase(neighbours, paths['neighbours', extension])
    return paths


def mined(name, databases, extension):
    kind, algorithm, arguments = ALGORITHMS[name]
    arguments = [databases['neighbours', extension] if argument == 'N' else argument for argument in arguments]
    obj = algorithm(databases[kind, extension], *arguments)
    with contextlib.redirect_stdout(io.StringIO()):
        obj.mine()
    return obj, {str(pattern): str(value) for pattern, value in obj.getPatterns().items()}


@pytest.mark.parametrize('kind', list(dbIO.databaseSchemas))
@pytest.mark.parametrize('extension', FORMATS)
def test_every_format_gives_the_lines_of_the_text_file(kind, extension, databases):
    with dbIO.openDatabase(databases[kind, 'txt']) as f:
        expected = f.read().splitlines()
    with dbIO.openDatabase(databases[kind, extension]) as f:
        assert f.read().splitlines() == expected


@pytest.mark.parametrize('kind', list(dbIO.databaseSchemas))
def test_conversion_from_text_and_back(kind, databases, tmp_path):
    middle, back = str(tmp_path / 'middle.parquet'), str(tmp_path / 'back.txt')
    dbIO.convertDatabase(databases[kind, 'txt'], middle, kind)
    dbIO.convertDatabase(middle, back, kind)
    with open(databases[kind, 'txt']) as f, open(back) as g:
        assert g.read() == f.read()


@pytest.mark.parametrize('name', list(ALGORITHMS))
@pytest.mark.parametrize('extension', FORMATS)
def test_algorithm_reads_every_format(name, extension, databases):
    expected = mined(name, databases, 'txt')[1]
    assert len(expected) > 5
    assert mined(name, databases, extension)[1] == expected


@pytest.mark.parametrize('name', list(ALGORITHMS))
def test_algorithm_saves_in_every_format(name, databases, tmp_path):
    obj, patterns = mined(name, databases, 'txt')
    text = str(tmp_path / 'patterns.txt')
    obj.save(text)
    with open(text) as f:
        assert sum(1 for _ in f) == len(patterns)
    for fileFormat in FORMATS:
        out = str(tmp_path / ('patterns.' + fileFormat))
        obj.save(out, fileFormat=fileFormat)
        if fileFormat == 'parquet':
            frame = pd.read_parquet(out)
            assert frame.columns[0] == 'Patterns' and len(frame) == len(patterns)
            assert all(len(items) > 0 for items in frame['Patterns'])
        elif fileFormat == 'feather':
            assert len(pd.read_feather(out)) == len(patterns)
        elif fileFormat == 'json':
            with open(out) as f:
                records = json.load(f)
            assert len(records) == len(patterns) and isinstance(records[0]['Patterns'], list)
        elif fileFormat == 'jsonl':
            with open(out) as f:
                assert sum(1 for _ in f) == len(patterns)
        else:
            assert len(pd.read_excel(out)) == len(patterns)
    with pytest.raises(ValueError, match='supported file formats'):
        obj.save(str(tmp_path / 'patterns.xyz'), fileFormat='xyz')


@pytest.mark.parametrize('fileFormat', ['csv'] + FORMATS)
def test_saved_patterns_are_the_input_of_association_rules(fileFormat, databases, tmp_path):
    miner = FPGrowth.FPGrowth(databases['transactional', 'txt'], 8)
    miner.mine()
    patterns = str(tmp_path / ('patterns.' + fileFormat))
    miner.save(patterns, fileFormat=fileFormat)
    rules = confidence.confidence(patterns, 0.5)
    with contextlib.redirect_stdout(io.StringIO()):
        rules.mine()
    reference = str(tmp_path / 'reference.txt')
    miner.save(reference)
    expected = confidence.confidence(reference, 0.5)
    with contextlib.redirect_stdout(io.StringIO()):
        expected.mine()
    frame = rules.getAssociationRulesAsDataFrame()
    assert len(frame) > 5
    assert sorted(map(str, frame.values.tolist())) == sorted(map(str, expected.getAssociationRulesAsDataFrame().values.tolist()))
    out = str(tmp_path / ('rules.' + fileFormat))
    rules.save(out, fileFormat=fileFormat)
    if fileFormat != 'csv':
        assert len(dbIO.readDataFrame(out)) == len(frame)
