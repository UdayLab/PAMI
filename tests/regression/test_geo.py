"""
Regression tests for the known bugs of the geo-referenced families: georeferencedFrequentPattern,
geoReferencedPeriodicFrequentPattern, georeferencedPartialPeriodicPattern, georeferencedFrequentSequencePattern,
sequentialSpatialPattern and weightedFrequentNeighbourhoodPattern.

Every test is named after the bug it covers (the numbers are those of the bug list of the geo group). The miners
are compared with brute-force miners that follow the definitions of the patterns on small random databases.

Run with:  pytest tests/regression/test_geo.py
"""
import ast
import contextlib
import functools
import http.server
import io
import itertools
import os
import pkgutil
import random
import subprocess
import sys
import threading

import pandas as pd
import pytest

from PAMI.georeferencedFrequentPattern.basic import FSPGrowth, GeoBitGrowth, GFPGrowthLocal, SpatialECLAT
from PAMI.georeferencedFrequentPattern.basic import GFPBitDFS, GFPCBitDFS, GFPTidDFS
from PAMI.geoReferencedPeriodicFrequentPattern.basic.GPFPMiner import GPFPMiner
from PAMI.georeferencedPartialPeriodicPattern.basic.STEclat import STEclat
from PAMI.georeferencedFrequentSequencePattern.basic.GFSPminer import GFSPminer
from PAMI.sequentialSpatialPattern.basic.spatialPrefixSpan import spatialPrefixSpan
from PAMI.weightedFrequentNeighbourhoodPattern.basic.SWFPGrowth import SWFPGrowth

PYTHON = sys.executable
INF = float('inf')


# ---------------------------------------------------------------- helpers

@pytest.fixture(autouse=True)
def _keepCandidates(monkeypatch):
    """These tests inspect the candidates themselves, which miners keep only on request (keepCandidates=True)."""
    from PAMI._candidatePatterns import CandidatePatternsMixin
    monkeypatch.setattr(CandidatePatternsMixin, '_keepCandidates', True)

def quiet(function, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        function(*args)
    return out.getvalue()


def write(path, lines):
    with open(path, 'w') as f:
        f.write(''.join(line + '\n' for line in lines))
    return str(path)


def mutual(nb, a, b):
    return b in nb.get(a, ()) and a in nb.get(b, ())


def pairwise(nb, items):
    return all(mutual(nb, a, b) for a, b in itertools.combinations(sorted(items), 2))


def randomNeighbours(rng, names, symmetric=0.5, oneWay=0.15):
    """A random relation in which some pairs are listed in one direction only."""
    nb = {i: set() for i in names}
    for a, b in itertools.combinations(names, 2):
        r = rng.random()
        if r < symmetric:
            nb[a].add(b)
            nb[b].add(a)
        elif r < symmetric + oneWay:
            nb[a].add(b)
    return nb


def neighbourLines(nb):
    return ['\t'.join([i] + sorted(n)) for i, n in nb.items()]


def threshold(rng, kind, count, proportion, text, size):
    """A threshold as an int, a float proportion or a str, and its value as a count."""
    if kind == 0:
        value = rng.choice(count)
        return value, value
    if kind == 1:
        value = rng.choice(proportion)
        return value, value * size
    value = rng.choice(text)
    return value, (float(value) * size if '.' in value else int(value))


def itemsetsOf(patterns):
    return {frozenset(x for x in (k.split('\t') if isinstance(k, str) else k) if x): v for k, v in patterns.items()}


def sequenceKey(key):
    """'('a', -1, 'c', 'd', -1)' or "['a', -1]" -> (frozenset({'a'}), frozenset({'c', 'd'}))"""
    result, current = [], []
    for x in ast.literal_eval(key):
        if x == -1:
            result.append(frozenset(current))
            current = []
        else:
            current.append(x)
    return tuple(result)


def contains(sequence, pattern, gap=INF):
    ends = None
    for level, itemset in enumerate(pattern):
        candidates = [j for j, s in enumerate(sequence) if itemset <= s]
        ends = candidates if level == 0 else [j for j in candidates if any(0 < j - p < gap for p in ends)]
        if not ends:
            return False
    return True


def bruteSequences(db, nb, minSup, maxLength=INF, gap=INF):
    items, out = sorted({i for s in db for t in s for i in t}), {}

    def grow(pattern):
        extensions = []
        for i in items:
            if len(pattern) < maxLength:
                extensions.append(pattern + (frozenset([i]),))
            if pattern and i > max(pattern[-1]):
                extensions.append(pattern[:-1] + (pattern[-1] | {i},))
        for e in extensions:
            if not pairwise(nb, set().union(*e)):
                continue
            support = sum(1 for s in db if contains(s, e, gap))
            if support >= minSup and support > 0:
                out[e] = support
                grow(e)
    grow(())
    return out


def randomSequences(rng):
    names = rng.choice([list('abcde'), ['x1', 'x2', 'y', 'zz', 'w']])
    db = [[set(rng.sample(names, rng.randint(1, 3))) for _ in range(rng.randint(1, 4))]
          for _ in range(rng.randint(3, 8))]
    return names, db, randomNeighbours(rng, names, 0.6, 0.1)


def sequenceLines(db):
    return [' -1 '.join(' '.join(sorted(s)) for s in sequence) + ' -1 -2' for sequence in db]


# the running example of the geo-referenced frequent-pattern miners
A, B, C, F, D = "Point(0 0)", "Point(0 1)", "Point(1 0)", "Point(2 0)", "Point(5 5)"
EXAMPLE = [[A, B, C, F], [A, B, C], [A, B, F], [A, C, F, D], [B, C, D], [A, F, D], [A, B, C]]
EXAMPLE_NB = {A: [B, C], B: [A, C], C: [A, B, F], F: [C], D: []}


def gfpMiners():
    """The geo-referenced frequent-pattern miners that can run here, with their options."""
    miners = [(FSPGrowth.FSPGrowth, {}), (FSPGrowth.SpatialFPGrowth, {}), (SpatialECLAT.SpatialECLAT, {}),
              (GeoBitGrowth.GeoBitGrowth, {}), (GeoBitGrowth.GeoBitGrowthNoMerge, {}),
              (GFPGrowthLocal.GFPGrowthLocal, {}), (GFPBitDFS.GFPBitDFS, {}), (GFPCBitDFS.GFPCBitDFS, {}),
              (GFPTidDFS.GFPTidDFS, {})]
    try:
        import numba  # noqa: F401
    except ImportError:
        return miners
    from PAMI.georeferencedFrequentPattern.basic import PGeoBitGrowth, GFPBitDFSPlus, GFPTidDFSPlus
    return miners + [(PGeoBitGrowth.PGeoBitGrowth, {'threads': 2}), (PGeoBitGrowth.PGeoBitGrowth, {'fastio': False}),
                     (PGeoBitGrowth.PGeoBitGrowth1, {}), (GFPBitDFSPlus.GFPBitDFSPlus, {}),
                     (GFPTidDFSPlus.GFPTidDFSPlus, {})]


# ---------------------------------------------------------------- georeferencedFrequentPattern
def test_bug01_pgeobitgrowth_mines_without_a_fastio_module(tmp_path):
    pytest.importorskip('numba')
    code = """
import sys
sys.modules['fastio'] = None          # no top-level module fastio, as in a standard installation
import pandas as pd
from PAMI.georeferencedFrequentPattern.basic.PGeoBitGrowth import PGeoBitGrowth, PGeoBitGrowth1
from PAMI.georeferencedFrequentPattern.basic.FSPGrowth import FSPGrowth
db, nb = sys.argv[1], sys.argv[2]
results = []
for miner in (PGeoBitGrowth(db, nb, 3), PGeoBitGrowth(db, nb, 3, fastio=False), PGeoBitGrowth1(db, nb, 3),
              PGeoBitGrowth(pd.read_csv(db, sep='|', header=None, names=['Transactions']), nb, 3), FSPGrowth(db, nb, 3)):
    miner.mine()
    results.append({frozenset(k.split('\\t')): v for k, v in miner.getPatterns().items()})
assert all(r == results[-1] for r in results) and len(results[-1]) == 9, results
print('OK')
"""
    db = write(tmp_path / 'db.txt', ['\t'.join(t) for t in EXAMPLE])
    nb = write(tmp_path / 'nb.txt', neighbourLines(EXAMPLE_NB))
    done = subprocess.run([PYTHON, '-c', code, db, nb], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and 'OK' in done.stdout, done.stderr[-2000:]


@pytest.mark.parametrize('module', ['GFPBitDFSPlus', 'GFPCBitDFSPlus', 'GFPTidDFSPlus', 'PGeoBitGrowth', '_gfpFastIO'])
def test_bug02_missing_numba_raises_a_clear_import_error(module):
    code = ("import sys\nsys.modules['numba'] = None\n"
            "try:\n    import PAMI.georeferencedFrequentPattern.basic.%s\n"
            "except ImportError as e:\n    print(type(e).__name__, e)\n" % module)
    done = subprocess.run([PYTHON, '-c', code], capture_output=True, text=True, timeout=120)
    assert done.stdout.startswith('ImportError') and 'pip install pami[fast]' in done.stdout, done.stdout + done.stderr


def test_bug03_geobit_miners_measure_memory_and_print_a_message():
    db = pd.DataFrame({'Transactions': EXAMPLE})
    nb = pd.DataFrame({'items': list(EXAMPLE_NB), 'Neighbours': list(EXAMPLE_NB.values())})
    miners = [(c, o) for c, o in gfpMiners() if c.__name__.startswith(('GeoBit', 'GFPGrowthLocal', 'PGeoBit'))]
    assert len(miners) >= 3
    for cls, options in miners:
        miner = cls(db, nb, 3, **options)
        miner._candidatePatterns = {('stale',): None}
        message = quiet(miner.mine)
        assert 'successfully generated using %s' % cls.__name__ in message
        assert miner.getMemoryRSS() > 0 and miner.getMemoryUSS() > 0
        # the stale candidates are replaced by those of this run (5 items and 5 items of local bases)
        candidates = miner.getCandidatePatterns()
        assert ('stale',) not in candidates and len(candidates) == miner.getNumberOfCandidates() == 10
        assert len(miner.getPatterns()) == 9


def test_bug04_asymmetric_neighbourhood_gives_the_patterns_of_the_definition(tmp_path):
    # a lists b, but b does not list a: {a, b} is not a pattern, whatever the miner
    db = write(tmp_path / 'db.txt', ['a\tb', 'a\tb', 'a\tb\tc', 'b\tc'])
    nb = write(tmp_path / 'nb.txt', ['a\tb', 'b\tc', 'c\tb'])
    expected = {frozenset('a'): 3, frozenset('b'): 4, frozenset('c'): 2, frozenset('bc'): 2}
    for cls, options in gfpMiners():
        miner = cls(db, nb, 2, **options)
        quiet(miner.mine)
        assert itemsetsOf(miner.getPatterns()) == expected, cls.__name__


def test_bug04_all_gfp_miners_equal_brute_force_on_random_databases(tmp_path):
    rng = random.Random(7)
    for trial in range(40):
        names = rng.choice([list('abcdefg'), ['i1', 'i2', 'i10', 'Point(0 0)', 'Point(1 0)', 'x', 'y']])
        db = [rng.sample(names, rng.randint(1, 5)) for _ in range(rng.randint(3, 15))]
        nb = randomNeighbours(rng, names, 0.5, 0.0 if trial % 2 == 0 else 0.3)
        minSup, count = threshold(rng, trial % 3, [1, 2, 3, 4], [0.1, 0.25, 0.4], ['2', '0.3'], len(db))
        expected = {}
        for k in range(1, len(names) + 1):
            for c in itertools.combinations(names, k):
                support = sum(1 for t in db if set(c) <= set(t))
                if support >= count and support > 0 and pairwise(nb, c):
                    expected[frozenset(c)] = support
        iFile = write(tmp_path / 'db.txt', ['\t'.join(t) for t in db])
        nFile = write(tmp_path / 'nb.txt', neighbourLines(nb))
        for cls, options in gfpMiners():
            miner = cls(iFile, nFile, minSup, **options)
            for _ in range(2):      # a second call of mine() gives the same patterns
                quiet(miner.mine)
                assert itemsetsOf(miner.getPatterns()) == expected, (cls.__name__, options, trial)


@pytest.mark.parametrize('cls', [FSPGrowth.FSPGrowth, SpatialECLAT.SpatialECLAT])
def test_bug05_missing_file_raises_instead_of_exiting(cls, tmp_path):
    nb = write(tmp_path / 'nb.txt', ['a\tb'])
    with pytest.raises(FileNotFoundError):
        quiet(cls(str(tmp_path / 'missing.txt'), nb, 1).mine)
    db = write(tmp_path / 'db.txt', ['a\tb'])
    with pytest.raises(FileNotFoundError):
        quiet(cls(db, str(tmp_path / 'missing.txt'), 1).mine)


@pytest.mark.parametrize('module', ['FSPGrowth', 'SpatialECLAT', 'GFPBitDFS'])
def test_terminal_programs_of_gfp_miners_print_a_usage_line(module, tmp_path):
    done = subprocess.run([PYTHON, '-m', 'PAMI.georeferencedFrequentPattern.basic.' + module],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 1 and 'Usage' in done.stdout


# ---------------------------------------------------------------- geoReferencedPeriodicFrequentPattern
def brutePeriodicFrequent(db, nb, minSup, maxPer):
    items, last, out = sorted({i for _, t in db for i in t}), max(s for s, _ in db), {}
    for k in range(1, len(items) + 1):
        for c in itertools.combinations(items, k):
            ts = [s for s, t in db if set(c) <= set(t)]
            if not ts or len(ts) < minSup or not pairwise(nb, c):
                continue
            periodicity = max(b - a for a, b in zip([0] + ts, ts + [last]))
            if periodicity <= maxPer:
                out[frozenset(c)] = (len(ts), periodicity)
    return out


def test_bug06_periodicity_ends_at_the_last_timestamp(tmp_path):
    db = write(tmp_path / 'db.txt', ['10\ta\tb', '20\ta', '30\ta\tb'])
    nb = write(tmp_path / 'nb.txt', ['a\tb', 'b\ta'])
    miner = GPFPMiner(db, nb, 1, 20)
    quiet(miner.mine)
    patterns = {frozenset(k): tuple(v) for k, v in miner.getPatterns().items()}
    assert patterns == {frozenset('a'): (3, 10), frozenset('b'): (2, 20), frozenset('ab'): (2, 20)}


def test_bug06_gpfpminer_equals_brute_force_on_random_databases(tmp_path):
    rng = random.Random(11)
    for trial in range(60):
        names = list('abcdef')
        n = rng.randint(4, 14)
        stamps = sorted(rng.sample(range(1, 30), n))
        db = [(s, rng.sample(names, rng.randint(1, 4))) for s in stamps]
        nb = randomNeighbours(rng, names)
        minSup, sCount = threshold(rng, trial % 3, [1, 2, 3, 4], [0.2, 0.3], ['2', '0.25'], n)
        maxPer, pCount = threshold(rng, trial % 3, [4, 8, 15], [0.9, 1.5], ['8', '1.2'], stamps[-1])
        expected = brutePeriodicFrequent(db, nb, sCount, pCount)
        inputs = [(write(tmp_path / 'db.txt', ['\t'.join([str(s)] + t) for s, t in db] + ['']),
                   write(tmp_path / 'nb.txt', neighbourLines(nb)))]
        if trial % 4 == 0:
            inputs.append((pd.DataFrame({'TS': stamps, 'Transactions': [t for _, t in db]}),
                           pd.DataFrame({'Neighbours': [[i] + sorted(nb[i]) for i in names]})))
        for iFile, nFile in inputs:
            miner = GPFPMiner(iFile, nFile, minSup, maxPer)
            for _ in range(2):
                quiet(miner.mine)
                assert {frozenset(k): tuple(v) for k, v in miner.getPatterns().items()} == expected, trial


@pytest.mark.parametrize('stamps', [[1, 2, 3], [[1], [2], [3]], ['10', '20', '30']])
def test_bug07_data_frame_with_a_ts_column(stamps):
    transactions = [['a', 'b'], ['a'], ['a', 'b']]
    nbFrame = pd.DataFrame({'Neighbours': [['a', 'b'], ['b', 'a']]})
    first = int(stamps[0][0] if isinstance(stamps[0], list) else stamps[0])
    gpfp = GPFPMiner(pd.DataFrame({'TS': stamps, 'Transactions': transactions}), nbFrame, 2, 100)
    quiet(gpfp.mine)
    assert {frozenset(k): v[0] for k, v in gpfp.getPatterns().items()} == {frozenset('a'): 3, frozenset('b'): 2,
                                                                          frozenset('ab'): 2}
    assert gpfp.getPatterns()[('a',)][1] == first
    steclat = STEclat(pd.DataFrame({'TS': stamps, 'Transactions': transactions}), nbFrame, 1, 100)
    quiet(steclat.mine)
    assert {frozenset(k): v for k, v in steclat.getPatterns().items()} == {frozenset('a'): 2, frozenset('b'): 1,
                                                                         frozenset('ab'): 1}


def test_bug08_gpfpminer_message_names_gpfpminer(tmp_path):
    db = write(tmp_path / 'db.txt', ['1\ta\tb', '2\ta'])
    nb = write(tmp_path / 'nb.txt', ['a\tb', 'b\ta'])
    message = quiet(GPFPMiner(db, nb, 1, 5).mine)
    assert 'GPFPMiner' in message and 'SpatialEclat' not in message


def test_bug09_neighbour_map_holds_only_items(tmp_path):
    db = write(tmp_path / 'db.txt', ['1\ta\tb\tc', '2\ta\tb\tc', '3\ta\tb\tc'])
    nb = write(tmp_path / 'nb.txt', ['a\tb\tc', 'b\ta\tc', 'c\ta\tb'])
    miner = GPFPMiner(db, nb, 2, 3)
    quiet(miner.mine)
    assert len(miner.getPatterns()) == 7
    assert all(isinstance(key, str) for key in miner._NeighboursMap)
    frame = miner.getPatternsAsDataFrame()
    assert not any(p.endswith(('\t', ' ')) for p in frame['Patterns'])


def test_gpfpminer_terminal_program_prints_a_usage_line():
    done = subprocess.run([PYTHON, '-m', 'PAMI.geoReferencedPeriodicFrequentPattern.basic.GPFPMiner'],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 1 and 'Usage' in done.stdout


# ---------------------------------------------------------------- georeferencedPartialPeriodicPattern
def brutePartialPeriodic(db, nb, minPS, maxIAT):
    items, out = sorted({i for _, t in db for i in t}), {}
    for k in range(1, len(items) + 1):
        for c in itertools.combinations(items, k):
            ts = [s for s, t in db if set(c) <= set(t)]
            ps = sum(1 for a, b in zip(ts, ts[1:]) if b - a <= maxIAT)
            if ts and ps >= minPS and pairwise(nb, c):
                out[frozenset(c)] = ps
    return out


def test_bug10_steclat_items_of_a_pattern_are_pairwise_neighbours(tmp_path):
    # y and z are neighbours of x, but not of each other: {x, y, z} is not a pattern
    db = write(tmp_path / 'st.txt', ['1\tx\ty\tz', '2\tx\ty\tz', '3\tx\ty\tz', '4\tx'])
    nb = write(tmp_path / 'nb.txt', ['x\ty\tz', 'y\tx', 'z\tx'])
    miner = STEclat(db, nb, 2, 1)
    quiet(miner.mine)
    patterns = {frozenset(k): v for k, v in miner.getPatterns().items()}
    assert frozenset('xyz') not in patterns
    assert patterns == {frozenset('x'): 3, frozenset('y'): 2, frozenset('z'): 2, frozenset('xy'): 2,
                        frozenset('xz'): 2}


def test_bug10_steclat_equals_brute_force_on_random_databases(tmp_path):
    rng = random.Random(5)
    for trial in range(60):
        names = list('abcdef')
        n = rng.randint(4, 14)
        stamps = sorted(rng.sample(range(1, 30), n))
        db = [(s, rng.sample(names, rng.randint(1, 4))) for s in stamps]
        nb = randomNeighbours(rng, names)
        minPS, psCount = threshold(rng, trial % 3, [1, 2, 3, 4], [0.15, 0.3], ['2', '0.25'], n)
        maxIAT, iatCount = threshold(rng, trial % 3, [1, 3, 5], [0.2, 0.4], ['3', '0.3'], stamps[-1])
        expected = brutePartialPeriodic(db, nb, psCount, iatCount)
        inputs = [(write(tmp_path / 'db.txt', ['\t'.join([str(s)] + t) for s, t in db] + ['']),
                   write(tmp_path / 'nb.txt', neighbourLines(nb) + ['']))]
        if trial % 4 == 0:
            inputs.append((pd.DataFrame({'TS': stamps, 'Transactions': [t for _, t in db]}),
                           pd.DataFrame({'Neighbours': [[i] + sorted(nb[i]) for i in names]})))
        for iFile, nFile in inputs:
            miner = STEclat(iFile, nFile, minPS, maxIAT)
            for _ in range(2):
                quiet(miner.mine)
                patterns = miner.getPatterns()
                assert {frozenset(k): v for k, v in patterns.items()} == expected, trial
                assert len(patterns) == len(expected)


def test_bug11_blank_lines_are_skipped(tmp_path):
    db = write(tmp_path / 'db.txt', ['1\ta\tb', '', '2\ta\tb', '   ', '3\ta'])
    nb = write(tmp_path / 'nb.txt', ['a\tb', '', 'b\ta', ''])
    miner = STEclat(db, nb, 1, 1)
    quiet(miner.mine)
    assert {frozenset(k): v for k, v in miner.getPatterns().items()} == {frozenset('a'): 2, frozenset('b'): 1,
                                                                       frozenset('ab'): 1}


def test_bug12_steclat_terminal_program_and_message(tmp_path):
    db = write(tmp_path / 'db.txt', ['1\ta\tb', '2\ta\tb'])
    nb = write(tmp_path / 'nb.txt', ['a\tb', 'b\ta'])
    out = str(tmp_path / 'out.txt')
    done = subprocess.run([PYTHON, '-m', 'PAMI.georeferencedPartialPeriodicPattern.basic.STEclat', db, out, nb, '1', '1'],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count('successfully') == 1 and 'STEclat' in done.stdout and 'SpatialEclat' not in done.stdout
    assert len(open(out).read().splitlines()) == 3
    done = subprocess.run([PYTHON, '-m', 'PAMI.georeferencedPartialPeriodicPattern.basic.STEclat'],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 1 and 'Usage' in done.stdout
    miner = STEclat(db, nb, 1, 1)
    quiet(miner.mine)
    assert not any(p.endswith(' ') for p in miner.getPatternsAsDataFrame()['Patterns'])


# ---------------------------------------------------------------- georeferencedFrequentSequencePattern
def test_bug13_sequence_family_modules_are_found_by_walk_packages():
    import PAMI.georeferencedFrequentSequencePattern as family
    names = {m.name for m in pkgutil.walk_packages(family.__path__, family.__name__ + '.')}
    assert 'PAMI.georeferencedFrequentSequencePattern.basic.GFSPminer' in names
    assert 'PAMI.georeferencedFrequentSequencePattern.basic.GFSP_Miner' in names


def test_bug14_gfsp_miner_imports_and_mines(tmp_path):
    from PAMI.georeferencedFrequentSequencePattern.basic.GFSP_Miner import GFSP_Miner
    db = write(tmp_path / 'seq.txt', ['a -1 b c -1 d -1 -2', 'a b -1 c -1 -2', 'a -1 c -1 d -1 -2',
                                      'b -1 a c -1 d -1 -2'])
    nb = write(tmp_path / 'nb.txt', ['a\tb\tc\td', 'b\ta\tc', 'c\ta\tb\td', 'd\ta\tc'])
    miner = GFSP_Miner(db, nb, 2)
    message = quiet(miner.mine)
    assert 'Apriori' not in message
    reference = GFSPminer(db, nb, 2)
    quiet(reference.mine)
    assert miner.getPatterns() == reference.getPatterns() and len(miner.getPatterns()) == 9
    out = str(tmp_path / 'out.txt')
    done = subprocess.run([PYTHON, '-m', 'PAMI.georeferencedFrequentSequencePattern.basic.GFSP_Miner', db, out, nb, '2'],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and len(open(out).read().splitlines()) == 9, done.stderr


def test_bug15_gfspminer_does_not_print_the_database(tmp_path):
    db = write(tmp_path / 'seq.txt', ['a -1 b -1 -2', 'a -1 b -1 -2'])
    nb = write(tmp_path / 'nb.txt', ['a\tb', 'b\ta'])
    message = quiet(GFSPminer(db, nb, 2).mine)
    assert message.strip() == 'Frequent patterns were generated successfully using GFSPMiner algorithm'


@pytest.mark.parametrize('cls', [GFSPminer, spatialPrefixSpan])
def test_bug16_sequence_miners_read_data_frames(cls, tmp_path):
    sequences = [[['a'], ['b', 'c'], ['d']], [['a', 'b'], ['c']], [['a'], ['c'], ['d']], [['b'], ['a', 'c'], ['d']]]
    nbFrame = pd.DataFrame({'items': list('abcd'), 'Neighbours': [list('bcd'), list('ac'), list('abd'), list('ac')]})
    nbFile = write(tmp_path / 'nb.txt', ['a\tb\tc\td', 'b\ta\tc', 'c\ta\tb\td', 'd\ta\tc'])
    dbFile = write(tmp_path / 'seq.txt', sequenceLines([[set(s) for s in q] for q in sequences]))
    rows = [(k, itemset) for k, q in enumerate(sequences) for itemset in q]
    frames = [pd.DataFrame({'Transactions': sequences}),
              pd.DataFrame({'tid': [r[0] for r in rows], 'Transactions': [r[1] for r in rows]}),
              pd.DataFrame({'Transactions': sequenceLines([[set(s) for s in q] for q in sequences])})]
    reference = cls(dbFile, nbFile, 2)
    quiet(reference.mine)
    assert len(reference.getPatterns()) == 9
    for frame in frames:
        for nb in (nbFrame, nbFile):
            miner = cls(frame, nb, 2)
            quiet(miner.mine)
            assert miner.getPatterns() == reference.getPatterns()


def test_bug16_swfpgrowth_reads_neighbours_from_a_data_frame_with_items(tmp_path):
    db = write(tmp_path / 'w.txt', ['ab\tcd:2\t3', 'ab\tcd:1\t1'])
    nbFrame = pd.DataFrame({'items': ['ab', 'cd'], 'Neighbours': [['cd'], ['ab']]})
    miner = SWFPGrowth(db, nbFrame, 3)
    quiet(miner.mine)
    assert itemsetsOf(miner.getPatterns()) == {frozenset(['ab', 'cd']): 7, frozenset(['cd']): 4, frozenset(['ab']): 3}


def test_bug17_bug18_gfspminer_equals_brute_force_on_random_databases(tmp_path):
    rng = random.Random(3)
    for trial in range(80):
        names, db, nb = randomSequences(rng)
        minSup, count = threshold(rng, trial % 3, [1, 2, 3], [0.3, 0.5], ['2', '0.4'], len(db))
        expected = bruteSequences(db, nb, count)
        miner = GFSPminer(write(tmp_path / 'seq.txt', sequenceLines(db)), write(tmp_path / 'nb.txt', neighbourLines(nb)),
                          minSup)
        for _ in range(2):
            quiet(miner.mine)
            assert {sequenceKey(k): v for k, v in miner.getPatterns().items()} == expected, trial


def test_bug18_items_may_contain_the_text_minus_one(tmp_path):
    db = write(tmp_path / 'seq.txt', ['p-1 -1 q-10 -1 -2', 'p-1 -1 q-10 -1 -2'])
    nb = write(tmp_path / 'nb.txt', ['p-1\tq-10', 'q-10\tp-1'])
    for cls in (GFSPminer, spatialPrefixSpan):
        miner = cls(db, nb, 2)
        quiet(miner.mine)
        assert {sequenceKey(k): v for k, v in miner.getPatterns().items()} == {
            (frozenset(['p-1']),): 2, (frozenset(['q-10']),): 2, (frozenset(['p-1']), frozenset(['q-10'])): 2}


def test_bug19_gfspminer_terminal_program(tmp_path):
    db = write(tmp_path / 'seq.txt', ['a -1 b -1 -2', 'a -1 b -1 -2'])
    nb = write(tmp_path / 'nb.txt', ['a\tb', 'b\ta'])
    out = str(tmp_path / 'out.txt')
    module = 'PAMI.georeferencedFrequentSequencePattern.basic.GFSPminer'
    done = subprocess.run([PYTHON, '-m', module, db, out, nb, '2'], capture_output=True, text=True, timeout=120,
                          cwd=str(tmp_path))
    assert done.returncode == 0 and done.stdout.count('successfully') == 1, done.stderr
    assert len(open(out).read().splitlines()) == 3
    done = subprocess.run([PYTHON, '-m', module], capture_output=True, text=True, timeout=120, cwd=str(tmp_path))
    assert done.returncode == 1 and 'Usage' in done.stdout and not os.path.exists(tmp_path / 'priOut3.txt')


# ---------------------------------------------------------------- sequentialSpatialPattern
@pytest.mark.parametrize('minSup', ['2', 0.5, '0.5', 2])
def test_bug20_spatial_prefixspan_accepts_every_threshold_type(minSup, tmp_path):
    db = write(tmp_path / 'seq.txt', ['a -1 b -1 -2', 'a -1 b -1 -2', 'a -1 c -1 -2', 'c -1 -2'])
    nb = write(tmp_path / 'nb.txt', ['a\tb\tc', 'b\ta', 'c\ta'])
    miner = spatialPrefixSpan(db, nb, minSup)
    for _ in range(2):
        quiet(miner.mine)
        assert {sequenceKey(k): v for k, v in miner.getPatterns().items()} == {
            (frozenset('a'),): 3, (frozenset('b'),): 2, (frozenset('c'),): 2, (frozenset('a'), frozenset('b')): 2}


def test_bug21_spatial_prefixspan_terminal_program(tmp_path):
    db = write(tmp_path / 'seq.txt', ['a -1 b -1 c -1 -2', 'a -1 b -1 c -1 -2'])
    nb = write(tmp_path / 'nb.txt', ['a\tb\tc', 'b\ta\tc', 'c\ta\tb'])
    out = str(tmp_path / 'out.txt')
    module = 'PAMI.sequentialSpatialPattern.basic.spatialPrefixSpan'
    for extra, count in [([], 7), (['\t'], 7), (['\t', '1'], 3), (['\t', 'inf', '2'], 6)]:
        done = subprocess.run([PYTHON, '-m', module, db, out, nb, '2'] + extra, capture_output=True, text=True,
                              timeout=120, cwd=str(tmp_path))
        assert done.returncode == 0, (extra, done.stderr)
        assert len(open(out).read().splitlines()) == count, extra
    done = subprocess.run([PYTHON, '-m', module], capture_output=True, text=True, timeout=120, cwd=str(tmp_path))
    assert done.returncode == 1 and 'Usage' in done.stdout


@pytest.fixture
def server(tmp_path):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield 'http://127.0.0.1:%d/' % httpd.server_address[1]
    httpd.shutdown()


def test_bug22_spatial_prefixspan_reads_a_neighbourhood_url(server, tmp_path):
    db = write(tmp_path / 'seq.txt', ['a -1 b -1 -2', 'a -1 b -1 -2'])
    write(tmp_path / 'nb.txt', ['a\tb', 'b\ta'])
    for cls in (spatialPrefixSpan, GFSPminer):
        miner = cls(db, server + 'nb.txt', 2)
        quiet(miner.mine)
        assert len(miner.getPatterns()) == 3


def test_bug23_single_items_without_a_neighbourhood_line_are_patterns(tmp_path):
    db = write(tmp_path / 'seq.txt', ['a -1 z -1 -2', 'a -1 z -1 -2'])
    nb = write(tmp_path / 'nb.txt', ['a'])
    miner = spatialPrefixSpan(db, nb, 2)
    quiet(miner.mine)
    assert {sequenceKey(k): v for k, v in miner.getPatterns().items()} == {(frozenset('a'),): 2, (frozenset('z'),): 2}


def test_spatial_prefixspan_equals_brute_force_with_constraints(tmp_path):
    rng = random.Random(4)
    for trial in range(80):
        names, db, nb = randomSequences(rng)
        minSup, count = threshold(rng, trial % 3, [1, 2, 3], [0.3, 0.5], ['2', '0.4'], len(db))
        maxlen, gap = rng.choice([INF, INF, 2, 3]), rng.choice([INF, INF, 1, 2, 3])
        expected = bruteSequences(db, nb, count, maxlen, gap)
        miner = spatialPrefixSpan(write(tmp_path / 'seq.txt', sequenceLines(db)),
                                  write(tmp_path / 'nb.txt', neighbourLines(nb)), minSup, maxLength=maxlen, maxGap=gap)
        for _ in range(2):
            quiet(miner.mine)
            assert {sequenceKey(k): v for k, v in miner.getPatterns().items()} == expected, trial


# ---------------------------------------------------------------- weightedFrequentNeighbourhoodPattern
def test_bug24_swfpgrowth_terminal_program(tmp_path):
    db = write(tmp_path / 'w.txt', ['a\tb:2\t3', 'a\tb:1\t1'])
    nb = write(tmp_path / 'nb.txt', ['a\tb', 'b\ta'])
    out = str(tmp_path / 'out.txt')
    module = 'PAMI.weightedFrequentNeighbourhoodPattern.basic.SWFPGrowth'
    for extra in ([], ['\t']):
        done = subprocess.run([PYTHON, '-m', module, db, out, nb, '3'] + extra, capture_output=True, text=True,
                              timeout=120, cwd=str(tmp_path))
        assert done.returncode == 0 and done.stdout.count('successfully') == 1, done.stderr
        assert len(open(out).read().splitlines()) == 3
    done = subprocess.run([PYTHON, '-m', module], capture_output=True, text=True, timeout=120, cwd=str(tmp_path))
    assert done.returncode == 1 and 'Usage' in done.stdout


def test_bug25_swfpgrowth_reads_data_frames(tmp_path):
    lines = ['a\tb:2\t3', 'a\tb\tc:1\t1\t4', 'c:2']
    nb = write(tmp_path / 'nb.txt', ['a\tb\tc', 'b\ta', 'c\ta'])
    reference = SWFPGrowth(write(tmp_path / 'w.txt', lines), nb, 3)
    quiet(reference.mine)
    assert len(reference.getPatterns()) == 5
    frames = [pd.DataFrame({'Transactions': [['a', 'b'], ['a', 'b', 'c'], ['c']], 'Weights': [[2, 3], [1, 1, 4], [2]]}),
              pd.DataFrame({'Transactions': lines})]
    for frame in frames:
        miner = SWFPGrowth(frame, nb, 3)
        quiet(miner.mine)
        assert miner.getPatterns() == reference.getPatterns()


def test_bug26_fractional_weights(tmp_path):
    db = write(tmp_path / 'w.txt', ['a\tb:0.5\t1.25', 'a:2'])
    nb = write(tmp_path / 'nb.txt', ['a\tb', 'b\ta'])
    miner = SWFPGrowth(db, nb, 2)
    quiet(miner.mine)
    assert itemsetsOf(miner.getPatterns()) == {frozenset('a'): 2.5}
    miner = SWFPGrowth(db, nb, 1)
    quiet(miner.mine)
    assert itemsetsOf(miner.getPatterns()) == {frozenset('a'): 2.5, frozenset('b'): 1.25, frozenset('ab'): 1.75}


def test_bug26_swfpgrowth_equals_brute_force_on_random_databases(tmp_path):
    rng = random.Random(8)
    for trial in range(60):
        names = rng.choice([list('abcdef'), ['i1', 'i2', 'i10', 'j1', 'k', 'Point(0 0)']])
        fractional = trial % 4 == 3
        db = [{i: (round(rng.uniform(0.5, 5), 1) if fractional else rng.randint(1, 6))
               for i in rng.sample(names, rng.randint(1, 4))} for _ in range(rng.randint(3, 12))]
        nb = randomNeighbours(rng, names)
        minWS, count = threshold(rng, trial % 3, [3, 8, 20], [0.5, 1.5], ['8', '1.2'], len(db))
        expected = {}
        for k in range(1, len(names) + 1):
            for c in itertools.combinations(names, k):
                ws = sum(sum(t[i] for i in c) for t in db if all(i in t for i in c))
                if ws >= count and ws > 0 and pairwise(nb, c):
                    expected[frozenset(c)] = ws
        iFile = write(tmp_path / 'w.txt', ['\t'.join(t) + ':' + '\t'.join(map(str, t.values())) for t in db])
        miner = SWFPGrowth(iFile, write(tmp_path / 'nb.txt', neighbourLines(nb)), minWS)
        for _ in range(2):
            quiet(miner.mine)
            got = itemsetsOf(miner.getPatterns())
            assert set(got) == set(expected) and all(abs(got[k] - expected[k]) < 1e-9 for k in expected), trial


def test_bug27_swfpgrowth_data_frame_column_and_separator(tmp_path):
    db = write(tmp_path / 'w.txt', ['a\tb:2\t3', 'a\tb:1\t1'])
    nb = write(tmp_path / 'nb.txt', ['a\tb', 'b\ta'])
    miner = SWFPGrowth(db, nb, 3)
    quiet(miner.mine)
    frame = miner.getPatternsAsDataFrame()
    assert list(frame.columns) == ['Patterns', 'WeightedSum']
    assert sorted(' '.join(sorted(p.split(' '))) for p in frame['Patterns']) == ['a', 'a b', 'b']


def test_swfpgrowth_objects_do_not_share_state(tmp_path):
    first = SWFPGrowth(write(tmp_path / 'w1.txt', ['a\tb:2\t3', 'a\tb:1\t1']),
                       write(tmp_path / 'n1.txt', ['a\tb', 'b\ta']), 3)
    second = SWFPGrowth(write(tmp_path / 'w2.txt', ['x\ty:1\t1']), write(tmp_path / 'n2.txt', ['x\ty', 'y\tx']), 1)
    quiet(first.mine)
    quiet(second.mine)
    assert len(first.getPatterns()) == 3 and len(second.getPatterns()) == 3
    quiet(first.mine)
    assert itemsetsOf(first.getPatterns()) == {frozenset('a'): 3, frozenset('b'): 4, frozenset('ab'): 7}
