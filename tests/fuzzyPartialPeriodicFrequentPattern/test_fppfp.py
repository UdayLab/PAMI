"""
FPPFPMiner and FPPFPTwoPhase (fuzzy partial periodic-frequent patterns) against the running example of the article
and of Chapter 4 of P. Veena's dissertation, and against a brute-force computation of the model on random fuzzy
temporal databases. The brute force is written from the definitions only and shares no code with the miners.
"""

import itertools
import random

import pytest

from PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPMiner import FPPFPMiner
from PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPTwoPhase import FPPFPTwoPhase

AQI = ['G', 'M', 'UH4SG', 'UH', 'VUH', 'H']

# Table "The fuzzy temporal database obtained from Table QTemp" of the dissertation (12 transactions)
RUNNING_EXAMPLE = """\
1\ta.UH\ta.VUH\tb.UH\tb.VUH\td.UH\td.VUH:0.5\t0.5\t0.25\t0.75\t0.75\t0.25
2\ta.M\ta.UH4SG\tb.VUH\te.UH\te.VUH:0.25\t0.75\t1\t0.5\t0.5
3\ta.UH\ta.VUH\tc.M\tc.UH4SG:0.75\t0.25\t0.75\t0.25
4\ta.UH\ta.VUH\tb.UH\tb.VUH\td.UH\td.VUH:0.5\t0.5\t0.25\t0.75\t0.75\t0.25
5\ta.UH\ta.VUH\td.UH\td.VUH\tf.M\tf.UH4SG:0.75\t0.25\t0.5\t0.5\t0.5\t0.5
6\tb.UH\tb.VUH\tc.UH4SG\tc.UH\te.UH4SG\te.UH:0.75\t0.25\t0.66\t0.34\t0.34\t0.66
7\ta.UH4SG\ta.UH\tb.UH\tb.VUH\tc.UH4SG\tc.UH\te.M\te.UH4SG:0.34\t0.66\t0.5\t0.5\t0.34\t0.66\t0.5\t0.5
8\ta.UH\ta.VUH\td.UH\td.VUH:0.75\t0.25\t0.5\t0.5
9\ta.UH\ta.VUH\tb.UH\tb.VUH\td.M\td.UH4SG:0.5\t0.5\t0.25\t0.75\t0.66\t0.34
10\ta.UH4SG\ta.UH\td.UH4SG\td.UH\tf.UH4SG\tf.UH:0.34\t0.66\t0.66\t0.34\t0.66\t0.34
11\ta.UH\ta.VUH\tb.UH\tb.VUH\tc.UH\tc.VUH\td.UH\td.VUH:0.5\t0.5\t0.75\t0.25\t0.25\t0.75\t0.75\t0.25
12\tb.UH4SG\tb.UH\te.UH4SG\te.UH:0.34\t0.66\t0.34\t0.66
"""



@pytest.fixture(autouse=True)
def _keepCandidates(monkeypatch):
    """These tests inspect the candidates themselves, which miners keep only on request (keepCandidates=True)."""
    from PAMI._candidatePatterns import CandidatePatternsMixin
    monkeypatch.setattr(CandidatePatternsMixin, '_keepCandidates', True)

def _write(tmp_path, text, name='db.txt'):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def _normalise(patterns):
    return {frozenset(k.split('\t')): (round(v[0], 6), v[1]) for k, v in patterns.items()}


# ---------------------------------------------------------------- brute force

def _bruteForce(rows, minSup, maxIAT, minPS, termOrder):
    """All FPPFPs of the representative terms, computed from the definitions."""
    rows = sorted(rows)
    degree = [{t: d for t, d in terms.items() if d > 0} for _, terms in rows]
    times = [ts for ts, _ in rows]

    def occurrences(pattern):
        return [k for k in range(len(rows)) if all(t in degree[k] for t in pattern)]

    def support(pattern):
        return sum(min(degree[k][t] for t in pattern) for k in occurrences(pattern))

    def periodicSupport(pattern):
        ts = [times[k] for k in occurrences(pattern)]
        return sum(1 for a, b in zip(ts, ts[1:]) if b - a <= maxIAT)

    def rank(term):
        label = term.rsplit('.', 1)[1]
        return (1, termOrder.index(label), '') if label in termOrder else (0, 0, label)

    byItem = {}
    for d in degree:
        for t in d:
            byItem.setdefault(t.rsplit('.', 1)[0], set()).add(t)
    representative = sorted(max(ts, key=lambda t: (support((t,)), periodicSupport((t,)), rank(t)))
                            for ts in byItem.values())
    result = {}
    for size in range(1, len(representative) + 1):
        for pattern in itertools.combinations(representative, size):
            s, p = support(pattern), periodicSupport(pattern)
            if s >= minSup - 1e-9 and p >= minPS:
                result[frozenset(pattern)] = (round(s, 6), p)
    return result


def _randomDatabase(rng):
    items = 'abcdefg'[:rng.randint(2, 7)]
    labels = ['L', 'M', 'H']
    ts, rows = 0, []
    for _ in range(rng.randint(1, 25)):
        ts += rng.choice([1, 1, 1, 2, 3, 5])
        terms = {}
        for item in items:
            if rng.random() < 0.6:
                for label in rng.sample(labels, rng.randint(1, 2)):
                    terms[item + '.' + label] = rng.choice([0.25, 0.5, 0.5, 0.75, 1.0])
        if terms:
            rows.append((ts, terms))
    rng.shuffle(rows)                                        # the miners must sort by timestamp
    return rows


def _toText(rows):
    lines = []
    for ts, terms in rows:
        names = list(terms)
        lines.append('%d\t%s:%s' % (ts, '\t'.join(names), '\t'.join(str(terms[n]) for n in names)))
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------- tests

@pytest.mark.parametrize('miner', [FPPFPMiner, FPPFPTwoPhase])
def test_running_example(tmp_path, miner):
    obj = miner(_write(tmp_path, RUNNING_EXAMPLE), minSup=2, maxPer=2, minPS=3, termOrder=AQI, timeout=None)
    obj.mine()
    assert _normalise(obj.getPatterns()) == {
        frozenset(['d.UH']): (3.59, 3),
        frozenset(['b.VUH']): (4.25, 6),
        frozenset(['a.UH']): (5.57, 8),
        frozenset(['d.UH', 'a.UH']): (2.84, 3),
    }
    assert obj._representativeTerms['c'] == 'c.UH'            # tie with c.UH4SG: the higher term wins


def test_running_example_search_space(tmp_path):
    """The generated patterns are those of the enumeration tree of the dissertation (Figure 'Enumeration tree')."""
    obj = FPPFPMiner(_write(tmp_path, RUNNING_EXAMPLE), minSup=2, maxPer=2, minPS=3, termOrder=AQI, timeout=None)
    obj.mine()
    generated = {c for c in obj.getCandidatePatterns() if len(c) > 1}
    assert generated == {('d.UH', 'b.VUH'), ('d.UH', 'a.UH'), ('b.VUH', 'a.UH')}


@pytest.mark.parametrize('seed', range(4))
def test_random_against_brute_force(tmp_path, seed):
    rng = random.Random(seed)
    for trial in range(150):
        rows = _randomDatabase(rng)
        path = _write(tmp_path, _toText(rows), 'r%d.txt' % trial)
        # an int threshold is absolute; a float is a fraction of the transactions (PAMI convention)
        minSup = rng.choice([1, 2, 3, 0.05, 0.1, 0.2])
        maxIAT = rng.choice([1, 2, 3, 6])      # thresholds must be greater than 0
        minPS = rng.choice([1, 2, 3])
        absoluteSup = minSup * len(rows) if isinstance(minSup, float) else minSup
        expected = _bruteForce(rows, absoluteSup, maxIAT, minPS, ['L', 'M', 'H'])
        for miner in (FPPFPMiner, FPPFPTwoPhase):
            obj = miner(path, minSup=minSup, maxPer=maxIAT, minPS=minPS, termOrder=['L', 'M', 'H'], timeout=None)
            obj.mine()
            assert _normalise(obj.getPatterns()) == expected, (miner.__name__, seed, trial)


def test_thresholds_as_fractions_and_strings(tmp_path):
    path = _write(tmp_path, RUNNING_EXAMPLE)
    a = FPPFPMiner(path, minSup=2, maxPer=2, minPS=3, termOrder=AQI, timeout=None)
    b = FPPFPMiner(path, minSup='2', maxPer='2', minPS='3', termOrder=AQI, timeout=None)
    c = FPPFPMiner(path, minSup=2 / 12, maxPer=2, minPS=3 / 11, termOrder=AQI, timeout=None)
    for obj in (a, b, c):
        obj.mine()
    assert _normalise(a.getPatterns()) == _normalise(b.getPatterns()) == _normalise(c.getPatterns())


def test_repeated_mining_gives_the_same_result(tmp_path):
    obj = FPPFPMiner(_write(tmp_path, RUNNING_EXAMPLE), minSup=2, maxPer=2, minPS=3, termOrder=AQI, timeout=None)
    obj.mine()
    first = dict(obj.getPatterns())
    obj.mine()
    assert obj.getPatterns() == first


def test_shared_timestamps_are_rejected(tmp_path):
    path = _write(tmp_path, '1\ta.L:0.5\n1\tb.L:0.5\n')
    with pytest.raises(ValueError):
        FPPFPMiner(path, minSup=0.1, maxPer=1, minPS=0, timeout=None).mine()


def test_repeated_term_keeps_its_largest_degree(tmp_path):
    path = _write(tmp_path, '1\ta.L\ta.L\tb.L:0.25\t0.75\t0.5\n2\ta.L\tb.L:1\t1\n')
    obj = FPPFPMiner(path, minSup=1, maxPer=1, minPS=1, timeout=None)
    obj.mine()
    assert _normalise(obj.getPatterns()) == {frozenset(['a.L']): (1.75, 1), frozenset(['b.L']): (1.5, 1),
                                             frozenset(['a.L', 'b.L']): (1.5, 1)}


def test_save(tmp_path):
    obj = FPPFPMiner(_write(tmp_path, RUNNING_EXAMPLE), minSup=2, maxPer=2, minPS=3, termOrder=AQI, timeout=None)
    obj.mine()
    out = tmp_path / 'out.txt'
    obj.save(str(out), fileFormat='txt')
    lines = out.read_text().splitlines()
    assert len(lines) == 4 and all(line.count(':') == 2 for line in lines)
    assert list(obj.getPatternsAsDataFrame().columns) == ['Patterns', 'Support', 'PeriodicSupport']
