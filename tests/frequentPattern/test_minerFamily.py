"""The frequent-pattern miners: correctness against brute force, and the public output recorded before they shared
the base class PAMI.frequentPattern._miner (December 2026).

The contract fixes, for every miner, the message printed by mine(), the type of the keys of getPatterns(), the
separator of the column Patterns of getPatternsAsDataFrame(), the format of the lines written by save(), the first
line of printResults(), and the patterns of a small database. Only the order of the items inside a pattern is
free. Since the same change, every miner counts the candidates whose support it tests (getNumberOfCandidates()),
the FP-growth-style miners included, which had reported none.
"""
import contextlib
import importlib
import io
import itertools
import random

import pandas as pd
import pytest

TINY = [["a", "b", "c"], ["a", "b"], ["b", "c"], ["a", "c"], ["a", "b", "c"]]

CONTRACT = {
    'basic.Apriori': dict(message='Frequent patterns were generated successfully using Apriori algorithm \n', keyStyle='tuple', frameSep='\t',
        saveSuffix='', results='Total number of Frequent Patterns', candidates=True,
        patterns=[[['a'], 4], [['a', 'b'], 3], [['a', 'b', 'c'], 2], [['a', 'c'], 3], [['b'], 4], [['b', 'c'], 3], [['c'], 4]]),
    'basic.Aprioribitset': dict(message='Frequent patterns were generated successfully using Apriori algorithm \n', keyStyle='tuple', frameSep='\t',
        saveSuffix='', results='Total number of Frequent Patterns', candidates=True,
        patterns=[[['a'], 4], [['a', 'b'], 3], [['a', 'b', 'c'], 2], [['a', 'c'], 3], [['b'], 4], [['b', 'c'], 3], [['c'], 4]]),
    'basic.ECLAT': dict(message='Frequent patterns were generated successfully using ECLAT algorithm\n', keyStyle='tuple', frameSep='\t',
        saveSuffix='', results='Total number of Frequent Patterns', candidates=True,
        patterns=[[['a'], 4], [['a', 'b'], 3], [['a', 'b', 'c'], 2], [['a', 'c'], 3], [['b'], 4], [['b', 'c'], 3], [['c'], 4]]),
    'basic.ECLATDiffset': dict(message='Frequent patterns were generated successfully using ECLAT Diffset algorithm\n', keyStyle='tuple', frameSep='\t',
        saveSuffix='', results='Total number of Frequent Patterns', candidates=True,
        patterns=[[['a'], 4], [['a', 'b'], 3], [['a', 'b', 'c'], 2], [['a', 'c'], 3], [['b'], 4], [['b', 'c'], 3], [['c'], 4]]),
    'basic.ECLATbitset': dict(message='Frequent patterns were generated successfully using ECLAT algorithm \n', keyStyle='tuple', frameSep='\t',
        saveSuffix='', results='Total number of Frequent Patterns', candidates=True,
        patterns=[[['a'], 4], [['a', 'b'], 3], [['a', 'b', 'c'], 2], [['a', 'c'], 3], [['b'], 4], [['b', 'c'], 3], [['c'], 4]]),
    'basic.FPGrowth': dict(message='Frequent patterns were generated successfully using frequentPatternGrowth algorithm\n', keyStyle='tuple', frameSep='\t',
        saveSuffix='', results='Total number of Frequent Patterns', candidates=True,
        patterns=[[['a'], 4], [['a', 'b'], 3], [['a', 'b', 'c'], 2], [['a', 'c'], 3], [['b'], 4], [['b', 'c'], 3], [['c'], 4]]),
    'binary.BinaryApriori': dict(message='Frequent patterns were generated successfully using BinaryApriori algorithm \n', keyStyle='tuple', frameSep='\t',
        saveSuffix='', results='Total number of Frequent Patterns', candidates=True,
        patterns=[[['a'], 4], [['a', 'b'], 3], [['a', 'b', 'c'], 2], [['a', 'c'], 3], [['b'], 4], [['b', 'c'], 3], [['c'], 4]]),
    'binary.BinaryECLAT': dict(message='Frequent patterns were generated successfully using BinaryECLAT algorithm \n', keyStyle='tuple', frameSep='\t',
        saveSuffix='', results='Total number of Frequent Patterns', candidates=True,
        patterns=[[['a'], 4], [['a', 'b'], 3], [['a', 'b', 'c'], 2], [['a', 'c'], 3], [['b'], 4], [['b', 'c'], 3], [['c'], 4]]),
    'binary.BinaryFPGrowth': dict(message='Frequent patterns were generated successfully using BinaryFPGrowth algorithm \n', keyStyle='tuple', frameSep='\t',
        saveSuffix='', results='Total number of Frequent Patterns', candidates=True,
        patterns=[[['a'], 4], [['a', 'b'], 3], [['a', 'b', 'c'], 2], [['a', 'c'], 3], [['b'], 4], [['b', 'c'], 3], [['c'], 4]]),
    'closed.CHARM': dict(message='Closed Frequent patterns were generated successfully using CHARM algorithm\n', keyStyle='tab+', frameSep=' ',
        saveSuffix=' ', results='Total number of Closed Frequent Patterns', candidates=True,
        patterns=[[['a'], 4], [['a', 'b'], 3], [['a', 'b', 'c'], 2], [['a', 'c'], 3], [['b'], 4], [['b', 'c'], 3], [['c'], 4]]),
    'maximal.GenMax': dict(message='Maximal Frequent patterns were generated successfully using GenMax algorithm\n', keyStyle='tab', frameSep=' ',
        saveSuffix=' ', results='Total number of Maximal Frequent Patterns', candidates=True,
        patterns=[[['a', 'b', 'c'], 2]]),
    'maximal.MaxFPGrowth': dict(message='Maximal Frequent patterns were generated successfully using MaxFp-Growth algorithm \n', keyStyle='tab+', frameSep=' ',
        saveSuffix=' ', results='Total number of Maximal Frequent Patterns', candidates=True,
        patterns=[[['a', 'b', 'c'], 2]]),
    'maximal.MaxMiner': dict(message='Maximal Frequent patterns were generated successfully using MaxMiner algorithm\n', keyStyle='tab', frameSep=' ',
        saveSuffix=' ', results='Total number of Maximal Frequent Patterns', candidates=True,
        patterns=[[['a', 'b', 'c'], 2]]),
    'topk.FAE': dict(message=' TopK frequent patterns were successfully generated using FAE algorithm.\n', keyStyle='tab', frameSep=' ',
        saveSuffix=' ', results='Top K Frequent  Patterns', candidates=True,
        patterns=[[['a'], 4], [['b'], 4]]),
}


def load(name):
    module, cls = name.split(".")
    return getattr(importlib.import_module("PAMI.frequentPattern." + name), cls)


def source(name, rows, path):
    if name.startswith("binary."):
        return pd.DataFrame({"Transactions": rows})
    path.write_text("".join("\t".join(r) + "\n" for r in rows))
    return str(path)


def items(key):
    return frozenset(key) if isinstance(key, tuple) else frozenset(x for x in key.split("\t") if x)


def mined(miner):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        miner.mine()
    return out.getvalue()


@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_output_contract(name, tmp_path):
    spec = CONTRACT[name]
    miner = load(name)(source(name, TINY, tmp_path / "db.txt"), 2, keepCandidates=True)
    assert mined(miner) == spec["message"]
    patterns = miner.getPatterns()
    assert {items(k): v for k, v in patterns.items()} == {frozenset(p): s for p, s in spec["patterns"]}
    for key in patterns:
        if spec["keyStyle"] == "tuple":
            assert isinstance(key, tuple)
        else:
            assert isinstance(key, str) and key.endswith("\t") == (spec["keyStyle"] == "tab+")
    frame = miner.getPatternsAsDataFrame()
    assert list(frame.columns) == ["Patterns", "Support"]
    for pattern in frame["Patterns"]:
        assert pattern.strip() == pattern and ("\t" if spec["frameSep"] == " " else " ") not in pattern
    out = tmp_path / "out.txt"
    miner.save(str(out))
    lines = out.read_text().splitlines()
    assert len(lines) == len(patterns)
    assert all(line.endswith(spec["saveSuffix"]) and ":" in line for line in lines)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        miner.printResults()
    assert printed.getvalue().splitlines()[0].startswith(spec["results"])
    # every miner tests the support of candidates; FP-growth-style miners in their conditional pattern bases
    assert len(miner.getCandidatePatterns()) > 0 and miner.getNumberOfCandidates() >= len(miner.getCandidatePatterns())


@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_verbose_false_is_silent(name, tmp_path):
    miner = load(name)(source(name, TINY, tmp_path / "db.txt"), 2, verbose=False)
    assert mined(miner) == ""
    assert miner.getPatterns()


def brute(db):
    universe = sorted({x for t in db for x in t})
    support = {}
    for r in range(1, len(universe) + 1):
        for c in itertools.combinations(universe, r):
            s = sum(1 for t in db if set(c) <= t)
            if s:
                support[frozenset(c)] = s
    return support


def expected(name, support, threshold, n):
    if name == "topk.FAE":
        return None
    minSup = threshold * n if isinstance(threshold, float) else threshold
    frequent = {p: s for p, s in support.items() if s >= minSup}
    if name.startswith("closed."):
        frequent = {p: s for p, s in frequent.items() if not any(p < q and s == t for q, t in frequent.items())}
    if name.startswith("maximal."):
        frequent = {p: s for p, s in frequent.items() if not any(p < q for q in frequent)}
    return frequent


@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_equal_to_brute_force_on_random_databases(name, tmp_path):
    rng = random.Random(name)
    cls = load(name)
    for run in range(60):
        universe = ["abcdefgh"[i] if rng.random() < .6 else f"item{i}" for i in range(rng.randint(1, 7))]
        dense = rng.random() < .5
        db = [set(x for x in universe if rng.random() < (.7 if dense else .35)) for _ in range(rng.randint(1, 25))]
        db = [t for t in db if t] or [{universe[0]}]
        support = brute(db)
        if name == "topk.FAE":
            threshold = rng.randint(1, 12)
        else:
            threshold = rng.choice([rng.randint(1, max(1, len(db) // 2)), round(rng.uniform(.05, .6), 3)])
        miner = cls(source(name, [sorted(t) for t in db], tmp_path / "db.txt"), threshold, verbose=False)
        for repeat in range(2):                        # a second mine() gives the same result
            miner.mine()
            got = {items(k): v for k, v in miner.getPatterns().items()}
            assert len(got) == len(miner.getPatterns())
            if name == "topk.FAE":
                best = sorted(support.values(), reverse=True)
                assert all(support[p] == s for p, s in got.items())
                assert sorted(got.values(), reverse=True) == best[:len(got)]
            else:
                assert got == expected(name, support, threshold, len(db)), (db, threshold)
