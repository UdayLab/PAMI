"""Tests of PrefixSpan on the running example and on small random sequence databases checked by brute force."""
import ast
import contextlib
import io
import random

import pandas as pd

from PAMI.sequentialPattern.basic.PrefixSpan import PrefixSpan

RUNNING_EXAMPLE = [[["a", "b"], ["c"], ["d"]], [["a"], ["c"], ["d"]], [["a", "b"], ["c"]], [["b"], ["c"], ["d"]]]


def _contains(sequence, pattern):
    position = 0
    for itemset in pattern:
        while position < len(sequence) and not set(itemset) <= set(sequence[position]):
            position += 1
        if position == len(sequence):
            return False
        position += 1
    return True


def _bruteForce(database, minSup):
    items = sorted({item for sequence in database for itemset in sequence for item in itemset})
    result, frontier = {}, [()]
    while frontier:
        nextFrontier = []
        for pattern in frontier:
            extensions = [pattern + ((item,),) for item in items]
            if pattern:
                extensions += [pattern[:-1] + (pattern[-1] + (item,),) for item in items if item > pattern[-1][-1]]
            for extension in extensions:
                support = sum(_contains(sequence, extension) for sequence in database)
                if support >= minSup and extension not in result:
                    result[extension] = support
                    nextFrontier.append(extension)
        frontier = nextFrontier
    return result


def _normalise(key):
    """Turn a key of getPatterns() into a tuple of itemsets."""
    if isinstance(key, tuple):
        tokens = list(key)
    elif key[:1] in "([":
        tokens = list(ast.literal_eval(key))
    else:
        tokens = key.split("\t") if "\t" in key else [key]
    itemsets, current = [], []
    for token in tokens:
        if token in ("-1", ":", "-2"):
            if current:
                itemsets.append(tuple(sorted(current)))
            current = []
        else:
            current.append(token)
    if current:
        itemsets.append(tuple(sorted(current)))
    return tuple(itemsets)


def _write(database, path):
    path.write_text("".join(" -1 ".join(" ".join(itemset) for itemset in sequence) + " -1 -2\n"
                            for sequence in database))
    return str(path)


def _mine(iFile, minSup):
    miner = PrefixSpan(iFile, minSup)
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    return miner, {_normalise(key): value for key, value in miner.getPatterns().items()}


def test_running_example(tmp_path):
    miner, patterns = _mine(_write(RUNNING_EXAMPLE, tmp_path / "seq.txt"), 2)
    assert patterns == _bruteForce(RUNNING_EXAMPLE, 2)
    assert len(patterns) == 13
    assert patterns[(("a", "b"), ("c",))] == 2
    assert len(miner.getPatternsAsDataFrame()) == 13


def test_random_databases_against_brute_force(tmp_path):
    rng = random.Random(7)
    for trial in range(30):
        database = [[sorted(rng.sample("abcde", rng.randint(1, 3))) for _ in range(rng.randint(1, 4))]
                    for _ in range(rng.randint(3, 8))]
        minSup = [2, 0.4, "3"][trial % 3]
        threshold = minSup * len(database) if isinstance(minSup, float) else int(minSup)
        _, patterns = _mine(_write(database, tmp_path / ("seq%d.txt" % trial)), minSup)
        assert patterns == _bruteForce(database, threshold), (database, minSup)


def test_data_frame_and_second_run(tmp_path):
    frame = pd.DataFrame({"Transactions": [" -1 ".join(" ".join(itemset) for itemset in sequence)
                                            for sequence in RUNNING_EXAMPLE]})
    miner, patterns = _mine(frame, 2)
    assert patterns == _bruteForce(RUNNING_EXAMPLE, 2)
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    assert {_normalise(key): value for key, value in miner.getPatterns().items()} == patterns
