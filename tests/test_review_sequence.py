"""Faults found by the review of December 2026 in the graph and sequence miners."""
import random
import threading
from itertools import combinations

import pandas as pd
import pytest

from PAMI import constraints
from PAMI.graphTransactionalCoveragePattern.basic.GTCP import GTCP
from PAMI.multipleMinimumSupportBasedSequentialPattern.basic.MMSBPrefixSpan import MMSBprefixSpan
from PAMI.sequentialPattern.basic.bitSPADE import bitSPADE
from PAMI.sequentialPattern.basic.GSP import GSP
from PAMI.sequentialPattern.basic.PrefixSpan import PrefixSpan
from PAMI.sequentialPattern.basic.PrefixSpanPlus import PrefixSpanPlus
from PAMI.sequentialPattern.basic.SPADE import SPADE
from PAMI.sequentialPattern.basic.SPADEPlus import SPADEPlus
from PAMI.sequentialPattern.basic.SPAM import SPAM
from PAMI.subgraphMining.basic.gspan import GSpan
from PAMI.subgraphMining.topK.tkg import TKG


def _graphs(path, seed, ids):
    choose = random.Random(seed)
    with open(path, "w") as f:
        for number in ids:
            size = choose.randint(2, 4)
            f.write(f"t # {number}\n" + "".join(f"v {v} {choose.randint(1, 2)}\n" for v in range(size)))
            for v in range(1, size):
                f.write(f"e {choose.randrange(v)} {v} {choose.randint(1, 2)}\n")
    return str(path)


def _supports(miner):
    miner.mine()
    return sorted(miner.getPatterns().items())


def _covering(miner):
    miner.mine()
    return miner.getPatternsAsDataFrame().values.tolist()


@pytest.mark.parametrize("ids", [(1, 2, 3, 4), (3, 0, 2, 1), (70, 5, 900, 6)])
def test_the_numbers_of_the_graphs_do_not_matter(tmp_path, ids):
    for seed in range(12):
        plain, other = _graphs(tmp_path / "a.txt", seed, range(4)), _graphs(tmp_path / "b.txt", seed, ids)
        assert _supports(GSpan(plain, 2)) == _supports(GSpan(other, 2))
        assert _supports(TKG(plain, 6)) == _supports(TKG(other, 6))
        first, second = GSpan(plain, 2), GSpan(other, 2)
        first.mine(), second.mine()
        assert [[ids[i] for i in row["GIDs"]] for row in first.getSubgraphGraphMapping()] == [
            row["GIDs"] for row in second.getSubgraphGraphMapping()]
        assert _covering(GTCP(plain, 2, 0.5, 0.5, 0.5)) == _covering(GTCP(other, 2, 0.5, 0.5, 0.5))


def test_tkg_leaves_no_thread(tmp_path):
    before = threading.active_count()
    TKG(_graphs(tmp_path / "a.txt", 1, range(4)), 5).mine()
    assert threading.active_count() == before
    assert TKG(str(tmp_path / "a.txt"), 5).getSubgraphsList() == []


def test_graphs_that_are_not_simple(tmp_path):
    path = tmp_path / "g.txt"
    path.write_text("t # 0\nv 0 1\nv 1 2\ne 0 1 1\ne 1 0 2\n")
    with pytest.raises(ValueError, match="different labels"):
        GSpan(str(path), 1).mine()
    path.write_text("t # 0\nv 0 1\nv 1 2\ne 0 1 1\ne 1 1 2\n")
    with pytest.raises(ValueError, match="to itself"):
        TKG(str(path), 1).mine()
    path.write_text("t # 0\nv 0 01\nv 1 1\ne 0 1 a\ne 1 0 a\n")
    miner = GSpan(str(path), 1)
    miner.mine()
    assert len([p for p in miner.getPatterns() if len(p) == 1]) == 2     # 01 and 1 are two labels


def test_exact_product_of_x(tmp_path):
    path = tmp_path / "s.txt"
    path.write_text("a\t-1\tb\t-1\n" * 7 + "a\t-1\n" * 93 + "b\t-1\n" * 93)
    miner = MMSBprefixSpan(str(path), 1, 0.07)
    miner.mine()
    assert 7 in miner.getPatterns().values()
    assert constraints.check(MMSBprefixSpan, iFile=str(path), minSup=1, X=0)["X"] == 0


def test_save_keeps_the_items(tmp_path):
    (tmp_path / "s.txt").write_text("O'Brien\t-1\tx,y\t[z]\t-1\n" * 2)
    miner = PrefixSpan(str(tmp_path / "s.txt"), 2)
    miner.mine()
    miner.save(str(tmp_path / "o.txt"))
    tokens = {token for line in (tmp_path / "o.txt").read_text().splitlines() for token in line.split(":")[0].split("\t")}
    assert {"O'Brien", "x,y", "[z]"} <= tokens and not any(token.startswith(" ") for token in tokens)


def test_int_items_in_a_frame():
    for first, second in ((1, 2), ("1", "2")):
        miner = SPADE(pd.DataFrame({"tid": [1, 1, 2, 2], "Transactions": [first, second, first, second]}), 2)
        miner.mine()
        assert len(miner.getPatterns()) == 3


def _contains(sequence, pattern):
    position = 0
    for itemset in pattern:
        while position < len(sequence) and not set(itemset) <= set(sequence[position]):
            position += 1
        if position == len(sequence):
            return False
        position += 1
    return True


def _bruteForce(database, minSup, items="abc", longest=6):
    """The number of frequent sequences, found level by level from the definition."""
    itemsets = [c for n in range(1, len(items) + 1) for c in combinations(items, n)]
    found, level = {}, [()]
    while level:
        following = []
        for prefix in level:
            for itemset in itemsets:
                pattern = (*prefix, itemset)
                support = sum(_contains(sequence, pattern) for sequence in database)
                if support >= minSup and len(pattern) <= longest:
                    found[pattern] = support
                    following.append(pattern)
        level = following
    return sorted(found.values())


@pytest.mark.parametrize("algorithm", [PrefixSpan, PrefixSpanPlus, GSP, SPAM, SPADE, SPADEPlus, bitSPADE])
def test_faster_miners_agree_with_the_definition(tmp_path, algorithm):
    for seed in range(8):
        choose = random.Random(seed)
        database = [[sorted(choose.sample("abc", choose.randint(1, 3))) for _ in range(choose.randint(1, 4))]
                    for _ in range(8)]
        (tmp_path / "s.txt").write_text("".join("".join("\t".join(i) + "\t-1\t" for i in s).rstrip() + "\n" for s in database))
        miner = algorithm(str(tmp_path / "s.txt"), 3)
        miner.mine()
        assert sorted(miner.getPatterns().values()) == _bruteForce(database, 3)
