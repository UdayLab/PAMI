

def _subgraphBlocksForGraphFixes(text):
    """Parse 't # i * sup' blocks into a sorted list of (vertex labels, edges, support)."""
    blocks = []
    for line in text.splitlines():
        it = line.split()
        if not it:
            continue
        if it[0] == 't':
            blocks.append([int(it[4]), [], []])
        elif it[0] == 'v':
            blocks[-1][1].append(it[2])
        elif it[0] == 'e':
            blocks[-1][2].append((int(it[1]), int(it[2]), it[3]))
    return sorted((tuple(sorted(v)), len(e), s) for s, v, e in blocks)


def test_fix_GSpan_maxNumberOfEdges(tmp_path):
    # Two copies of the path 1 -a- 2 -a- 3: every connected subgraph has support 2 (brute force: 3 vertices,
    # 2 single edges, 1 path of two edges). maxNumberOfEdges is the maximum number of edges of a reported subgraph.
    from PAMI.subgraphMining.basic.gspan import GSpan
    path = tmp_path / "g.txt"
    path.write_text("t # 0\nv 0 1\nv 1 2\nv 2 3\ne 0 1 a\ne 1 2 a\n"
                    "t # 1\nv 0 1\nv 1 2\nv 2 3\ne 0 1 a\ne 1 2 a\n")
    vertices = [(('1',), 0, 2), (('2',), 0, 2), (('3',), 0, 2)]
    edges = [(('1', '2'), 1, 2), (('2', '3'), 1, 2)]
    pathPattern = [(('1', '2', '3'), 2, 2)]
    from PAMI import InvalidThresholdError
    with pytest.raises(InvalidThresholdError, match="maxNumberOfEdges"):      # 0 is rejected since #683
        GSpan(str(path), 2, maxNumberOfEdges=0)
    for maxEdges, expected in ((1, vertices + edges), (2, vertices + edges + pathPattern),
                               (float('inf'), vertices + edges + pathPattern)):
        miner = GSpan(str(path), 2, maxNumberOfEdges=maxEdges)
        miner.mine()
        assert _subgraphBlocksForGraphFixes(miner.getFrequentSubgraphs()) == sorted(expected), maxEdges


def test_fix_TKG_maxNumberOfEdges(tmp_path):
    # Same database: the 6 subgraphs all have support 2; with k = 10 TKG returns all subgraphs within the bound.
    from PAMI.subgraphMining.topK.tkg import TKG
    path = tmp_path / "g.txt"
    path.write_text("t # 0\nv 0 1\nv 1 2\nv 2 3\ne 0 1 a\ne 1 2 a\n"
                    "t # 1\nv 0 1\nv 1 2\nv 2 3\ne 0 1 a\ne 1 2 a\n")
    vertices = [(('1',), 0, 2), (('2',), 0, 2), (('3',), 0, 2)]
    edges = [(('1', '2'), 1, 2), (('2', '3'), 1, 2)]
    pathPattern = [(('1', '2', '3'), 2, 2)]
    from PAMI import InvalidThresholdError
    with pytest.raises(InvalidThresholdError, match="maxNumberOfEdges"):      # 0 is rejected since #683
        TKG(str(path), 10, maxNumberOfEdges=0)
    for maxEdges, expected in ((1, vertices + edges), (2, vertices + edges + pathPattern)):
        miner = TKG(str(path), 10, maxNumberOfEdges=maxEdges)
        miner.mine()
        assert _subgraphBlocksForGraphFixes(miner.getKSubgraphs()) == sorted(expected), maxEdges


def test_fix_MaxMiner_lookAheadCount():
    """MaxMiner does not test again a look-ahead pattern whose support is known (one or two tail items)."""
    import itertools
    import random
    import pandas as pd
    from PAMI.frequentPattern.maximal.MaxMiner import MaxMiner
    db = pd.DataFrame({"Transactions": [["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
                                        ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    miner = MaxMiner(db, 3, verbose=False, keepCandidates=True)
    miner.mine()
    assert miner.getPatterns() == {'bread\tbutter': 3, 'bread\tmilk': 4}
    assert miner.getNumberOfCandidates() == 8 == len(miner.getCandidatePatterns())
    r = random.Random(5)
    for _ in range(60):
        items = ['i%d' % i for i in range(r.randint(1, 6))]
        trans = [r.sample(items, r.randint(1, len(items))) for _ in range(r.randint(1, 9))]
        minSup = r.randint(1, len(trans))
        sets = [set(t) for t in trans]
        frequent = {}
        for k in range(1, len(items) + 1):
            for c in itertools.combinations(items, k):
                s = sum(1 for t in sets if set(c) <= t)
                if s >= minSup:
                    frequent[frozenset(c)] = s
        expected = {X: s for X, s in frequent.items() if not any(X < Y for Y in frequent)}
        miner = MaxMiner(pd.DataFrame({"Transactions": trans}), minSup, verbose=False, keepCandidates=True)
        miner.mine()
        assert {frozenset(p.split('\t')): s for p, s in miner.getPatterns().items()} == expected
        assert miner.getNumberOfCandidates() >= len(miner.getCandidatePatterns())


def _sequentialBruteForceForSeqFixes(db, minSup):
    """Support of every subsequence of a small sequence database (lists of sorted itemsets), at least minSup."""
    import itertools
    from collections import Counter
    counts = Counter()
    for seq in db:
        found = set()

        def rec(pos, pat):
            if pat:
                found.add(tuple(pat))
            for j in range(pos + 1, len(seq)):
                for r in range(1, len(seq[j]) + 1):
                    for sub in itertools.combinations(seq[j], r):
                        rec(j, pat + [tuple(sorted(sub))])
        rec(-1, [])
        counts.update(found)
    return {p: v for p, v in counts.items() if v >= minSup}


def _sequentialKeyForSeqFixes(key):
    import ast
    tokens = list(ast.literal_eval(key)) if isinstance(key, str) and key[:1] in '([' else \
        (key.split() if isinstance(key, str) else list(key))
    out, cur = [], []
    for t in tokens:
        if t in ('-1', '-2'):
            if cur:
                out.append(tuple(sorted(cur)))
            cur = []
        else:
            cur.append(t)
    if cur:
        out.append(tuple(sorted(cur)))
    return tuple(out)


def _sequentialCasesForSeqFixes():
    import random
    rng = random.Random(41)
    cases = [([[['a', 'b'], ['c'], ['d']], [['a'], ['c'], ['d']], [['a', 'b'], ['c']], [['b'], ['c'], ['d']]], 2)]
    for _ in range(40):
        items = 'abcd'[:rng.randint(1, 4)]
        db = [[sorted(set(rng.sample(items, rng.randint(1, min(2, len(items)))))) for _ in range(rng.randint(1, 4))]
              for _ in range(rng.randint(1, 5))]
        cases.append((db, rng.randint(1, len(db))))
    return cases


def _runSequentialForSeqFixes(cls, db, minSup, tmp_path, **kw):
    import contextlib
    import io
    path = tmp_path / 'seq.txt'
    path.write_text(''.join(' -1 '.join(' '.join(e) for e in s) + '\n' for s in db))
    miner = cls(str(path), minSup, **kw)
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    return miner


def test_fix_GSP_pruneStep(tmp_path):
    """GSP discards a joined candidate with an infrequent k-subsequence before counting it (Apriori prune)."""
    from PAMI.sequentialPattern.basic.GSP import GSP
    for db, minSup in _sequentialCasesForSeqFixes():
        miner = _runSequentialForSeqFixes(GSP, db, minSup, tmp_path, keepCandidates=True)
        got = {_sequentialKeyForSeqFixes(k): v for k, v in miner.getPatterns().items()}
        assert got == _sequentialBruteForceForSeqFixes(db, minSup)
        assert miner.getNumberOfCandidates() == len(miner.getCandidatePatterns())
    # docstring example: <(a b) c d> is pruned, since <(a b) d> is infrequent: 4 + 22 + 4 candidates
    db, minSup = _sequentialCasesForSeqFixes()[0]
    miner = _runSequentialForSeqFixes(GSP, db, minSup, tmp_path, keepCandidates=True)
    assert miner.getNumberOfCandidates() == 30
    assert ('a', 'b', '-1', 'c', '-1', 'd') not in miner.getCandidatePatterns()


def _checkSpadeCountForSeqFixes(cls, tmp_path):
    for db, minSup in _sequentialCasesForSeqFixes():
        miner = _runSequentialForSeqFixes(cls, db, minSup, tmp_path)
        kept = _runSequentialForSeqFixes(cls, db, minSup, tmp_path, keepCandidates=True)
        got = {_sequentialKeyForSeqFixes(k): v for k, v in miner.getPatterns().items()}
        assert got == _sequentialBruteForceForSeqFixes(db, minSup)
        assert miner.getNumberOfCandidates() == kept.getNumberOfCandidates() == len(kept.getCandidatePatterns())
    db, minSup = _sequentialCasesForSeqFixes()[0]
    assert _runSequentialForSeqFixes(cls, db, minSup, tmp_path).getNumberOfCandidates() == 42


def test_fix_SPADE_countOnce(tmp_path):
    """SPADE counts a candidate reached by two joins once."""
    from PAMI.sequentialPattern.basic.SPADE import SPADE
    _checkSpadeCountForSeqFixes(SPADE, tmp_path)


def test_fix_bitSPADE_countOnce(tmp_path):
    """bitSPADE counts a candidate reached by two joins once."""
    from PAMI.sequentialPattern.basic.bitSPADE import bitSPADE
    _checkSpadeCountForSeqFixes(bitSPADE, tmp_path)


def test_fix_FTECLAT_sameAsFTApriori():
    """FTECLAT checks only the candidate itself, which gives the patterns of FTApriori and of the definition."""
    import contextlib
    import io
    import itertools
    import random
    import pandas as pd
    from PAMI.faultTolerantFrequentPattern.basic.FTApriori import FTApriori
    from PAMI.faultTolerantFrequentPattern.basic.FTECLAT import FTECLAT

    def brute(db, minSup, itemSup, minLength, delta):
        items = sorted(set().union(*db))
        out = {}
        for r in range(1, len(items) + 1):
            for X in itertools.combinations(items, r):
                ft = [T for T in db if len(set(X) & T) >= r - delta]
                if len(ft) >= minSup and all(sum(i in T for T in ft) >= itemSup for i in X) and r >= minLength:
                    out[frozenset(X)] = len(ft)
        return out

    rng = random.Random(17)
    for _ in range(60):
        items = 'abcde'[:rng.randint(1, 5)]
        db = [set(rng.sample(items, rng.randint(1, len(items)))) for _ in range(rng.randint(1, 7))]
        minSup, itemSup = rng.randint(1, len(db)), rng.randint(1, len(db))
        minLength, delta = rng.randint(1, 3), rng.choice([0, 1, 2])
        expected = brute(db, minSup, itemSup, minLength, delta)
        frame = pd.DataFrame({'Transactions': [sorted(t) for t in db]})
        for cls in (FTApriori, FTECLAT):
            miner = cls(frame, minSup=minSup, itemSup=itemSup, minLength=minLength, faultTolerance=delta)
            with contextlib.redirect_stdout(io.StringIO()):
                miner.mine()
            assert {frozenset(k): v for k, v in miner.getPatterns().items()} == expected


# ---- utility miners (group 3) ----------------------------------------------------------------------------------

def _utilityDatabasesForUtilityFixes(seed, count, spatial=False):
    """Random small utility databases (with duplicate transactions in another item order) and neighbourhoods."""
    import itertools
    import random
    rng = random.Random(seed)
    for _ in range(count):
        items = rng.sample(['a', 'b', 'c', 'd', 'e', '10', '2'], rng.randint(1, 6))
        db = []
        for _ in range(rng.randint(1, 8)):
            if db and rng.random() < 0.3:
                t = list(rng.choice(db)[0])
                rng.shuffle(t)
            else:
                t = rng.sample(items, rng.randint(1, len(items)))
            db.append((t, [rng.randint(1, 9) for _ in t]))
        neighbours = {i: set() for i in items}
        for x, y in itertools.combinations(items, 2):
            if rng.random() < 0.6:
                neighbours[x].add(y)
                neighbours[y].add(x)
        total = sum(sum(u) for _, u in db)
        yield db, neighbours, rng.randint(1, max(1, total // 3)), rng


def _writeUtilityDatabaseForUtilityFixes(path, db, neighbours=None):
    lines = []
    for t, u in db:
        line = ' '.join(t) + ':' + str(sum(u)) + ':' + ' '.join(map(str, u))
        if neighbours is not None:
            m = dict(zip(t, u))
            line += ':' + ' '.join(str(m[i] + sum(m[j] for j in t if j in neighbours[i])) for i in t)
        lines.append(line)
    path.write_text('\n'.join(lines) + '\n')


def _writeNeighboursForUtilityFixes(path, neighbours):
    path.write_text('\n'.join(' '.join([i] + sorted(n)) for i, n in neighbours.items()) + '\n')


def _bruteForceUtilitiesForUtilityFixes(db, neighbours=None):
    """Utility and support of every itemset that occurs (and is spatial, if neighbours are given)."""
    import itertools
    items = sorted({i for t, _ in db for i in t})
    out = {}
    for k in range(1, len(items) + 1):
        for itemset in itertools.combinations(items, k):
            if neighbours is not None and not all(b in neighbours[a] for a, b in itertools.combinations(itemset, 2)):
                continue
            utility = support = 0
            for t, u in db:
                m = dict(zip(t, u))
                if all(i in m for i in itemset):
                    utility += sum(m[i] for i in itemset)
                    support += 1
            if support:
                out[frozenset(itemset)] = utility
    return out


def _mineQuietlyForUtilityFixes(miner):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    return miner


_EXAMPLE_FOR_UTILITY_FIXES = ("bread milk:5:3 2\nbread butter milk:13:1 8 4\nbread butter:6:2 4\n"
                              "bread milk jam:13:1 2 10\nbread butter milk:12:2 4 6\n")


def _checkHighUtilityMinerForUtilityFixes(cls, tmp_path, seed):
    path = tmp_path / 'db.txt'
    for db, _, minUtil, _ in _utilityDatabasesForUtilityFixes(seed, 60):
        _writeUtilityDatabaseForUtilityFixes(path, db)
        miner = _mineQuietlyForUtilityFixes(cls(str(path), minUtil=minUtil, sep=' '))
        got = {frozenset(x for x in k.split('\t') if x): int(v) for k, v in miner.getPatterns().items()}
        expected = {k: u for k, u in _bruteForceUtilitiesForUtilityFixes(db).items() if u >= minUtil}
        assert got == expected, (db, minUtil)


def test_fix_EFIM_extensionsAfterE(tmp_path):
    # The extensions of P U {e} are the secondary items after e, and identical transactions of the database are
    # merged before the first projection; the result is that of brute force and the candidates are unchanged.
    from PAMI.highUtilityPattern.basic.EFIM import EFIM
    _checkHighUtilityMinerForUtilityFixes(EFIM, tmp_path, 31)
    path = tmp_path / 'example.txt'
    path.write_text(_EXAMPLE_FOR_UTILITY_FIXES)
    miner = _mineQuietlyForUtilityFixes(EFIM(str(path), minUtil=20, sep=' '))
    assert miner.getNumberOfCandidates() == 6
    from PAMI.highUtilityPattern.basic.EFIM import _Transaction
    merged = EFIM._mergeIdenticalTransactions([_Transaction([1, 2], [3, 4], 7), _Transaction([1, 2], [1, 1], 2),
                                               _Transaction([2], [5], 5)])
    assert [(t.items, t.utilities, t.transactionUtility) for t in merged] == [([1, 2], [4, 5], 9), ([2], [5], 5)]


def test_fix_HMiner_mergeAnyOrder(tmp_path):
    # Transactions with the same items in a different input order are merged into one element of the CULs.
    from PAMI.highUtilityPattern.basic.HMiner import HMiner

    class Recorder(HMiner):
        firstLevel = None

        def _ExploreSearchTree(self, prefix, uList, minutil):
            if not prefix:
                Recorder.firstLevel = {u.item: len(u.elements) for u in uList}
            return super()._ExploreSearchTree(prefix, uList, minutil)

    path = tmp_path / 'db.txt'
    path.write_text("a b:5:2 3\nb a:7:4 3\na b:3:1 2\n")
    miner = _mineQuietlyForUtilityFixes(Recorder(str(path), minUtil=1, sep=' '))
    assert Recorder.firstLevel == {'a': 1, 'b': 1}
    assert {k: int(v) for k, v in miner.getPatterns().items()} == {'a': 6, 'b': 9, 'a\tb': 15}
    _checkHighUtilityMinerForUtilityFixes(HMiner, tmp_path, 32)


def test_fix_UPGrowth_localCounts(tmp_path):
    # A node of a local UP-tree counts the transactions of the paths inserted through it, so that DLU and DLN at
    # the next level subtract count * miu; the result is that of brute force.
    from PAMI.highUtilityPattern.basic import UPGrowth as module
    tree = module._UPTree()
    tree.addLocalTransaction([1, 2], 10, {1: 1, 2: 1}, 3)
    tree.addLocalTransaction([1], 4, {1: 1, 2: 1}, 2)
    assert tree.mapItemNodes[1].count == 5 and tree.mapItemNodes[2].count == 3
    _checkHighUtilityMinerForUtilityFixes(module.UPGrowth, tmp_path, 33)


def _checkRelativeMinerForUtilityFixes(cls, tmp_path, seed, percent):
    path = tmp_path / 'db.txt'
    for db, _, minUtil, rng in _utilityDatabasesForUtilityFixes(seed, 60):
        ratio = rng.choice([0.01, 0.5, 0.7, 0.9, 1.0, 1.5])
        _writeUtilityDatabaseForUtilityFixes(path, db)
        if percent:
            miner = cls(str(path), minUtil=minUtil, minUR=ratio * 100, sep=' ')
        else:
            miner = cls(str(path), minUtil=minUtil, ratio=ratio, sep=' ')
        _mineQuietlyForUtilityFixes(miner)
        single = {}
        for t, u in db:
            for i, x in zip(t, u):
                single[i] = single.get(i, 0) + x
        expected = {}
        for itemset, utility in _bruteForceUtilitiesForUtilityFixes(db).items():
            r = 1.0 if len(itemset) == 1 else utility / sum(single[i] for i in itemset)
            # parallelRHUIM reports single items with the ratio 1 whatever the threshold
            if utility >= minUtil and (r * 100 >= ratio * 100 or (not percent and len(itemset) == 1)):
                expected[itemset] = (utility, round(r, 9))
        got = {frozenset(k.split('\t')): (v[0], round(v[1], 9)) for k, v in miner.getPatterns().items()}
        assert got == expected, (db, minUtil, ratio)


def test_fix_parallelRHUIM_ratioPrunes(tmp_path):
    # The ratio bounds of RHUIM prune the level-wise search: {butter, milk, bread} (bound 25 / 39) is no longer
    # tested in the example, and the result is that of brute force.
    from PAMI.relativeHighUtilityPattern.parallel.parallelRHUIM import efimParallel
    path = tmp_path / 'example.txt'
    path.write_text(_EXAMPLE_FOR_UTILITY_FIXES)
    miner = _mineQuietlyForUtilityFixes(efimParallel(str(path), minUtil=20, ratio=0.7, sep=' '))
    assert miner.getNumberOfCandidates() == 5
    assert sorted(miner.getPatterns()) == ['butter\tbread', 'butter\tmilk', 'milk\tbread']
    _checkRelativeMinerForUtilityFixes(efimParallel, tmp_path, 34, percent=False)


def test_fix_RHUIM_rootRatio(tmp_path):
    # The ratio test is applied at the root: with minUR = 150 no itemset is an RHUI, and the items whose bound
    # su / u is below 1.5 are not explored.
    from PAMI.relativeHighUtilityPattern.basic.RHUIM import RHUIM
    path = tmp_path / 'db.txt'
    path.write_text("a b:6:5 1\na:4:4\n")
    miner = _mineQuietlyForUtilityFixes(RHUIM(str(path), minUtil=1, minUR=150, sep=' '))
    assert miner.getPatterns() == {}
    # b precedes a in the order of TWU: su(b) / u(b) = 6 / 1 passes, whereas su(a) / u(a) = 9 / 9 fails, so that
    # only {b} is tested (its extension by a has the bound 6 / 10); without the root test {a} was tested as well
    assert miner.getNumberOfCandidates() == 1
    _checkRelativeMinerForUtilityFixes(RHUIM, tmp_path, 35, percent=True)


def _streamBruteForceForUtilityFixes(db, minUtil, windowSize, paneSize):
    out = {}
    start, end = 0, windowSize * paneSize
    if len(db) < end:
        return out
    while end <= len(db):
        out[(start, end)] = {k: u for k, u in _bruteForceUtilitiesForUtilityFixes(db[start:end]).items()
                             if u >= minUtil}
        if end + paneSize > len(db):
            break
        start += paneSize
        end += paneSize
    return out


def test_fix_SHUGrowth_tailReduction(tmp_path):
    # The tail-based reduction is subtracted only in the panes in which the branch above the node is closed. The
    # earlier subtraction lost {a, g} here, since the node of d also holds the transactions that continue to e.
    from PAMI.highUtilityPatternsInStreams.SHUGrowth import SHUGrowth
    path = tmp_path / 'db.txt'
    path.write_text("a g d:4:1 2 1\na e d:17:10 3 4\na d e:17:6 3 8\n")
    miner = _mineQuietlyForUtilityFixes(SHUGrowth(str(path), str(tmp_path / 'o.txt'), minUtil=3, windowSize=1,
                                                  paneSize=2, sep=' '))
    got = {frozenset(p): u for p, u in miner.getPatterns()[(0, 2)]}
    assert got[frozenset({'a', 'g'})] == 3
    path.write_text(_EXAMPLE_FOR_UTILITY_FIXES)
    miner = _mineQuietlyForUtilityFixes(SHUGrowth(str(path), str(tmp_path / 'o.txt'), minUtil=12, windowSize=2,
                                                  paneSize=1, sep=' '))
    assert miner.getNumberOfCandidates() == 16
    assert sum(len(p) for p in miner.getPatterns().values()) == 11
    for db, _, minUtil, rng in _utilityDatabasesForUtilityFixes(36, 80):
        windowSize, paneSize = rng.randint(1, 3), rng.randint(1, 3)
        _writeUtilityDatabaseForUtilityFixes(path, db)
        miner = _mineQuietlyForUtilityFixes(SHUGrowth(str(path), str(tmp_path / 'o.txt'), minUtil=minUtil,
                                                      windowSize=windowSize, paneSize=paneSize, sep=' '))
        got = {w: {frozenset(p): int(u) for p, u in pats} for w, pats in miner.getPatterns().items()}
        assert got == _streamBruteForceForUtilityFixes(db, minUtil, windowSize, paneSize), (db, minUtil)


def test_fix_SHUIM_spatialLocalUtility(tmp_path):
    # The local utility of the recursion is the probable maximum utility in the projected database (the
    # neighbours of the item in the common neighbourhood); the result is that of brute force.
    from PAMI.highUtilitySpatialPattern.basic.SHUIM import SHUIM
    path, nPath = tmp_path / 'db.txt', tmp_path / 'nb.txt'
    for db, neighbours, minUtil, _ in _utilityDatabasesForUtilityFixes(37, 60):
        _writeUtilityDatabaseForUtilityFixes(path, db, neighbours)
        _writeNeighboursForUtilityFixes(nPath, neighbours)
        miner = _mineQuietlyForUtilityFixes(SHUIM(str(path), str(nPath), minUtil=minUtil, sep=' '))
        got = {frozenset(k.split('\t')): int(v) for k, v in miner.getPatterns().items()}
        expected = {k: u for k, u in _bruteForceUtilitiesForUtilityFixes(db, neighbours).items() if u >= minUtil}
        assert got == expected, (db, neighbours, minUtil)


def test_fix_TKSHUIM_noZeroUtility(tmp_path):
    # An itemset that does not occur in the database (utility 0) is not reported while fewer than k itemsets exist.
    from PAMI.highUtilitySpatialPattern.topk.TKSHUIM import TKSHUIM
    path, nPath = tmp_path / 'db.txt', tmp_path / 'nb.txt'
    db = [(['g'], [7]), (['g'], [2]), (['g'], [6]), (['e', 'b', 'd'], [4, 3, 1])]
    neighbours = {'b': {'g'}, 'd': {'g'}, 'e': {'g'}, 'g': {'b', 'd', 'e'}}
    _writeUtilityDatabaseForUtilityFixes(path, db, neighbours)
    _writeNeighboursForUtilityFixes(nPath, neighbours)
    miner = _mineQuietlyForUtilityFixes(TKSHUIM(str(path), str(nPath), k=8, sep=' '))
    assert miner.getPatterns() == {'g': 15, 'e': 4, 'b': 3, 'd': 1}


def test_fix_AssociationRules_thresholdRounding(tmp_path):
    """A rule whose measure equals the threshold exactly is kept, although its float value rounds below it.

    Six transactions with sup(a) = 5, sup(b) = 3 and sup(ab) = 2 give lift (2/6) / ((5/6)(3/6)) = 0.8, which evaluates
    to 0.7999999999999999; confidence(b => a) = (2/6) / (3/6) and leverage(a => b) are checked in the same way.
    """
    from fractions import Fraction
    from PAMI.AssociationRules.basic.lift import lift
    from PAMI.AssociationRules.basic.confidence import confidence
    from PAMI.AssociationRules.basic.leverage import leverage
    f = tmp_path / "patterns.txt"
    f.write_text("a:5\nb:3\na\tb:2\n")
    lv = float(Fraction(2, 6) - Fraction(5, 6) * Fraction(3, 6))
    for miner in (lift(str(f), minLift=0.8, dbLen=6), confidence(str(f), minConf=2 / 3),
                  leverage(str(f), minLev=lv, dbLen=6)):
        miner.mine()
        rules = {(tuple(a), tuple(c)) for a, c, *_ in miner.getAssociationRules()}
        assert (("b",), ("a",)) in rules, type(miner).__name__


# ---------------------------------------------------------------------------------------------------------------------
# Fix group 2: candidate counts of the Spark miners and the Apriori join of parallelApriori. The tests need PySpark
# and a Java runtime and are skipped otherwise. Expected values are brute-force counts of the running example.
# ---------------------------------------------------------------------------------------------------------------------

import pytest  # noqa: E402

_SPARK_DB_FOR_SPARK_FIXES = [["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
                             ["bread", "milk", "jam"], ["bread", "butter", "milk"]]
_TEMPORAL_FOR_SPARK_FIXES = "1\t1\t2\n2\t1\t3\t2\n3\t1\t3\n4\t1\t2\t4\n6\t1\t3\t2\n"
_TEMPORAL_NAMES_FOR_SPARK_FIXES = ("1\tbread\tmilk\n2\tbread\tbutter\tmilk\n3\tbread\tbutter\n"
                                   "4\tbread\tmilk\tjam\n6\tbread\tbutter\tmilk\n")


@pytest.fixture(scope="module")
def sparkForSparkFixes(realPyspark):
    import os
    import sys
    import shutil
    if not (os.environ.get("JAVA_HOME") or shutil.which("java")):
        pytest.skip("no Java runtime")
    os.environ["PYSPARK_PYTHON"] = sys.executable
    from pyspark import SparkConf, SparkContext
    active = getattr(SparkContext, "_active_spark_context", None)
    sc = active or SparkContext(conf=SparkConf().setMaster("local[2]").setAppName("test_algorithm_fixes")
                                .set("spark.ui.enabled", "false"))
    sc.setLogLevel("ERROR")
    yield sc
    if active is None:
        sc.stop()


def _mineBothForSparkFixes(make):
    """Mines with keepCandidates False and True; returns the two miners."""
    import contextlib
    import io
    miners = []
    for keep in (False, True):
        miner = make(keep)
        with contextlib.redirect_stdout(io.StringIO()):
            miner.mine()
        miners.append(miner)
    return miners


def _checkCountsForSparkFixes(miners, expected, patternsAsTuples):
    quiet, kept = miners
    assert quiet.getNumberOfCandidates() == kept.getNumberOfCandidates() == expected
    candidates = kept.getCandidatePatterns()
    assert len(candidates) == expected                           # no candidate is counted twice
    assert set(patternsAsTuples(kept.getPatterns())) <= set(candidates)


def test_fix_parallelFPGrowth_countCandidates(sparkForSparkFixes):
    import pandas as pd
    from PAMI.frequentPattern.pyspark.parallelFPGrowth import parallelFPGrowth
    miners = _mineBothForSparkFixes(lambda keep: parallelFPGrowth(
        pd.DataFrame({"Transactions": _SPARK_DB_FOR_SPARK_FIXES}), 3, 2, keepCandidates=keep))
    # 4 items; the base of butter holds bread and milk, that of milk holds bread
    _checkCountsForSparkFixes(miners, 7, lambda patterns: patterns)
    assert {frozenset(p): s for p, s in miners[0].getPatterns().items()} == {
        frozenset(["bread"]): 5, frozenset(["milk"]): 4, frozenset(["butter"]): 3,
        frozenset(["bread", "milk"]): 4, frozenset(["bread", "butter"]): 3}
    # a split item: the sub-units count the pairs of their items (the count is not 0, and the same in both modes)
    db = [["a", "b", "c", "d", "e"], ["a", "b", "c", "d"], ["a", "b", "c"], ["a", "c", "d", "e"], ["b", "c", "e"],
          ["a", "b", "d", "e"], ["c", "d", "e"], ["a", "e"]]
    split = _mineBothForSparkFixes(lambda keep: parallelFPGrowth(pd.DataFrame({"Transactions": db}), 2, 2,
                                                                 numGroups=8, heavyFactor=0.3, keepCandidates=keep))
    assert split[0].getNumberOfCandidates() == split[1].getNumberOfCandidates() > 0
    assert len(split[1].getCandidatePatterns()) == split[1].getNumberOfCandidates()


def test_fix_parallelECLAT_countCandidates(sparkForSparkFixes):
    import pandas as pd
    from PAMI.frequentPattern.pyspark.parallelECLAT import parallelECLAT
    miners = _mineBothForSparkFixes(lambda keep: parallelECLAT(
        pd.DataFrame({"Transactions": _SPARK_DB_FOR_SPARK_FIXES}), 3, 2, keepCandidates=keep))
    # before the fix, keepCandidates=False gave 0
    _checkCountsForSparkFixes(miners, 7, lambda patterns: patterns)


def test_fix_ADFPGrowth_countCandidates(sparkForSparkFixes):
    import pandas as pd
    from PAMI.frequentPattern.pyspark.ADFPGrowth import ADFPGrowth
    frame = pd.DataFrame({"Transactions": _SPARK_DB_FOR_SPARK_FIXES})
    # default: 4 items and the 3 pairs of the exact pair scan; the extensions are read from the pair supports
    miners = _mineBothForSparkFixes(lambda keep: ADFPGrowth(frame, 3, 2, keepCandidates=keep))
    _checkCountsForSparkFixes(miners, 7, lambda patterns: [tuple(p.split("\t")) for p in patterns])
    # without the pair scan the conditional pattern bases are counted, as in parallelFPGrowth: 4 + 2 + 1
    plain = _mineBothForSparkFixes(lambda keep: ADFPGrowth(frame, 3, 2, pairPruning=False, fpArray=False,
                                                           keepCandidates=keep))
    _checkCountsForSparkFixes(plain, 7, lambda patterns: [tuple(p.split("\t")) for p in patterns])
    assert miners[0].getPatterns() == plain[0].getPatterns()


def test_fix_parallelApriori_aprioriJoin(sparkForSparkFixes):
    import itertools
    import random
    import pandas as pd
    from PAMI.frequentPattern.pyspark.parallelApriori import parallelApriori

    def everyPairJoin(level, length):                      # the join before the fix: every pair of the level
        unions = {tuple(sorted(set(a) | set(b))) for a, b in itertools.combinations(level, 2)}
        frequent = {tuple(sorted(p)) for p in level}
        return sorted(u for u in unions if len(u) == length
                      and all(s in frequent for s in itertools.combinations(u, length - 1)))
    rng = random.Random(7)
    for _ in range(300):
        k = rng.randint(1, 4)
        items = "abcdefgh"[:rng.randint(k, 8)]
        every = list(itertools.combinations(items, k))
        level = rng.sample(every, rng.randint(0, len(every)))
        assert parallelApriori._genCandidateItemsets(level, k + 1) == everyPairJoin(level, k + 1)
    assert parallelApriori._genCandidateItemsets([("a", "b"), ("a", "c"), ("b", "d")], 3) == []
    miners = _mineBothForSparkFixes(lambda keep: parallelApriori(
        pd.DataFrame({"Transactions": _SPARK_DB_FOR_SPARK_FIXES}), 3, 1, keepCandidates=keep))
    _checkCountsForSparkFixes(miners, 7, lambda patterns: [(p,) if isinstance(p, str) else p for p in patterns])


def test_fix_parallelPFPGrowth_countCandidates(sparkForSparkFixes, tmp_path):
    from PAMI.periodicFrequentPattern.basic.parallelPFPGrowth import parallelPFPGrowth as basicMiner
    from PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth import parallelPFPGrowth as sparkMiner
    path = tmp_path / "temporal.txt"
    path.write_text(_TEMPORAL_FOR_SPARK_FIXES)
    # 4 items, and (2, 1) in the projected tree of item 2
    basic = _mineBothForSparkFixes(lambda keep: basicMiner(str(path), 3, 2, 1, keepCandidates=keep))
    _checkCountsForSparkFixes(basic, 5, lambda patterns: [tuple(p.split("\t")) for p in patterns])
    assert basic[0].getPatterns() == {"1": [5, 2], "2": [4, 2], "2\t1": [4, 2]}
    old = _mineBothForSparkFixes(lambda keep: sparkMiner(str(path), 3, 2, 1, keepCandidates=keep))
    _checkCountsForSparkFixes(old, 5, lambda patterns: [tuple(p.split("\t")) for p in patterns])
    assert old[0].getPatterns() == {"1": 5, "2": 4, "2\t1": 4}


def test_fix_parallel3PGrowth_countCandidates(sparkForSparkFixes, tmp_path):
    from PAMI.partialPeriodicPattern.pyspark.parallel3PGrowth import parallel3PGrowth
    path = tmp_path / "temporal.txt"
    path.write_text(_TEMPORAL_NAMES_FOR_SPARK_FIXES)
    miners = _mineBothForSparkFixes(lambda keep: parallel3PGrowth(str(path), 2, 2, keepCandidates=keep))
    # 4 items, and {milk, bread} in the base of milk
    _checkCountsForSparkFixes(miners, 5, lambda patterns: [tuple(p.split("\t")) for p in patterns])
    assert miners[0].getPatterns() == {"bread": 4, "milk": 3, "milk\tbread": 3}


# ----------------------------------------------------------------------------------------------------------------------
# GPU miners (cuda), on CPU stand-ins of cupy and pycuda whose kernels are Python ports of the CUDA kernels; they test
# the host code of the miners, not the kernels on a GPU
# ----------------------------------------------------------------------------------------------------------------------

def _arrayForGpuFixes():
    import numpy as np

    class _A(np.ndarray):
        def get(self):
            return np.asarray(self)
    return lambda x: np.asarray(x).view(_A)


def _cupyForGpuFixes():
    import types
    import numpy as np
    wrap = _arrayForGpuFixes()

    class RawKernel:
        def __init__(self, code, name):
            self.code, self.name = code, name

        def __call__(self, grid, block, args):
            if self.name == "batchedIntersectCount":                 # cuApriori
                flat, offsets, left, right, supports, n = args
                for p in range(int(n)):
                    a = flat[offsets[left[p]]:offsets[left[p] + 1]]
                    b = flat[offsets[right[p]]:offsets[right[p] + 1]]
                    supports[p] = len(np.intersect1d(a, b))
            elif self.name == "batchedSupport":                      # cuAprioriBit
                M, left, right, supports, n, words = args
                M = np.asarray(M).reshape(-1, int(words))
                for p in range(int(n)):
                    supports[p] = sum(bin(int(w)).count("1") for w in np.bitwise_and(M[left[p]], M[right[p]]))
            elif self.name == "supportKernel":                       # fuzzy miners
                matrix, pa, pb, out, n = args[:5]
                m = np.asarray(matrix).reshape(-1, int(n))
                for p in range(len(pa)):
                    out[p] = np.minimum(m[pa[p]], m[pb[p]]).sum()
            elif self.name == "intersectionKernel":
                matrix, pa, pb, out, n = args
                m = np.asarray(matrix).reshape(-1, int(n))
                for p in range(len(pa)):
                    out[p] = np.minimum(m[pa[p]], m[pb[p]])
            elif self.name == "periodKernel":
                matrix, ts, out, n, rows, last = args
                m = np.asarray(matrix).reshape(-1, int(n))
                for r in range(int(rows)):
                    prev, gap = 0.0, 0.0
                    for t in range(int(n)):
                        if m[r, t] > 0:
                            gap, prev = max(gap, ts[t] - prev), ts[t]
                    out[r] = max(gap, last - prev)
            elif self.name == "searchGPU":                           # GPUEFIM, cuREFIM
                (items, utils, iStart, iEnd, nT, cands, cSize, nC, cost, loc, sub, secRef, secs, nSec) = args
                for tid in range(int(nT)):
                    start, end = int(iStart[tid]), int(iEnd[tid])
                    for i in range(int(nC)):
                        c = [int(cands[i * cSize + j]) for j in range(cSize)]
                        found = foundCost = foundLoc = 0
                        for j in range(start, end):
                            if found < cSize and items[j] == c[found]:
                                found, foundCost, foundLoc = found + 1, foundCost + int(utils[j]), j
                        if found != cSize:
                            continue
                        cost[i] += foundCost
                        for j in range(foundLoc + 1, end):
                            if secs[int(secRef[i]) * nSec + int(items[j])]:
                                foundCost += int(utils[j])
                        temp = 0
                        for j in range(foundLoc + 1, end):
                            if secs[int(secRef[i]) * nSec + int(items[j])]:
                                loc[i * nSec + int(items[j])] += foundCost
                                sub[i * nSec + int(items[j])] += foundCost - temp
                                temp += int(utils[j])
            else:
                raise NotImplementedError(self.name)

    cp = types.ModuleType("cupy")
    cp.float32, cp.float64, cp.uint32 = np.float32, np.float64, np.uint32
    cp.array = lambda a, dtype=None: wrap(np.array(a, dtype=dtype))
    cp.asarray = cp.array
    cp.asnumpy = np.asarray
    cp.zeros = lambda s, dtype=float: wrap(np.zeros(s, dtype=dtype))
    cp.empty = cp.zeros
    cp.stack = lambda seq: wrap(np.stack([np.asarray(x) for x in seq]))
    cp.concatenate = lambda seq: wrap(np.concatenate([np.asarray(x) for x in seq]))
    cp.minimum = lambda a, b: wrap(np.minimum(a, b))
    cp.bitwise_and = lambda a, b: wrap(np.bitwise_and(a, b))
    cp.intersect1d = lambda a, b, assume_unique=False: wrap(np.intersect1d(a, b, assume_unique=assume_unique))
    device = type("Device", (), {"__init__": lambda self, *a: None, "use": lambda self: None})
    stream = types.SimpleNamespace(synchronize=lambda: None)
    cp.cuda = types.SimpleNamespace(Device=device, get_current_stream=lambda: stream,
                                    runtime=types.SimpleNamespace(deviceSynchronize=lambda: None))
    cp.RawKernel = RawKernel
    return cp


def _pycudaForGpuFixes():
    """pycuda with gpuarray (cudaAprioriGCT) and the intersection kernel of cudaAprioriTID."""
    import types
    import numpy as np
    pycuda = types.ModuleType("pycuda")
    subs = {s: types.ModuleType("pycuda." + s) for s in ("gpuarray", "autoinit", "driver", "compiler")}
    for s, m in subs.items():
        setattr(pycuda, s, m)
    ga, drv = subs["gpuarray"], subs["driver"]
    ga.to_gpu = lambda a: np.array(a)
    ga.sum = lambda a, dtype=None, stream=None: types.SimpleNamespace(
        get=lambda: np.asarray(np.asarray(a).sum(dtype=dtype or np.asarray(a).dtype)))

    class Mem:
        def __init__(self, nbytes):
            self.arr = None

    def htod(h, a):
        h.arr = np.array(a, copy=True)

    def dtoh(a, h):
        a[...] = h.arr
    drv.mem_alloc, drv.memcpy_htod, drv.memcpy_dtoh = Mem, htod, dtoh
    drv.Context = types.SimpleNamespace(synchronize=lambda: None)
    drv.DeviceAllocation = types.SimpleNamespace(free=lambda h: None)

    def intersection(this, that, start, values, result, resultX, resultY, block=None, grid=None):
        T, H, S, V, R = this.arr, that.arr, start.arr, values.arr.ravel(), result.arr.ravel()
        for x in range(int(resultX)):
            for y in range(int(resultY)):
                v = V[T[x] + y]
                if v == 0:
                    continue
                for i in range(int(resultY)):
                    w = V[H[x] + i]
                    if w == 0:
                        break
                    if v == w:
                        R[S[x] + y] = v
                        break
        result.arr = R.reshape(result.arr.shape)

    subs["compiler"].SourceModule = type("SourceModule", (), {
        "__init__": lambda self, *a, **k: None, "get_function": lambda self, name: intersection})
    return {"pycuda": pycuda, **{"pycuda." + k: v for k, v in subs.items()}}


def _loadForGpuFixes(monkeypatch, module, name=None):
    import importlib
    import sys
    monkeypatch.setitem(sys.modules, "cupy", _cupyForGpuFixes())
    for k, v in _pycudaForGpuFixes().items():
        monkeypatch.setitem(sys.modules, k, v)
    for cached in [m for m in sys.modules if m.startswith("PAMI.") and (".cuda" in m or ".parallel." in m)]:
        monkeypatch.delitem(sys.modules, cached)
    return getattr(importlib.import_module(module), name or module.rsplit(".", 1)[1])


def _quietForGpuFixes(miner):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    return miner


def _transactionsForGpuFixes(count, seed):
    import random
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        n, m = rng.randint(1, 10), rng.randint(1, 6)
        db = [rng.sample(range(1, m + 1), rng.randint(1, m)) for _ in range(n)]
        if rng.random() < 0.2:
            db = [db[0]] * n
        out.append((db, rng.choice([1, 2, 3, 0.3, 0.5])))
    return out


def _aprioriReferenceForGpuFixes(db, minSup):
    """The frequent patterns (frozensets of str) and the number of candidates of Apriori with its prune step."""
    import itertools
    db = [{str(x) for x in t} for t in db]
    minSup = minSup if isinstance(minSup, int) else minSup * len(db)
    sup = lambda X: sum(1 for t in db if X <= t)
    items = sorted(set().union(*db))
    count = len(items)
    level = {frozenset([i]) for i in items if sup({i}) >= minSup}
    out = {X: sup(X) for X in level}
    while len(level) > 1:
        cands = {a | b for a, b in itertools.combinations(level, 2)
                 if len(a | b) == len(a) + 1 and all((a | b) - {x} in level for x in a | b)}
        count += len(cands)
        level = {X for X in cands if sup(X) >= minSup}
        out.update({X: sup(X) for X in level})
    return out, count


def _checkAprioriForGpuFixes(cls):
    import pandas as pd
    for db, minSup in _transactionsForGpuFixes(40, 3) + [([["bread", "milk"], ["bread", "butter", "milk"],
                                                        ["bread", "butter"], ["bread", "milk", "jam"],
                                                        ["bread", "butter", "milk"]], 3)]:
        miner = _quietForGpuFixes(cls(pd.DataFrame({"Transactions": db}), minSup))
        got = {frozenset(k.split() if isinstance(k, str) else map(str, k)): int(v)
               for k, v in miner.getPatterns().items()}
        expected, count = _aprioriReferenceForGpuFixes(db, minSup)
        assert got == expected, (db, minSup)
        assert miner.getNumberOfCandidates() == count, (db, minSup)


def test_fix_aprioriJoin_pruneStep():
    from PAMI._aprioriJoin import aprioriJoin
    keys = [("a", "b"), ("a", "c"), ("a", "d"), ("b", "c")]
    # (a, b, c) has all its subsets; (a, b, d) lacks (b, d), (a, c, d) lacks (c, d)
    assert aprioriJoin(keys) == [(0, 1, ("a", "b", "c"))]
    assert [u for _, _, u in aprioriJoin([(1,), (2,), (3,)])] == [(1, 2), (1, 3), (2, 3)]


def test_fix_cuApriori_pruneStep(monkeypatch):
    _checkAprioriForGpuFixes(_loadForGpuFixes(monkeypatch, "PAMI.frequentPattern.cuda.cuApriori"))


def test_fix_cuAprioriBit_pruneStepAndCountOnce(monkeypatch):
    _checkAprioriForGpuFixes(_loadForGpuFixes(monkeypatch, "PAMI.frequentPattern.cuda.cuAprioriBit"))


def test_fix_cudaAprioriGCT_pruneStep(monkeypatch):
    _checkAprioriForGpuFixes(_loadForGpuFixes(monkeypatch, "PAMI.frequentPattern.cuda.cudaAprioriGCT"))


def test_fix_cudaAprioriTID_pruneStep(monkeypatch):
    _checkAprioriForGpuFixes(_loadForGpuFixes(monkeypatch, "PAMI.frequentPattern.cuda.cudaAprioriTID"))


def _fuzzyDatabasesForGpuFixes(count, seed):
    import random
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        n = rng.randint(1, 7)
        items = "abcd"[:rng.randint(1, 4)]
        labels = [i + "." + r for i in items for r in "LM"]
        T = [rng.sample(labels, rng.randint(1, min(5, len(labels)))) for _ in range(n)]
        F = [[rng.choice([0.25, 0.5, 0.75, 1.0]) for _ in t] for t in T]
        ts, cur = [], 0
        for _ in range(n):
            cur += rng.choice([0, 1, 2, 3])
            ts.append(max(cur, 1))
        nb = {i: set() for i in items}
        for x in items:
            for y in items:
                if x < y and rng.random() < 0.6:
                    nb[x].add(y)
                    nb[y].add(x)
        out.append((T, F, ts, rng.choice([1, 2, 0.25]), rng.choice([1, 2, 3, 10]), items, nb))
    return out


def _fuzzyReferenceForGpuFixes(T, F, ts, minSup, maxPer=None, nb=None, k=None):
    """Fuzzy (periodic, geo-referenced) frequent patterns by brute force; degrees are multiples of 1/4, exact in
    float32. k keeps the k regions of an item with the largest fuzzy support (ties by first occurrence)."""
    import itertools
    base = lambda l: l.rsplit(".", 1)[0]
    if k:
        total = {}
        for t, f in zip(T, F):
            for l, v in zip(t, f):
                total[l] = total.get(l, 0) + v
        byItem = {}
        for l in total:
            byItem.setdefault(base(l), []).append(l)
        keep = {l for ls in byItem.values() for l in sorted(ls, key=lambda l: total[l], reverse=True)[:k]}
        F = [[v for l, v in zip(t, f) if l in keep] for t, f in zip(T, F)]
        T = [[l for l in t if l in keep] for t in T]
    minSup = minSup if isinstance(minSup, int) else minSup * len(T)
    D = [dict(zip(t, f)) for t, f in zip(T, F)]
    labels = sorted({l for t in T for l in t})
    out = {}
    for r in range(1, len(labels) + 1):
        for X in itertools.combinations(labels, r):
            if len({base(l) for l in X}) < r:
                continue
            if nb is not None and any(base(y) not in nb[base(x)] for x, y in itertools.combinations(X, 2)):
                continue
            occ = [i for i, d in enumerate(D) if all(l in d for l in X)]
            s = sum(min(D[i][l] for l in X) for i in occ)
            if s < minSup:
                continue
            if maxPer is None:
                out[frozenset(X)] = s
                continue
            stamps = [ts[i] for i in occ]
            per = max(b - a for a, b in zip([0] + stamps, stamps + [max(ts)]))
            if per <= maxPer:
                out[frozenset(X)] = (s, per) if nb is None else s
    return out


def test_fix_cuFPFPMiner_periodicityPrunes(monkeypatch):
    import pandas as pd
    cls = _loadForGpuFixes(monkeypatch, "PAMI.fuzzyPeriodicFrequentPattern.cuda.cuFPFPMiner")
    for T, F, ts, minSup, maxPer, items, nb in _fuzzyDatabasesForGpuFixes(40, 5):
        miner = _quietForGpuFixes(cls(pd.DataFrame({"TS": ts, "Transactions": T, "fuzzyValues": F}), minSup, maxPer,
                                      keepCandidates=True))
        got = {frozenset(k): (float(v[0]), int(v[1])) for k, v in miner.getPatterns().items()}
        assert got == _fuzzyReferenceForGpuFixes(T, F, ts, minSup, maxPer), (T, F, ts, minSup, maxPer)
        # every candidate with two or more fuzzy items has only reported subsets (prune step and periodicity)
        for c in miner.getCandidatePatterns():
            if len(c) > 1:
                assert all(frozenset(c) - {x} in got for x in c), c


def test_fix_cuFGPFPMiner_pruneAndK(monkeypatch):
    import pandas as pd
    cls = _loadForGpuFixes(monkeypatch, "PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.cuda.cuFGPFPMiner")
    for T, F, ts, minSup, maxPer, items, nb in _fuzzyDatabasesForGpuFixes(40, 6):
        nbFrame = pd.DataFrame({"items": list(items), "Neighbours": [sorted(nb[i]) for i in items]})
        for k in (0, 1):
            miner = _quietForGpuFixes(cls(pd.DataFrame({"TS": ts, "Transactions": T, "fuzzyValues": F}), nbFrame,
                                          minSup, maxPer, k=k, keepCandidates=True))
            got = {frozenset(key): float(v) for key, v in miner.getPatterns().items()}
            assert got == _fuzzyReferenceForGpuFixes(T, F, ts, minSup, maxPer, nb, k), (T, F, ts, minSup, maxPer, k)
            for c in miner.getCandidatePatterns():
                if len(c) > 1:
                    assert all(frozenset(c) - {x} in got for x in c), c


def test_fix_cuMFFIMiner_countAfterPrune(monkeypatch):
    import pandas as pd
    cls = _loadForGpuFixes(monkeypatch, "PAMI.fuzzyFrequentPattern.cuda.cuMFFIMiner")
    T = [["a.L", "a.M", "b.M", "b.H", "c.L"], ["a.L", "a.M", "b.M", "b.H", "c.L", "c.M"], ["a.L", "a.M", "c.L", "c.M"],
         ["b.M", "b.H", "c.L"], ["a.L", "a.M", "b.M", "c.L", "c.M"]]
    F = [[0.8, 0.2, 0.6, 0.4, 1.0], [0.6, 0.4, 0.2, 0.8, 0.4, 0.6], [0.8, 0.2, 0.6, 0.4], [0.4, 0.6, 1.0],
         [0.4, 0.6, 1.0, 0.8, 0.2]]
    miner = _quietForGpuFixes(cls(pd.DataFrame({"Transactions": T, "fuzzyValues": F}), 1, keepCandidates=True))
    # 6 items, 12 pairs and 3 triples; (a.L, b.H, c.M) and (a.L, b.M, c.M) fail the prune step and are not counted
    assert miner.getNumberOfCandidates() == 21 and len(miner.getPatterns()) == 16
    assert ("a.L", "b.H", "c.M") not in set(miner.getCandidatePatterns())
    for T, F, ts, minSup, maxPer, items, nb in _fuzzyDatabasesForGpuFixes(40, 7):
        miner = _quietForGpuFixes(cls(pd.DataFrame({"Transactions": T, "fuzzyValues": F}), minSup,
                                      keepCandidates=True))
        got = {frozenset(k): float(v) for k, v in miner.getPatterns().items()}
        assert got == _fuzzyReferenceForGpuFixes(T, F, ts, minSup), (T, F, minSup)
        for c in miner.getCandidatePatterns():
            if len(c) > 1:
                assert all(frozenset(c) - {x} in got for x in c), c


def test_fix_cuREFIM_ratioPrunes(monkeypatch, tmp_path):
    import itertools
    import random
    cls = _loadForGpuFixes(monkeypatch, "PAMI.relativeHighUtilityPattern.parallel.cuREFIM", "GPUEFIM")
    rng = random.Random(8)
    path = tmp_path / "u.txt"
    example = [{"bread": 3, "milk": 2}, {"bread": 1, "butter": 8, "milk": 4}, {"bread": 2, "butter": 4},
               {"bread": 1, "milk": 2, "jam": 10}, {"bread": 2, "butter": 4, "milk": 6}]
    cases = [(example, 20, 0.7)]
    for _ in range(40):
        items = ["i%d" % x for x in range(rng.randint(1, 5))]
        db = [{i: rng.randint(1, 9) for i in rng.sample(items, rng.randint(1, len(items)))}
              for _ in range(rng.randint(1, 7))]
        cases.append((db, rng.choice([1, 5, 10, 20]), rng.choice([0.0, 0.5, 0.7, 0.9])))
    for db, minUtil, ratio in cases:
        path.write_text("".join(" ".join(t) + ":" + str(sum(t.values())) + ":" + " ".join(map(str, t.values())) + "\n"
                                for t in db))
        miner = _quietForGpuFixes(cls(str(path), minUtil, str(ratio), " "))
        single = {i: sum(t.get(i, 0) for t in db) for t in db for i in t}
        expected = {}
        for r in range(1, len(single) + 1):
            for X in itertools.combinations(sorted(single), r):
                u = sum(sum(t[i] for i in X) for t in db if all(i in t for i in X))
                ur = 1.0 if r == 1 else u / sum(single[i] for i in X)
                if u >= minUtil and ur >= ratio:
                    expected[frozenset(X)] = (u, ur)
        got = {frozenset(k): (int(v[0]), float(v[1])) for k, v in miner.getPatterns().items()}
        assert got.keys() == expected.keys(), (db, minUtil, ratio)
        assert all(got[k][0] == expected[k][0] and abs(got[k][1] - expected[k][1]) < 1e-9 for k in got)
        if db is example:
            # {butter, milk, bread} is pruned: su = 25 but 25 / (16 + 14 + 9) < 0.7
            assert miner.getNumberOfCandidates() == 5


# ---------------------------------------------------------------- group 5: periodic, uncertain, fuzzy, weighted


def _mineQuietlyForGroup5(miner):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    return miner


def _expectedSupportsForGroup5(db, minSup):
    """Brute force: every itemset whose expected support reaches minSup (db: list of dicts item -> probability)."""
    import itertools
    items = sorted({i for t in db for i in t})
    out = {}
    for k in range(1, len(items) + 1):
        for X in itertools.combinations(items, k):
            s = 0.0
            for t in db:
                if all(x in t for x in X):
                    p = 1.0
                    for x in X:
                        p *= t[x]
                    s += p
            if s >= minSup:
                out[frozenset(X)] = s
    return out


def _writeUncertainForGroup5(path, db):
    path.write_text(''.join('\t'.join(t) + ':' + '\t'.join(repr(v) for v in t.values()) + '\n' for t in db))


def _randomUncertainForGroup5(rnd):
    names = 'abcdef'[:rnd.randint(1, 6)]
    db = [t for t in ({x: rnd.choice((0.2, 0.5, 0.8, 0.95, 1.0)) for x in names if rnd.random() < 0.8}
                      for _ in range(rnd.choice((1, 2, 4, 8)))) if t]
    return db or [{'a': 1.0}]


def _checkTubeForGroup5(cls, tmp_path):
    import random
    from PAMI.uncertainFrequentPattern.basic.PUFGrowth import PUFGrowth
    rnd = random.Random(11)
    path = tmp_path / "u.txt"
    for _ in range(40):
        db = _randomUncertainForGroup5(rnd)
        _writeUncertainForGroup5(path, db)
        minSup = rnd.choice((0.3, 0.5, 1, 2))
        boundary = minSup * len(db) if isinstance(minSup, float) else minSup
        miner = _mineQuietlyForGroup5(cls(str(path), minSup))
        got = {frozenset(k.split()): v for k, v in miner.getPatterns().items()}
        expected = _expectedSupportsForGroup5(db, boundary)
        # patterns whose expected support equals minSup up to rounding are not decided by the comparison
        diff = {x for x in set(got) ^ set(expected) if abs((got.get(x) or expected.get(x)) - boundary) > 1e-9}
        assert not diff, (db, minSup, diff)
        assert all(abs(got[x] - expected[x]) < 1e-9 for x in set(got) & set(expected))
        puf = _mineQuietlyForGroup5(PUFGrowth(str(path), minSup))
        assert miner.getNumberOfCandidates() <= puf.getNumberOfCandidates()


def test_fix_TubeS_upperBound(tmp_path):
    # one transaction of six items of probability 0.8: every 4-itemset has expected support 0.8 ** 4 = 0.4096 >= 0.4;
    # the old bound (square of the second-largest probability, depth of the conditional tree) missed {a, d, e, f},
    # {b, d, e, f} and {c, d, e, f}
    import itertools
    from PAMI.uncertainFrequentPattern.basic.TubeS import TubeS
    path = tmp_path / "u.txt"
    path.write_text('a\tb\tc\td\te\tf:0.8\t0.8\t0.8\t0.8\t0.8\t0.8\n')
    got = {frozenset(k.split()) for k in _mineQuietlyForGroup5(TubeS(str(path), 0.4)).getPatterns()}
    expected = {frozenset(X) for k in range(1, 7) for X in itertools.combinations('abcdef', k) if 0.8 ** k >= 0.4}
    assert len(expected) == 56 and got == expected
    _checkTubeForGroup5(TubeS, tmp_path)


def test_fix_TubeP_tighterBound(tmp_path):
    # tube-P bounds a pattern of k >= 3 items by the cap times the largest probabilities of its items other than the
    # last two: here the cap of b is 1.0, so that PUF-growth tests {b, a, c} (expected support 0.5 < minSup = 1),
    # whereas tube-P multiplies the cap by the probability 0.5 of c and does not generate it (5 candidates, not 6)
    from PAMI.uncertainFrequentPattern.basic.TubeP import TubeP
    from PAMI.uncertainFrequentPattern.basic.PUFGrowth import PUFGrowth
    path = tmp_path / "u.txt"
    db = [{'c': 1.0}, {'a': 1.0, 'b': 1.0, 'c': 0.5}]
    _writeUncertainForGroup5(path, db)
    tubeP = _mineQuietlyForGroup5(TubeP(str(path), 1))
    puf = _mineQuietlyForGroup5(PUFGrowth(str(path), 1))
    assert (tubeP.getNumberOfCandidates(), puf.getNumberOfCandidates()) == (5, 6)
    assert {frozenset(k.split()) for k in tubeP.getPatterns()} == set(_expectedSupportsForGroup5(db, 1))
    _checkTubeForGroup5(TubeP, tmp_path)


def _partialPeriodicForGroup5(db, minPS, period, relativePS=None):
    """Brute force of the partial periodic model (db: list of (timestamp, items)); value [PS, 1, sup] or [PS, RPS]."""
    import itertools
    items = sorted({i for _, t in db for i in t})
    sup = {i: sum(i in t for _, t in db) for i in items}
    out = {}
    for k in range(1, len(items) + 1):
        for X in itertools.combinations(items, k):
            ts = sorted(t0 for t0, t in db if set(X) <= set(t))
            ps = sum(1 for a, b in zip(ts, ts[1:]) if b - a <= period)
            if ps < minPS:
                continue
            if k == 1:
                out[frozenset(X)] = [ps, 1, sup[X[0]]]
            else:
                m = min(sup[x] for x in X)
                rps = ps / (m - 1) if m > 1 else 0
                if relativePS is None or rps >= relativePS:
                    out[frozenset(X)] = [ps, rps]
    return out


def _randomTemporalForGroup5(rnd):
    ts, db = 0, []
    for _ in range(rnd.choice((1, 3, 6, 10, 14))):
        ts += rnd.choice((0, 1, 1, 2, 3)) if db else rnd.randint(1, 3)
        t = [x for x in 'abcde' if rnd.random() < 0.6]
        if t:
            db.append((ts, t))
    return db or [(1, ['a'])]


def _writeShuffledTemporalForGroup5(path, db, rnd):
    order = db[:]
    rnd.shuffle(order)
    path.write_text(''.join('\t'.join([str(ts)] + t) + '\n' for ts, t in order))


def test_fix_GThreePGrowth_unsortedInput(tmp_path):
    import random
    from PAMI.partialPeriodicPattern.basic.GThreePGrowth import GThreePGrowth
    # a occurs at 1, 2 and 3, so PS(a) = 2 with period 1; scanned in the input order 3, 1, 2 it had PS = 1
    path = tmp_path / "t.txt"
    path.write_text("3\ta\n1\ta\n2\ta\n")
    assert _mineQuietlyForGroup5(GThreePGrowth(str(path), 2, 1, 0)).getPatterns() == {'a ': [2, 1, 3]}
    rnd = random.Random(3)
    for _ in range(60):
        db = _randomTemporalForGroup5(rnd)
        _writeShuffledTemporalForGroup5(path, db, rnd)
        minPS, period, rel = rnd.choice((1, 2, 3)), rnd.choice((1, 2, 3)), rnd.choice((0, 0.5, 1.0))
        got = {frozenset(k.split()): v for k, v in
               _mineQuietlyForGroup5(GThreePGrowth(str(path), minPS, period, rel)).getPatterns().items()}
        assert got == _partialPeriodicForGroup5(db, minPS, period, rel), (db, minPS, period, rel)


def test_fix_Max3PGrowth_unsortedInput(tmp_path):
    import random
    from PAMI.partialPeriodicPattern.maximal.Max3PGrowth import Max3PGrowth
    path = tmp_path / "t.txt"
    path.write_text("3\ta\tb\n1\ta\tb\n2\ta\n")
    assert {frozenset(k.split()): v for k, v in
            _mineQuietlyForGroup5(Max3PGrowth(str(path), 2, 1)).getPatterns().items()} == {frozenset('a'): 2}
    rnd = random.Random(4)
    for _ in range(60):
        db = _randomTemporalForGroup5(rnd)
        _writeShuffledTemporalForGroup5(path, db, rnd)
        minPS, period = rnd.choice((1, 2, 3)), rnd.choice((1, 2, 3))
        allPatterns = {x: v[0] for x, v in _partialPeriodicForGroup5(db, minPS, period).items()}
        maximal = {x: v for x, v in allPatterns.items() if not any(x < y for y in allPatterns)}
        got = {frozenset(k.split()): v for k, v in
               _mineQuietlyForGroup5(Max3PGrowth(str(path), minPS, period)).getPatterns().items()}
        assert got == maximal, (db, minPS, period)


def _runInterleavedForGroup5(makers):
    """Mine each miner alone, then all of them at the same time in threads; return both results."""
    import sys
    import threading

    def result(m):
        return dict(m.getPatterns()), m.getNumberOfCandidates()
    alone = [result(_mineQuietlyForGroup5(make())) for make in makers]
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        together = []
        for _ in range(4):
            miners = [make() for make in makers]
            threads = [threading.Thread(target=m.mine) for m in miners]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            together.append([result(m) for m in miners])
    finally:
        sys.setswitchinterval(interval)
    return alone, together


def _randomFrameForGroup5():
    import random
    import pandas as pd
    rnd = random.Random(3)
    return pd.DataFrame({"TS": list(range(1, 201)),
                         "Transactions": [[x for x in 'abcdefgh' if rnd.random() < 0.5] or ['a'] for _ in range(200)]})


def test_fix_GThreePGrowth_twoMinersInThreads():
    # the thresholds and the candidate store were module globals, so that a second miner changed those of the first
    from PAMI.partialPeriodicPattern.basic.GThreePGrowth import GThreePGrowth
    db = _randomFrameForGroup5()
    alone, together = _runInterleavedForGroup5([lambda: GThreePGrowth(db, 60, 1, 0.2),
                                                lambda: GThreePGrowth(db, 20, 3, 0.6)])
    assert alone[0] != alone[1]
    assert all(run == alone for run in together)


def test_fix_WFRIMiner_twoMinersInThreads():
    import random
    import pandas as pd
    from PAMI.weightedFrequentRegularPattern.basic.WFRIMiner import WFRIMiner
    db = _randomFrameForGroup5()
    rnd = random.Random(7)
    weights = pd.DataFrame({"items": list('abcdefgh'), "weight": [rnd.random() for _ in range(8)]})
    alone, together = _runInterleavedForGroup5([lambda: WFRIMiner(db, weights, 10, 6),
                                                lambda: WFRIMiner(db, weights, 40, 12)])
    assert alone[0] != alone[1]
    assert all(run == alone for run in together)


def test_fix_WFIM_hashSeedIndependent(tmp_path):
    # items of equal support were ranked in string-hash order (set(tr)), so that the keys, and even the number of
    # candidates, depended on PYTHONHASHSEED
    import os
    import subprocess
    import sys
    script = tmp_path / "run.py"
    (tmp_path / "db.txt").write_text("x1\tx2\tx3\tx4\nx4\tx3\tx2\tx1\nx2\tx1\nx3\tx4\n")
    (tmp_path / "w.txt").write_text("x1\t0.5\nx2\t0.9\nx3\t1.0\nx4\t0.7\n")
    script.write_text(
        "import contextlib, io, sys\n"
        "from PAMI.weightedFrequentPattern.basic.WFIM import WFIM\n"
        "m = WFIM(sys.argv[1], sys.argv[2], 1, 0.6)\n"
        "with contextlib.redirect_stdout(io.StringIO()): m.mine()\n"
        "print(list(m.getPatterns().items()), m.getNumberOfCandidates())\n")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    outputs = set()
    for seed in ("0", "1", "2", "3", "4", "5"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
        outputs.add(subprocess.run([sys.executable, str(script), str(tmp_path / "db.txt"), str(tmp_path / "w.txt")],
                                   env=env, capture_output=True, text=True, check=True).stdout)
    assert len(outputs) == 1


def _fuzzyBruteForGroup5(db, minSup, maxPer=None):
    """Brute force of fuzzy (periodic-)frequent patterns with one region per item (db: list of (ts, {label: degree}));
    None if two regions of an item tie for the largest fuzzy support (the Notes do not say which one is kept)."""
    import itertools
    fs = {}
    for _, t in db:
        for label, v in t.items():
            fs[label] = fs.get(label, 0) + v
    byItem = {}
    for label in fs:
        byItem.setdefault(label.split('.')[0], []).append(label)
    kept = []
    for labels in byItem.values():
        ranked = sorted(labels, key=lambda label: -fs[label])
        if len(ranked) > 1 and abs(fs[ranked[0]] - fs[ranked[1]]) < 1e-12:
            return None
        kept.append(ranked[0])
    last = max(ts for ts, _ in db)
    out = {}
    for k in range(1, len(kept) + 1):
        for X in itertools.combinations(sorted(kept), k):
            occ = [(ts, min(t[x] for x in X)) for ts, t in db if all(x in t for x in X)]
            s = sum(v for _, v in occ)
            if not occ or s < minSup:
                continue
            if maxPer is None:
                out[frozenset(X)] = s
                continue
            tss = [ts for ts, _ in occ]
            per = max([tss[0]] + [b - a for a, b in zip(tss, tss[1:])] + [last - tss[-1]])
            if per <= maxPer:
                out[frozenset(X)] = (s, per)
    return out


def _checkFuzzyForGroup5(tmp_path, periodic, seed):
    import random
    if periodic:
        from PAMI.fuzzyPeriodicFrequentPattern.basic.FPFPMiner import FPFPMiner as Miner
    else:
        from PAMI.fuzzyFrequentPattern.basic.FFIMiner import FFIMiner as Miner
    rnd = random.Random(seed)
    path = tmp_path / "f.txt"
    checked = 0
    while checked < 60:
        db, ts = [], 0
        for _ in range(rnd.choice((1, 3, 5, 8))):
            ts += rnd.randint(1, 3)
            t = {i + '.' + r: rnd.choice((0.25, 0.5, 0.75, 1.0)) for i in 'abcd' if rnd.random() < 0.7
                 for r in 'LM' if rnd.random() < 0.6}
            if t:
                db.append((ts, t))
        if not db:
            continue
        minSup = rnd.choice((0.2, 0.5, 1, 2))      # a float is a proportion of the number of transactions
        maxPer = rnd.choice((2, 3, 5)) if periodic else None
        expected = _fuzzyBruteForGroup5(db, minSup * len(db) if isinstance(minSup, float) else minSup, maxPer)
        if expected is None:
            continue
        checked += 1
        path.write_text(''.join(('%d\t' % ts if periodic else '') + '\t'.join(t) + ':' +
                                '\t'.join(str(v) for v in t.values()) + '\n' for ts, t in db))
        miner = _mineQuietlyForGroup5(Miner(str(path), minSup, maxPer) if periodic else Miner(str(path), minSup))
        got = {}
        for key, value in miner.getPatterns().items():
            labels = key.split('\t') if isinstance(key, str) else key
            got[frozenset(labels)] = tuple(value) if periodic else value
        assert set(got) == set(expected), (db, minSup, maxPer)
        for x in expected:
            if periodic:
                assert abs(got[x][0] - expected[x][0]) < 1e-9 and got[x][1] == expected[x][1]
            else:
                assert abs(got[x] - expected[x]) < 1e-9


def test_fix_FPFPMiner_restingMaximum(tmp_path):
    # the resting value of a fuzzy item is the largest degree of the fuzzy items after it (FFI-Miner), not its own
    # degree plus theirs; in the running example the resting values of b.M sum to 3.4 (formerly 7.2)
    import pandas as pd
    from PAMI.fuzzyPeriodicFrequentPattern.basic.FPFPMiner import FPFPMiner
    db = pd.DataFrame({"TS": [1, 2, 3, 5, 6],
                       "Transactions": [["a.L", "a.M", "b.M", "b.H", "c.L"], ["a.L", "a.M", "b.M", "b.H", "c.L", "c.M"],
                                        ["a.L", "a.M", "c.L", "c.M"], ["b.M", "b.H", "c.L"],
                                        ["a.L", "a.M", "b.M", "c.L", "c.M"]],
                       "fuzzyValues": [[0.8, 0.2, 0.6, 0.4, 1.0], [0.6, 0.4, 0.2, 0.8, 0.4, 0.6], [0.8, 0.2, 0.6, 0.4],
                                       [0.4, 0.6, 1.0], [0.4, 0.6, 1.0, 0.8, 0.2]]})
    seen = {}
    original = FPFPMiner._FPFPMining

    def spy(self, prefix, prefixLen, lists):
        for fuzzyList in lists:
            seen[tuple(prefix[:prefixLen]) + (fuzzyList.item,)] = fuzzyList.sumRUtil
        return original(self, prefix, prefixLen, lists)
    FPFPMiner._FPFPMining = spy
    try:
        miner = FPFPMiner(db, minSup=1, maxPer=3)
        miner.mine()
    finally:
        FPFPMiner._FPFPMining = original
    assert abs(seen[('b.M',)] - 3.4) < 1e-9 and seen[('c.L',)] == 0
    assert miner.getNumberOfCandidates() == 6 and len(miner.getPatterns()) == 5
    _checkFuzzyForGroup5(tmp_path, True, 5)


def test_fix_FFIMiner_remainingMaximum(tmp_path):
    # pruning by the remaining maximal degree: a.L (2.0) precedes b.L (1.4), whose degrees after a.L sum to
    # 0.2 + 0.2 < minSup, so that {a.L} is not extended and {a.L, b.L} is no longer a candidate
    from PAMI.fuzzyFrequentPattern.basic.FFIMiner import FFIMiner
    path = tmp_path / "f.txt"
    path.write_text("a.L\tb.L:1.0\t0.2\na.L\tb.L:1.0\t0.2\nb.L:1.0\n")
    miner = _mineQuietlyForGroup5(FFIMiner(str(path), 1))
    assert {k: round(v, 9) for k, v in miner.getPatterns().items()} == {('a.L',): 2.0, ('b.L',): 1.4}
    assert miner.getNumberOfCandidates() == 2
    _checkFuzzyForGroup5(tmp_path, False, 6)


def _geoPeriodicBruteForGroup5(db, neighbours, minSup, maxPer):
    import itertools
    last = max(ts for ts, _ in db)
    items = sorted({i for _, t in db for i in t})

    def mutual(a, b):
        return b in neighbours.get(a, ()) and a in neighbours.get(b, ())
    out = {}
    for k in range(1, len(items) + 1):
        for X in itertools.combinations(items, k):
            if any(not mutual(a, b) for a, b in itertools.combinations(X, 2)):
                continue
            ts = sorted(t0 for t0, t in db if set(X) <= set(t))
            if not ts or len(ts) < minSup:
                continue
            per = max([ts[0]] + [b - a for a, b in zip(ts, ts[1:])] + [last - ts[-1]])
            if per <= maxPer:
                out[frozenset(X)] = [len(ts), per]
    return out


def test_fix_GPFPMiner_maxPerPrunes(tmp_path):
    import random
    from PAMI.geoReferencedPeriodicFrequentPattern.basic.GPFPMiner import GPFPMiner
    A, B, C, F, D = "Point(0 0)", "Point(0 1)", "Point(1 0)", "Point(2 0)", "Point(5 5)"
    transactions = [[A, B, C, F], [A, B, C], [A, B, F], [A, C, F, D], [B, C, D], [A, F, D], [A, B, C]]
    neighbours = {A: [B, C], B: [A, C], C: [A, B, F], F: [C], D: []}
    db, nb = tmp_path / "db.txt", tmp_path / "nb.txt"
    db.write_text(''.join('\t'.join([str(ts)] + items) + '\n' for ts, items in enumerate(transactions, 1)))
    nb.write_text(''.join('\t'.join([k] + v) + '\n' for k, v in neighbours.items()))
    miner = _mineQuietlyForGroup5(GPFPMiner(str(db), str(nb), 3, 3))
    # {Point(0 0), Point(0 1)} has the periodicity 4 and is no longer joined with Point(1 0): 9 candidates, not 10
    assert miner.getNumberOfCandidates() == 9 and len(miner.getPatterns()) == 6
    rnd = random.Random(8)
    for _ in range(60):
        names = ['p%d' % i for i in range(rnd.randint(1, 5))]
        neighbours = {x: [y for y in names if y != x and rnd.random() < 0.75] for x in names}
        ts, rows = 0, []
        for _ in range(rnd.choice((1, 4, 8, 12))):
            ts += rnd.randint(1, 3)
            row = [x for x in names if rnd.random() < 0.6]
            if row:
                rows.append((ts, row))
        rows = rows or [(1, names[:1])]
        order = rows[:]
        rnd.shuffle(order)        # the lines need not be sorted by timestamp
        db.write_text(''.join('\t'.join([str(t0)] + r) + '\n' for t0, r in order))
        nb.write_text(''.join('\t'.join([x] + neighbours[x]) + '\n' for x in names))
        minSup, maxPer = rnd.choice((1, 2, 3)), rnd.choice((1, 2, 3, 5))
        got = {frozenset(k): list(v) for k, v in
               _mineQuietlyForGroup5(GPFPMiner(str(db), str(nb), minSup, maxPer)).getPatterns().items()}
        assert got == _geoPeriodicBruteForGroup5(rows, neighbours, minSup, maxPer), (order, neighbours, minSup, maxPer)


def test_fix_FGPFPMiner_transactionsShareTimestamp(tmp_path):
    # the fuzzy lists were keyed by timestamp: with two transactions at timestamp 2, the join found the element of the
    # other transaction (and the lists had to be sorted); they are now keyed by the number of the transaction
    import itertools
    import random
    from PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner import FGPFPMiner
    db, nb = tmp_path / "f.txt", tmp_path / "n.txt"
    nb.write_text("a\tb\nb\ta\n")
    db.write_text("2\ta.L:1.0\n2\tb.L:1.0\n1\ta.L\tb.L:1.0\t1.0\n")
    got = {frozenset(k.split('\t')): float(v) for k, v in
           _mineQuietlyForGroup5(FGPFPMiner(str(db), str(nb), 1, 2)).getPatterns().items()}
    assert got == {frozenset(['a.L']): 2.0, frozenset(['b.L']): 2.0, frozenset(['a.L', 'b.L']): 1.0}
    rnd = random.Random(21)
    checked = 0
    while checked < 60:
        items = 'abcd'[:rnd.randint(1, 4)]
        neighbours = {i: set() for i in items}
        for a, b in itertools.combinations(items, 2):
            if rnd.random() < 0.7:
                neighbours[a].add(b)
                neighbours[b].add(a)
        rows, ts = [], 0
        for _ in range(rnd.choice((1, 3, 5, 8))):
            ts += rnd.choice((0, 1, 2)) if rows else rnd.randint(1, 3)
            t = {i + '.' + r: rnd.choice((0.25, 0.5, 0.75, 1.0)) for i in items if rnd.random() < 0.7
                 for r in 'LM' if rnd.random() < 0.6}
            if t:
                rows.append((ts, t))
        if not rows:
            continue
        minSup, maxPer = rnd.choice((1, 2)), rnd.choice((1, 2, 3, 5))
        allPatterns = _fuzzyBruteForGroup5(rows, minSup, maxPer)
        if allPatterns is None:
            continue
        expected = {x: v[0] for x, v in allPatterns.items()
                    if all(b.split('.')[0] in neighbours[a.split('.')[0]] for a, b in itertools.combinations(x, 2))}
        checked += 1
        rnd.shuffle(rows)
        db.write_text(''.join('%d\t' % t0 + '\t'.join(t) + ':' + '\t'.join(str(v) for v in t.values()) + '\n'
                              for t0, t in rows))
        nb.write_text(''.join('\t'.join([i] + sorted(v)) + '\n' for i, v in neighbours.items()))
        got = {frozenset(k.split('\t')): float(v) for k, v in
               _mineQuietlyForGroup5(FGPFPMiner(str(db), str(nb), minSup, maxPer)).getPatterns().items()}
        assert set(got) == set(expected) and all(abs(got[x] - expected[x]) < 1e-9 for x in expected), rows


def test_fix_Max3PGrowth_twoMinersInThreads():
    # the thresholds, the item names and the candidate store were module globals, so that a second miner changed
    # those of the first; they are now read from the miner that builds the tree
    from PAMI.partialPeriodicPattern.maximal.Max3PGrowth import Max3PGrowth
    db = _randomFrameForGroup5()
    alone, together = _runInterleavedForGroup5([lambda: Max3PGrowth(db, 60, 1), lambda: Max3PGrowth(db, 20, 3)])
    assert alone[0] != alone[1]
    assert all(run == alone for run in together)


def _stPartialPeriodicBruteForGroup5(rows, neighbours, minPS, maxIAT):
    import itertools
    items = sorted({i for _, t in rows for i in t})
    out = {}
    for k in range(1, len(items) + 1):
        for X in itertools.combinations(items, k):
            if any(b not in neighbours[a] or a not in neighbours[b] for a, b in itertools.combinations(X, 2)):
                continue
            ts = sorted(t0 for t0, t in rows if set(X) <= set(t))     # one timestamp per transaction
            ps = sum(b - a <= maxIAT for a, b in zip(ts, ts[1:]))
            if ts and ps >= minPS:
                out[frozenset(X)] = ps
    return out


def test_fix_STEclat_sharedTimestamps(tmp_path):
    # the items counted the inter-arrival time 0 between two transactions of one timestamp, whereas the joins
    # intersected sets of timestamps and lost it; and with minPS = 0 the joins that occur nowhere were reported
    import itertools
    import random
    from PAMI.georeferencedPartialPeriodicPattern.basic.STEclat import STEclat
    db, nb = tmp_path / "d.txt", tmp_path / "n.txt"
    nb.write_text("b\tc\nc\tb\n")
    db.write_text("2\tb\tc\n2\tb\tc\n3\tb\tc\n")
    got = {frozenset(k): v for k, v in _mineQuietlyForGroup5(STEclat(str(db), str(nb), 1, 1)).getPatterns().items()}
    assert got == {frozenset('b'): 2, frozenset('c'): 2, frozenset('bc'): 2}
    from PAMI import InvalidThresholdError
    with pytest.raises(InvalidThresholdError, match="minPS"):                 # 0 is rejected since #683
        STEclat(str(db), str(nb), 0, 1)
    rnd = random.Random(31)
    for _ in range(80):
        items = 'abcde'[:rnd.randint(1, 5)]
        neighbours = {i: set() for i in items}
        for a, b in itertools.combinations(items, 2):
            r = rnd.random()
            if r < 0.6:
                neighbours[a].add(b)
                neighbours[b].add(a)
            elif r < 0.7:
                neighbours[a].add(b)          # one-sided: not neighbours under the mutual rule
        rows, ts = [], 0
        for i in range(rnd.randint(1, 10)):
            if i == 0 or rnd.random() > 0.3:
                ts += rnd.randint(1, 3)
            rows.append((ts, rnd.sample(items, rnd.randint(1, len(items)))))
        rnd.shuffle(rows)                     # the lines need not be sorted by timestamp
        minPS, maxIAT = rnd.randint(1, 3), rnd.randint(1, 3)   # greater than 0 since #683
        db.write_text(''.join('\t'.join([str(t0)] + t) + '\n' for t0, t in rows))
        nb.write_text(''.join('\t'.join([i] + sorted(v)) + '\n' for i, v in neighbours.items()))
        got = {frozenset(k): v for k, v in
               _mineQuietlyForGroup5(STEclat(str(db), str(nb), minPS, maxIAT)).getPatterns().items()}
        assert got == _stPartialPeriodicBruteForGroup5(rows, neighbours, minPS, maxIAT), (rows, neighbours, minPS)


def test_fix_GTCP_zeroMinGTC(tmp_path):
    # with minGTC = 0 a graph that contains no frequent subgraph entered the joins, and its overlap ratio 0 / 0
    # raised ZeroDivisionError; the constructor now rejects minGTC = 0, as the constraint (0, 1] states, and such a
    # graph, whose coverage 0 is below every positive minGTC, takes part in no pattern
    import pytest
    pytest.importorskip("bitarray")
    from PAMI import InvalidThresholdError
    from PAMI.graphTransactionalCoveragePattern.basic.GTCP import GTCP
    path = tmp_path / "g.txt"
    graphs = [(1, 2, 1), (1, 2, 1), (3, 3, 2), (3, 3, 2), (4, 4, 2)]
    path.write_text(''.join("t # %d\nv 0 %d\nv 1 %d\ne 0 1 %d\n" % ((g,) + graph) for g, graph in enumerate(graphs)))
    with pytest.raises(InvalidThresholdError, match=r"minGTC is a ratio and must lie in the range \(0, 1\]"):
        GTCP(str(path), 0.4, 0.0, 1.0, 0.5)
    for maxOR in (0.5, 1.0):                    # with maxOR = 1 as well, the graph 4 ends no pattern
        miner = _mineQuietlyForGroup5(GTCP(str(path), 0.4, 0.1, 1.0, maxOR))
        covered = {tuple(pattern): coverage for pattern, coverage in miner.getPatterns()}
        assert len(miner._sf) == 2 and miner.Coverage(4) == 0.0
        assert covered == {(0, 2): 1.0, (0, 3): 1.0, (1, 2): 1.0, (1, 3): 1.0}


def test_fix_GPFPMiner_transactionsShareTimestamp(tmp_path):
    # the joins intersected sets of timestamps, so that two transactions of one timestamp counted once for a
    # pattern but twice for its items; the lists now hold the numbers of the transactions
    import random
    from PAMI.geoReferencedPeriodicFrequentPattern.basic.GPFPMiner import GPFPMiner
    db, nb = tmp_path / "db.txt", tmp_path / "nb.txt"
    nb.write_text("a\tb\nb\ta\n")
    db.write_text("2\ta\tb\n2\ta\tb\n1\ta\tb\n")
    got = {frozenset(k): list(v) for k, v in
           _mineQuietlyForGroup5(GPFPMiner(str(db), str(nb), 3, 1)).getPatterns().items()}
    assert got == {frozenset('a'): [3, 1], frozenset('b'): [3, 1], frozenset('ab'): [3, 1]}
    rnd = random.Random(9)
    for _ in range(60):
        names = ['p%d' % i for i in range(rnd.randint(1, 5))]
        neighbours = {x: [y for y in names if y != x and rnd.random() < 0.75] for x in names}
        ts, rows = 0, []
        for _ in range(rnd.choice((1, 4, 8, 12))):
            if not rows or rnd.random() > 0.3:
                ts += rnd.randint(1, 3)
            row = [x for x in names if rnd.random() < 0.6]
            if row:
                rows.append((ts, row))
        rows = rows or [(1, names[:1])]
        order = rows[:]
        rnd.shuffle(order)
        db.write_text(''.join('\t'.join([str(t0)] + r) + '\n' for t0, r in order))
        nb.write_text(''.join('\t'.join([x] + neighbours[x]) + '\n' for x in names))
        minSup, maxPer = rnd.choice((1, 2, 3)), rnd.choice((1, 2, 3, 5))
        got = {frozenset(k): list(v) for k, v in
               _mineQuietlyForGroup5(GPFPMiner(str(db), str(nb), minSup, maxPer)).getPatterns().items()}
        assert got == _geoPeriodicBruteForGroup5(rows, neighbours, minSup, maxPer), (order, neighbours, minSup, maxPer)


def test_fix_FPFPMiner_transactionsShareTimestamp(tmp_path):
    # the fuzzy lists were keyed by timestamp and searched by binary search: two transactions of one timestamp, or
    # lines out of timestamp order, gave wrong joins; the elements are now keyed by the number of the transaction
    import random
    from PAMI.fuzzyPeriodicFrequentPattern.basic.FPFPMiner import FPFPMiner
    path = tmp_path / "f.txt"
    path.write_text("2\ta.L:1.0\n2\tb.L:1.0\n1\ta.L\tb.L:1.0\t1.0\n")
    got = {frozenset(k.split('\t')): tuple(v) for k, v in
           _mineQuietlyForGroup5(FPFPMiner(str(path), 1, 2)).getPatterns().items()}
    assert got == {frozenset(['a.L']): (2.0, 1), frozenset(['b.L']): (2.0, 1), frozenset(['a.L', 'b.L']): (1.0, 1)}
    rnd = random.Random(12)
    checked = 0
    while checked < 60:
        db, ts = [], 0
        for _ in range(rnd.choice((1, 3, 5, 8))):
            if not db or rnd.random() > 0.3:
                ts += rnd.randint(1, 3)
            t = {i + '.' + r: rnd.choice((0.25, 0.5, 0.75, 1.0)) for i in 'abcd' if rnd.random() < 0.7
                 for r in 'LM' if rnd.random() < 0.6}
            if t:
                db.append((ts, t))
        if not db:
            continue
        minSup, maxPer = rnd.choice((0.5, 1, 2)), rnd.choice((1, 2, 3, 5))
        # a float minSup is a proportion of the number of transactions
        expected = _fuzzyBruteForGroup5(db, minSup * len(db) if isinstance(minSup, float) else minSup, maxPer)
        if expected is None:
            continue
        checked += 1
        lines = db[:]
        rnd.shuffle(lines)
        path.write_text(''.join('%d\t' % t0 + '\t'.join(t) + ':' + '\t'.join(str(v) for v in t.values()) + '\n'
                                for t0, t in lines))
        got = {frozenset(k.split('\t')): tuple(v) for k, v in
               _mineQuietlyForGroup5(FPFPMiner(str(path), minSup, maxPer)).getPatterns().items()}
        assert set(got) == set(expected), (db, minSup, maxPer)
        assert all(abs(got[x][0] - expected[x][0]) < 1e-9 and got[x][1] == expected[x][1] for x in expected)


# ---------------------------------------------------------------------------------------------------------------
# Muse (uncertain graph mining): rewritten to the published MUSE algorithm (Zou et al., IEEE TKDE 2010; CIKM 2009)

def _museMine(tmp_path, text, minsup, **kwargs):
    from PAMI.uncertainGraphMining.muse.muse import Muse
    path = tmp_path / "u.txt"
    path.write_text(text)
    miner = Muse(str(path), keepCandidates=True)
    miner.mine(minsup, **kwargs)
    return miner


def _museBruteForce(text):
    """Expected supports of all connected labelled patterns by possible worlds (exact fractions)."""
    import itertools
    from fractions import Fraction
    graphs = []
    for line in text.splitlines():
        it = line.split()
        if it and it[0] == 't':
            graphs.append(({}, []))
        elif it and it[0] == 'v':
            graphs[-1][0][int(it[1])] = int(it[2])
        elif it and it[0] == 'e':
            graphs[-1][1].append((int(it[1]), int(it[2]), int(it[3]), Fraction(it[4])))

    def canon(labels, edges):
        vs = sorted(labels)
        forms = []
        for perm in itertools.permutations(range(len(vs))):
            pos = dict(zip(vs, perm))
            lab = [labels[v] for v in sorted(vs, key=pos.get)]
            forms.append((tuple(lab), tuple(sorted((min(pos[u], pos[v]), max(pos[u], pos[v]), el)
                                                   for u, v, el in edges))))
        return min(forms)

    def connected(es):
        vs = {x for u, v, _ in es for x in (u, v)}
        seen, todo = {es[0][0]}, [es[0][0]]
        while todo:
            x = todo.pop()
            for u, v, _ in es:
                for a, b in ((u, v), (v, u)):
                    if a == x and b not in seen:
                        seen.add(b)
                        todo.append(b)
        return seen == vs

    total = {}
    for labels, edges in graphs:
        m = len(edges)
        forms = {}
        for mask in range(1, 1 << m):
            es = [edges[k][:3] for k in range(m) if mask >> k & 1]
            if connected(es):
                forms[mask] = canon({x: labels[x] for u, v, _ in es for x in (u, v)}, es)
        for world in range(1 << m):
            pr = Fraction(1)
            for k in range(m):
                pr *= edges[k][3] if world >> k & 1 else 1 - edges[k][3]
            if pr:
                for form in {f for mask, f in forms.items() if mask & world == mask}:
                    total[form] = total.get(form, 0) + pr
    return {form: p / len(graphs) for form, p in total.items()}, canon


def _museCanonical(canon, key):
    labels = {}
    for v1, v2, l1, l2, _ in key:
        labels[v1], labels[v2] = l1, l2
    return canon(labels, [(v1, v2, el) for v1, v2, _, _, el in key])


def test_fix_Muse_labelledPatterns(tmp_path):
    # The minimal failing case: the old code ignored labels and never grew a pattern beyond one edge, so the 2-2 edge
    # and the path 2-1-1 were missing. Brute force over the 8 possible worlds: 1-1 1.0, 1-2 0.5, 2-2 0.5, 2-1-1 0.5,
    # and the paths 1-2-2 and 1-1-2-2 0.25 each (below minsup = 0.5).
    text = "t # 0\nv 0 1\nv 1 2\nv 2 2\nv 3 1\ne 0 1 0 0.5\ne 1 2 0 0.5\ne 0 3 0 1.0\n"
    expected = {((0, 1, 1, 1, 0),): 1.0, ((0, 1, 1, 2, 0),): 0.5, ((0, 1, 2, 2, 0),): 0.5,
                ((0, 1, 1, 1, 0), (1, 2, 1, 2, 0)): 0.5}
    for mode in ('exact', 'auto'):
        miner = _museMine(tmp_path, text, 0.5, mode=mode)
        assert miner.getPatterns() == expected and miner._f == set(expected), mode


def test_fix_Muse_expectedSupport(tmp_path):
    # The expected support averages over all graphs (0.9 / 2 = 0.45), and the occurrence probability of a pattern
    # with several overlapping embeddings is the probability of the DNF formula over them, not a product or a sum:
    # in the triangle with three edges of probability 0.5 the edge occurs with 1 - 0.5^3 = 0.875 and the path of two
    # edges with Pr(at least two edges) = 0.5 (brute force over the 8 worlds).
    two = "t # 0\nv 0 1\nv 1 2\ne 0 1 0 0.9\nt # 1\nv 0 1\nv 1 2\n"
    assert _museMine(tmp_path, two, 0.45, mode='exact').getPatterns() == {((0, 1, 1, 2, 0),): 0.45}
    assert _museMine(tmp_path, two, 0.46, mode='exact').getPatterns() == {}
    triangle = "t # 0\nv 0 1\nv 1 1\nv 2 1\ne 0 1 0 0.5\ne 1 2 0 0.5\ne 0 2 0 0.5\n"
    got = _museMine(tmp_path, triangle, 0.1, mode='exact').getPatterns()
    expected = {((0, 1, 1, 1, 0),): 0.875, ((0, 1, 1, 1, 0), (1, 2, 1, 1, 0)): 0.5,
                ((0, 1, 1, 1, 0), (1, 2, 1, 1, 0), (2, 0, 1, 1, 0)): 0.125}
    assert set(got) == set(expected) and all(abs(got[k] - expected[k]) < 1e-12 for k in expected)


def test_fix_Muse_randomBruteForce(tmp_path):
    # exact mode against possible worlds on random tiny databases: same patterns, same expected supports
    import random
    from fractions import Fraction
    rnd = random.Random(2026)
    for _ in range(40):
        lines = []
        for gid in range(rnd.randint(1, 3)):
            lines.append(f"t # {gid}")
            nv = rnd.randint(1, 4)
            lines += [f"v {v} {rnd.choice([1, 2])}" for v in range(nv)]
            pairs = [(a, b) for a in range(nv) for b in range(a + 1, nv)]
            rnd.shuffle(pairs)
            lines += [f"e {a} {b} {rnd.choice([0, 1])} {rnd.choice(['0.25', '0.5', '0.75', '1.0'])}"
                      for a, b in pairs[:rnd.randint(0, 5)]]
        text = "\n".join(lines) + "\n"
        minsup = rnd.choice(['0', '0.25', '0.5'])
        esup, canon = _museBruteForce(text)
        expected = {f: float(p) for f, p in esup.items() if p >= Fraction(minsup)}
        miner = _museMine(tmp_path, text, float(minsup), mode='exact')
        got = {_museCanonical(canon, k): v for k, v in miner.getPatterns().items()}
        assert len(got) == len(miner.getPatterns()), text
        assert set(got) == set(expected) and all(abs(got[f] - expected[f]) < 1e-9 for f in expected), text
        assert len(miner.getCandidatePatterns()) == miner.getNumberOfCandidates()


def test_fix_Muse_approximateGuarantee(tmp_path):
    # mode='approximate' uses the Karp-Luby estimator for every graph; with a seed the result is reproducible, every
    # pattern with esup >= minsup is reported and none with esup < (1 - epsilon) minsup
    text = ("t # 0\nv 0 1\nv 1 2\nv 2 2\nv 3 1\ne 0 1 0 0.5\ne 1 2 0 0.5\ne 0 3 0 1.0\n"
            "t # 1\nv 0 1\nv 1 2\nv 2 2\ne 0 1 0 0.8\ne 0 2 0 0.6\n")
    esup, canon = _museBruteForce(text)
    first = _museMine(tmp_path, text, 0.25, epsilon=0.2, delta=0.1, mode='approximate', seed=3)
    second = _museMine(tmp_path, text, 0.25, epsilon=0.2, delta=0.1, mode='approximate', seed=3)
    assert first.getPatterns() == second.getPatterns() and first._approximateComputations > 0
    got = {_museCanonical(canon, k) for k in first.getPatterns()}
    assert {f for f, p in esup.items() if p >= 0.25} <= got
    assert all(esup[f] >= 0.8 * 0.25 for f in got)
    for key, (lower, upper) in first.getSupportIntervals().items():
        assert lower <= esup[_museCanonical(canon, key)] <= upper and upper - lower <= 0.2 * 0.25 + 1e-12


def test_fix_Muse_candidates(tmp_path):
    # running example of the docstring: 3 one-edge patterns, the path 2-1-1 and its extension, and two extensions
    # of 1-2 are examined (7 candidates); 2-1-2 (esup 0.24) lies in [0.225, 0.25) and is rejected
    text = ("t # 0\nv 0 1\nv 1 2\nv 2 2\nv 3 1\ne 0 1 0 0.5\ne 1 2 0 0.5\ne 0 3 0 1.0\n"
            "t # 1\nv 0 1\nv 1 2\nv 2 2\ne 0 1 0 0.8\ne 0 2 0 0.6\n")
    miner = _museMine(tmp_path, text, 0.25, epsilon=0.1, delta=0.1)
    assert miner.getNumberOfCandidates() == 7 == len(miner.getCandidatePatterns())
    assert len(miner._f) == 4 and miner._exactComputations == 8


# ---------------------------------------------------------------------------------------------------------------
# GPU miners of temporal databases: one bit per transaction (repeated timestamps). The CUDA C source of every
# kernel is compiled with g++ through tests/_cudaShim.py and run on the CPU, one call per thread of the launch grid.

_TIMESTAMP_GPU_MINERS = {
    "cuGPFMiner": ("PAMI.periodicFrequentPattern.cuda.cuGPFMiner", "pf"),
    "gPFMinerBit": ("PAMI.periodicFrequentPattern.cuda.gPFMinerBit", "pf"),
    "cuGPPMiner_pp": ("PAMI.partialPeriodicPattern.cuda.cuGPPMiner", "pp"),
    "gPPMiner": ("PAMI.partialPeriodicPattern.cuda.gPPMiner", "pp"),
    "cpucuGPPMiner": ("PAMI.partialPeriodicPattern.cuda.cpucuGPPMiner", "pp"),
    "gdscuGPPMiner": ("PAMI.partialPeriodicPattern.cuda.gdscuGPPMiner", "pp"),
    "cuGPPMiner_ppf": ("PAMI.partialPeriodicFrequentPattern.cuda.cuGPPMiner", "ppf"),
}


def _shimForTimestampFixes(monkeypatch, key):
    """Import the miner ``key`` with CuPy and PyCUDA replaced by stand-ins that run the real kernel source."""
    import importlib
    import os
    import shutil
    import sys
    import types
    if shutil.which("g++") is None:
        pytest.skip("g++ is needed to run the CUDA kernels on the CPU")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import _cudaShim
    finally:
        sys.path.pop(0)
    monkeypatch.setitem(sys.modules, "cupy", _cudaShim.fakeCupy())
    monkeypatch.setitem(sys.modules, "cudf", types.ModuleType("cudf"))
    for k, v in _cudaShim.fakePycuda().items():
        monkeypatch.setitem(sys.modules, k, v)
    for cached in [m for m in sys.modules if m.startswith("PAMI.") and ".cuda" in m]:
        monkeypatch.delitem(sys.modules, cached)
    module, family = _TIMESTAMP_GPU_MINERS[key]
    return getattr(importlib.import_module(module), module.rsplit(".", 1)[1]), family


def _bruteForTimestampFixes(db, family, a, b, c=None):
    """The patterns by definition, counting transactions (with repeated timestamps) as the CPU miners do."""
    import itertools
    items = sorted({i for _, t in db for i in t})
    maxTS = max(t for t, _ in db)
    out = {}
    for r in range(1, len(items) + 1):
        for X in itertools.combinations(items, r):
            ts = sorted(t for t, its in db if set(X) <= set(its))
            if not ts:
                continue
            if family == "pf":
                per = max(y - x for x, y in zip([0] + ts, ts + [maxTS]))
                if len(ts) >= a and per <= b:
                    out[frozenset(X)] = (len(ts), per)
            elif family == "pp":
                ps = sum(1 for x, y in zip(ts, ts[1:]) if y - x <= b)
                if ps >= a:
                    out[frozenset(X)] = (ps,)
            elif len(ts) >= a:
                ip = sum(1 for x, y in zip([0] + ts, ts + [maxTS]) if y - x <= b)
                if ip / (len(ts) + 1) >= c:
                    out[frozenset(X)] = (len(ts), ip / (len(ts) + 1))
    return out


def _runForTimestampFixes(cls, family, db, a, b, c, tmp_path, frame=False):
    import numpy as np
    import pandas as pd
    path = tmp_path / "temporal.txt"
    path.write_text("".join("\t".join([str(t)] + list(its)) + "\n" for t, its in db))
    if frame and cls.__name__ not in ("gPFMinerBit", "gPPMiner"):
        src = pd.DataFrame({"TS": [t for t, _ in db], "Transactions": [list(its) for _, its in db]})
    else:
        src = str(path)
    miner = _quietForGpuFixes(cls(src, a, b, c) if family == "ppf" else cls(src, a, b))
    got = {}
    for k, v in miner.getPatterns().items():
        k = frozenset(x for x in k.split("\t") if x) if isinstance(k, str) else frozenset(k)
        v = list(v) if isinstance(v, (list, tuple)) or np.ndim(v) > 0 else [v]
        got[k] = tuple(float(x) for x in v)
    return got


def _sameForTimestampFixes(got, ref):
    return set(got) == set(ref) and all(
        len(got[k]) == len(ref[k]) and all(abs(x - y) < 1e-9 for x, y in zip(got[k], ref[k])) for k in got)


@pytest.mark.parametrize("key", sorted(_TIMESTAMP_GPU_MINERS))
def test_fix_GPUTemporalMiners_repeatedTimestamps(monkeypatch, tmp_path, key):
    """Two items in different transactions with one timestamp do not co-occur, and two transactions with one
    timestamp count twice (period 0), in every GPU miner of temporal databases."""
    cls, family = _shimForTimestampFixes(monkeypatch, key)
    # a and b never share a transaction, although both occur at the timestamps 2 and 3
    db = [(2, ["a"]), (2, ["b"]), (3, ["a"]), (3, ["b"]), (4, ["a", "b"]), (4, ["a", "b"])]
    a, b, c = {"pf": (2, 2, None), "pp": (1, 1, None), "ppf": (2, 2, 0.5)}[family]
    got = _runForTimestampFixes(cls, family, db, a, b, c, tmp_path)
    assert got == _bruteForTimestampFixes(db, family, a, b, c)
    # {a, b} occurs only in the two transactions of timestamp 4
    pair = got.get(frozenset("ab"))
    if family == "pf":
        assert pair == (2.0, 4.0) or pair is None
    elif family == "pp":
        assert pair == (1.0,)          # one inter-arrival time of 0
    else:
        assert pair == (2.0, 2 / 3)    # periods 4, 0 and 0


@pytest.mark.parametrize("key", sorted(_TIMESTAMP_GPU_MINERS))
def test_fix_GPUTemporalMiners_randomDatabases(monkeypatch, tmp_path, key):
    """Random databases with repeated, unsorted and distinct timestamps: the result equals the definition."""
    import random
    cls, family = _shimForTimestampFixes(monkeypatch, key)
    rng = random.Random(key)
    for trial in range(40):
        items = ["i%d" % x for x in range(rng.randint(1, 5))]
        ts, cur = [], rng.choice([0, 1, 30])
        for _ in range(rng.randint(1, 12)):
            cur += rng.choice([0, 0, 1, 2, 3])
            ts.append(cur)
        db = [(t, rng.sample(items, rng.randint(1, len(items)))) for t in ts]
        if trial % 3 == 0:
            rng.shuffle(db)
        # thresholds are greater than 0 since #683
        a, b = rng.choice([1, 2, 3]), rng.choice([1, 2, 5])
        c = rng.choice([1e-9, 0.5, 0.75, 1.0]) if family == "ppf" else None
        got = _runForTimestampFixes(cls, family, db, a, b, c, tmp_path, frame=trial % 2 == 1)
        assert _sameForTimestampFixes(got, _bruteForTimestampFixes(db, family, a, b, c)), (db, a, b, c)


@pytest.mark.parametrize("key", ["cpucuGPPMiner", "gdscuGPPMiner"])
def test_fix_parquetGPPMiners_bitVectorFormatUnchanged(monkeypatch, tmp_path, key):
    """The original input of cpucuGPPMiner and gdscuGPPMiner, a parquet file of bit vectors indexed by timestamp,
    still gives the periodic supports of the definition, keyed by row number."""
    import sys
    import numpy as np
    import pandas as pd
    pytest.importorskip("pyarrow")
    cls, family = _shimForTimestampFixes(monkeypatch, key)
    db = [(1, ["bread", "milk"]), (2, ["bread", "butter", "milk"]), (3, ["bread", "butter"]),
          (4, ["bread", "milk", "jam"]), (6, ["bread", "butter", "milk"])]
    names = ["bread", "milk", "butter", "jam"]
    rows = [[sum(1 << (31 - t) for t, its in db if n in its)] for n in names]
    path = tmp_path / "bits.parquet"
    pd.DataFrame(rows, columns=["w0"]).astype("int64").to_parquet(path)
    if key == "gdscuGPPMiner":
        sys.modules["cudf"].read_parquet = lambda p: _ParquetFrameForTimestampFixes(pd.read_parquet(p))
    miner = _quietForGpuFixes(cls(str(path), 2, 2))
    got = {frozenset(names[int(i)] for i in k.split("\t")): int(v) for k, v in miner.getPatterns().items()}
    assert got == {k: int(v[0]) for k, v in _bruteForTimestampFixes(db, "pp", 2, 2).items()}
    assert miner.getNumberOfCandidates() == 5


class _ParquetFrameForTimestampFixes:
    def __init__(self, df):
        self.df, self.index, self.columns = df, df.index, df.columns

    def to_cupy(self):
        import numpy as np
        return np.asarray(self.df.to_numpy())


def _aprioriCountForTimestampFixes(db, family, a, b, c=None):
    """The number of candidates of a level-wise search with the join and prune steps of Apriori: every item, and
    every set of k + 1 items whose subsets with k items are all patterns of level k. The level of a family holds
    the patterns that are extended: periodic-frequent (pf), partial periodic (pp), or frequent (ppf)."""
    items = sorted({i for _, t in db for i in t})
    if family == "ppf":
        def kept(X):
            return sum(1 for _, its in db if set(X) <= set(its)) >= a
    else:
        patterns = _bruteForTimestampFixes(db, family, a, b, c)

        def kept(X):
            return frozenset(X) in patterns
    count = len(items)
    level = {(i,) for i in items if kept((i,))}
    while level:
        k = len(next(iter(level)))
        candidates = {tuple(sorted(set(x) | set(y))) for x in level for y in level if x[:-1] == y[:-1] and x < y}
        candidates = {u for u in candidates if all(u[:m] + u[m + 1:] in level for m in range(k + 1))}
        count += len(candidates)
        level = {u for u in candidates if kept(u)}
    return count


@pytest.mark.parametrize("key", sorted(_TIMESTAMP_GPU_MINERS))
def test_fix_GPUTemporalMiners_pruneStep(monkeypatch, tmp_path, key):
    """The prune step of Apriori: a union with a subset that is not a pattern of the level is not counted, and the
    patterns are unchanged."""
    import random
    cls, family = _shimForTimestampFixes(monkeypatch, key)
    # {b, c} fails, so that {a, b, c}, the join of {a, b} and {a, c}, is pruned
    db = [(1, ["a", "b"]), (2, ["a", "c"]), (3, ["a", "b"]), (4, ["a", "c"]), (5, ["a", "b", "c"]), (6, ["a", "b"]),
          (7, ["a", "c"]), (8, ["b"]), (9, ["c"])]
    a, b, c = {"pf": (3, 3, None), "pp": (2, 2, None), "ppf": (3, 3, 1e-9)}[family]
    path = tmp_path / "prune.txt"
    path.write_text("".join("\t".join([str(t)] + its) + "\n" for t, its in db))
    miner = _quietForGpuFixes(cls(str(path), a, b, c) if family == "ppf" else cls(str(path), a, b))
    assert miner.getNumberOfCandidates() == 3 + 3 == _aprioriCountForTimestampFixes(db, family, a, b, c)
    rng = random.Random("prune" + key)
    for trial in range(30):
        items = ["i%d" % x for x in range(rng.randint(1, 5))]
        ts, cur = [], 1
        for _ in range(rng.randint(1, 12)):
            cur += rng.choice([0, 1, 1, 2])
            ts.append(cur)
        db = [(t, rng.sample(items, rng.randint(1, len(items)))) for t in ts]
        a, b = rng.choice([1, 2, 3]), rng.choice([1, 2, 5])
        c = rng.choice([1e-9, 0.5, 0.75]) if family == "ppf" else None
        path.write_text("".join("\t".join([str(t)] + its) + "\n" for t, its in db))
        miner = _quietForGpuFixes(cls(str(path), a, b, c) if family == "ppf" else cls(str(path), a, b))
        assert miner.getNumberOfCandidates() == _aprioriCountForTimestampFixes(db, family, a, b, c), (db, a, b, c)
        assert _sameForTimestampFixes(_runForTimestampFixes(cls, family, db, a, b, c, tmp_path),
                                      _bruteForTimestampFixes(db, family, a, b, c)), (db, a, b, c)


# ---------------------------------------------------------------------------------------------------------------
# Fuzzy GPU miners: fuzzy supports in double precision, with the supports that are within their rounding error of
# minSup decided exactly (PAMI/_fuzzySupport.py), and transactions in timestamp order in cuFPFPMiner/cuFGPFPMiner.
# The kernels run on the CPU through tests/_cudaShim.py.

_FUZZY_GPU_MINERS = {
    "cuFFIMiner": "PAMI.fuzzyFrequentPattern.cuda.cuFFIMiner",
    "cuMFFIMiner": "PAMI.fuzzyFrequentPattern.cuda.cuMFFIMiner",
    "cuFPFPMiner": "PAMI.fuzzyPeriodicFrequentPattern.cuda.cuFPFPMiner",
    "cuFGPFPMiner": "PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.cuda.cuFGPFPMiner",
    "cuFFSPMiner": "PAMI.fuzzyGeoreferencedFrequentPattern.cuda.cuFFSPMiner",
    "cuF3PMiner": "PAMI.fuzzyPartialPeriodicPatterns.cuda.cuF3PMiner",
}


def _fuzzyShimForFixes(monkeypatch, module):
    import importlib
    import os
    import shutil
    import sys
    if shutil.which("g++") is None:
        pytest.skip("g++ is needed to run the CUDA kernels on the CPU")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import _cudaShim
    finally:
        sys.path.pop(0)
    monkeypatch.setitem(sys.modules, "cupy", _cudaShim.fakeCupy())
    for cached in [m for m in sys.modules if m.startswith("PAMI.") and ".cuda" in m]:
        monkeypatch.delitem(sys.modules, cached)
    return getattr(importlib.import_module(module), module.rsplit(".", 1)[1])


def _fuzzyMinerForFixes(cls, T, F, ts, minSup, maxPer=10, nb=None):
    import pandas as pd
    name = cls.__name__
    frame = pd.DataFrame({"TS": ts, "Transactions": T, "fuzzyValues": F})
    if name in ("cuFFIMiner", "cuMFFIMiner", "cuFFSPMiner", "cuF3PMiner"):
        frame = frame.drop(columns="TS")
    items = sorted({l.rsplit(".", 1)[0] for t in T for l in t})
    nb = nb if nb is not None else {i: set(items) - {i} for i in items}
    nbFrame = pd.DataFrame({"items": items, "Neighbours": [sorted(nb[i]) for i in items]})
    if name in ("cuFFIMiner", "cuFFSPMiner"):
        return _quietForGpuFixes(cls(frame, nbFrame, minSup) if name == "cuFFSPMiner" else cls(frame, minSup))
    if name == "cuFGPFPMiner":
        return _quietForGpuFixes(cls(frame, nbFrame, minSup, maxPer))
    if name == "cuFPFPMiner":
        return _quietForGpuFixes(cls(frame, minSup, maxPer))
    return _quietForGpuFixes(cls(frame, minSup))


@pytest.mark.parametrize("key", sorted(_FUZZY_GPU_MINERS))
def test_fix_fuzzyGPUMiners_float64Boundary(monkeypatch, key):
    """A fuzzy support equal to minSup by definition reaches minSup, although its sum of doubles (1.2) is below
    the double of minSup (0.4 * 3 = 1.2000000000000002); the GPU sums in double precision and decides such a
    support exactly. In single precision the supports were 1.2000000476837158."""
    cls = _fuzzyShimForFixes(monkeypatch, _FUZZY_GPU_MINERS[key])
    T = [["a.L", "b.L"], ["a.L", "b.L"], ["a.L", "b.L"]]
    F = [[0.1, 0.1], [0.4, 0.4], [0.7, 0.7]]
    miner = _fuzzyMinerForFixes(cls, T, F, [1, 2, 3], 0.4)
    got = {frozenset(k): (v[0] if isinstance(v, (list, tuple)) else v) for k, v in miner.getPatterns().items()}
    assert set(got) == {frozenset(["a.L"]), frozenset(["b.L"]), frozenset(["a.L", "b.L"])}
    assert all(abs(v - 1.2) < 1e-12 for v in got.values())
    # one transaction more raises minSup (0.4 * 4 = 1.6) above every support
    miner = _fuzzyMinerForFixes(cls, T + [["c.L"]], F + [[0.1]], [1, 2, 3, 4], 0.4)
    assert miner.getPatterns() == {}


@pytest.mark.parametrize("key", ["cuFPFPMiner", "cuFGPFPMiner"])
def test_fix_fuzzyGPUMiners_unsortedAndRepeatedTimestamps(monkeypatch, key):
    """cuFPFPMiner and cuFGPFPMiner order the transactions by timestamp, so that the periods of an input that is not
    sorted are those of the definition, and two transactions with one timestamp count twice (period 0)."""
    cls = _fuzzyShimForFixes(monkeypatch, _FUZZY_GPU_MINERS[key])
    T = [["a.L", "b.L"]] * 4
    F = [[1.0, 1.0]] * 4
    miner = _fuzzyMinerForFixes(cls, T, F, [1, 1, 3, 2], 1, maxPer=1)
    got = {frozenset(k): v for k, v in miner.getPatterns().items()}
    assert set(got) == {frozenset(["a.L"]), frozenset(["b.L"]), frozenset(["a.L", "b.L"])}
    if key == "cuFPFPMiner":
        assert all(list(map(float, v)) == [4.0, 1.0] for v in got.values())
    else:
        assert all(float(v) == 4.0 for v in got.values())
    for T, F, ts, minSup, maxPer, items, nb in _fuzzyDatabasesForGpuFixes(40, 31):
        order = list(range(len(T)))
        order.reverse()
        T, F, ts = [T[i] for i in order], [F[i] for i in order], [ts[i] for i in order]
        miner = _fuzzyMinerForFixes(cls, T, F, ts, minSup, maxPer, nb)
        # the reference reads the timestamps in the order of the transactions, so that it gets them sorted
        rows = sorted(range(len(ts)), key=lambda r: ts[r])
        sT, sF, sts = [T[r] for r in rows], [F[r] for r in rows], [ts[r] for r in rows]
        if key == "cuFPFPMiner":
            got = {frozenset(k): (float(v[0]), int(v[1])) for k, v in miner.getPatterns().items()}
            assert got == _fuzzyReferenceForGpuFixes(sT, sF, sts, minSup, maxPer), (T, F, ts, minSup, maxPer)
        else:
            got = {frozenset(k): float(v) for k, v in miner.getPatterns().items()}
            assert got == _fuzzyReferenceForGpuFixes(sT, sF, sts, minSup, maxPer, nb), (T, F, ts, minSup, maxPer)


def test_fix_cuFCPGrowth_float64Boundary(monkeypatch):
    """The degrees of the regions are correctly rounded quotients by 5, and a fuzzy support equal to minSup by
    definition (1 + 1 + 0.4 = 2.4 = 0.8 * 3) reaches minSup, although 0.8 * 3 is 2.4000000000000004 in doubles."""
    import pandas as pd
    cls = _fuzzyShimForFixes(monkeypatch, "PAMI.fuzzyCorrelatedPattern.cuda.cuFCPGrowth")
    db = pd.DataFrame({"Transactions": [["a", "b"]] * 3, "fuzzyValues": [[1, 1], [1, 1], [4, 4]]})
    miner = _quietForGpuFixes(cls(db, 0.8, 1e-9))
    got = {k: [round(float(x), 12) for x in v] for k, v in miner.getPatterns().items()}
    assert got == {"a.L": [2.4, 0.8], "b.L": [2.4, 0.8], "a.L\tb.L": [2.4, 0.8]}


@pytest.mark.parametrize("key", ["cuFFIMiner", "cuFFSPMiner", "cuF3PMiner", "cuFCPGrowth"])
def test_fix_fuzzyGPUMiners_pruneStep(monkeypatch, key):
    """The join and prune steps of Apriori: a candidate with a subset that is not a pattern is not counted."""
    import pandas as pd
    module = _FUZZY_GPU_MINERS.get(key, "PAMI.fuzzyCorrelatedPattern.cuda.cuFCPGrowth")
    cls = _fuzzyShimForFixes(monkeypatch, module)
    # {b.L, c.L} has the fuzzy support 0.5 < 1, so that {a.L, b.L, c.L} is pruned
    T = [["a.L", "b.L"], ["a.L", "c.L"], ["a.L", "b.L", "c.L"], ["a.L", "b.L"], ["a.L", "c.L"]]
    F = [[1.0, 1.0], [1.0, 1.0], [0.5, 0.5, 0.5], [1.0, 1.0], [1.0, 1.0]]
    if key == "cuFCPGrowth":
        db = pd.DataFrame({"Transactions": [[x.split(".")[0] for x in t] for t in T],
                           "fuzzyValues": [[1 if v == 1.0 else 3 for v in f] for f in F]})
        miner = _quietForGpuFixes(cls(db, 1, 1e-9, keepCandidates=True))
    else:
        miner = _fuzzyMinerForFixes(cls, T, F, [1, 2, 3, 4, 5], 1)
    # three items, three pairs, and no triple
    assert miner.getNumberOfCandidates() == 6
    assert len(miner.getPatterns()) == 5


def test_fix_cuCMine_pruneStep(monkeypatch):
    """cuCMine discards an extension X + j unless every subset X - x + j is in the frontier; it reports the patterns
    of CMine and never tests more candidates."""
    import random
    import pandas as pd
    cls = _fuzzyShimForFixes(monkeypatch, "PAMI.coveragePattern.cuda.cuCMine")
    from PAMI.coveragePattern.basic.CMine import CMine
    rng = random.Random(12)
    fewer = 0
    for _ in range(60):
        items = "abcdef"[:rng.randint(1, 6)]
        db = pd.DataFrame({"Transactions": [rng.sample(items, rng.randint(1, len(items)))
                                            for _ in range(rng.randint(1, 10))]})
        args = (rng.choice([1e-9, 0.2]), rng.choice([0.2, 0.5, 0.8]), rng.choice([1e-9, 0.34, 0.5, 0.7, 1.0]))
        gpu = _quietForGpuFixes(cls(db, *args))
        cpu = _quietForGpuFixes(CMine(db, *args))
        assert {k: int(v) for k, v in gpu.getPatterns().items()} == {k: int(v) for k, v in cpu.getPatterns().items()}
        assert gpu.getNumberOfCandidates() <= cpu.getNumberOfCandidates()
        fewer += gpu.getNumberOfCandidates() < cpu.getNumberOfCandidates()
    assert fewer > 0


@pytest.mark.parametrize("module, cls, args", [
    ("PAMI.extras.syntheticDataGenerator.generateTemporal", "generateTemporal", ()),
    ("PAMI.extras.syntheticDataGenerator.generateSpatioTemporal", "generateSpatioTemporal", (0, 0, 10, 10)),
])
def test_fix_temporalGenerators_keepEmptyTransactionsUnderPandas3(tmp_path, module, cls, args):
    # pandas 3 stores None as NaN in a column of strings: getTransactions() returned NaN for a timestamp without a
    # transaction, and save() failed with a TypeError
    import importlib
    import numpy as np
    np.random.seed(1)
    generator = getattr(importlib.import_module(module), cls)(40, 6, 10, str(tmp_path / "o.txt"), *args,
                                                               percentage=50)
    generator.createTemporalFile()
    cells = list(generator.df["Transactions"])
    assert None in cells and all(cell is None or isinstance(cell, str) for cell in cells)
    generator.save("\t")
    lines = (tmp_path / "o.txt").read_text().splitlines()
    assert lines and not any("nan" in line for line in lines)


# ---------------------------------------------------------------------------------------------------------------
# A missing input file raises FileNotFoundError: the readers printed "File Not Found" and went on with an empty
# database, so that a typing error in a file name gave an empty result instead of an error.

_MISSING_INPUT = "/nonexistent-pami-folder/missing-input.txt"


def _validValueForFixes(algorithm, name, tmp_path):
    """A value of the constructor parameter ``name`` that satisfies its rule in PAMI.constraints; an input file is the
    missing file, an output file one in ``tmp_path``. Raises LookupError for a rule without a generic value."""
    from PAMI import constraints
    rule = constraints.rule(algorithm, name)
    if name == "outFile":
        return str(tmp_path / "out.txt")
    values = {"file": _MISSING_INPUT, "fileOrUrl": _MISSING_INPUT, "localFile": _MISSING_INPUT,
              "countOrFraction": 2, "duration": 2, "positiveInt": 2, "nonNegativeInt": 1,
              "optionalPositiveInt": 1, "optionalNonNegativeInt": 1, "proportion": 0.5, "positive": 1.0,
              "separator": "\t", "flag": False}
    if rule.kind in values:
        return values[rule.kind]
    if rule.kind == "range":
        if rule.low is not None and rule.high is not None:
            return (rule.low + rule.high) / 2
        return 1 if rule.low is None else rule.low + 1
    raise LookupError(f"no generic value of {name} (a parameter of kind {rule.kind})")


def _cpuAlgorithmsForFixes():
    from PAMI.agent._registry import registry
    return sorted(key for key, entry in registry().items() if entry["backend"] == "cpu" and entry["available"])


# every CPU algorithm of the registry can be built generically from PAMI.constraints: the only required parameter
# without a generic value, the output file oFile of HUPMS and SHUGrowth (of kind free), is given a path in tmp_path
@pytest.mark.parametrize("algorithm", _cpuAlgorithmsForFixes())
def test_fix_missingInputFile_raisesFileNotFoundError(tmp_path, algorithm):
    import contextlib
    import importlib
    import io
    from PAMI.agent._registry import registry
    name = algorithm.rsplit(".", 1)[1]
    arguments = {p["name"]: _validValueForFixes(algorithm, p["name"], tmp_path)
                 for p in registry()[algorithm]["parameters"] if p["required"]}
    assert _MISSING_INPUT in arguments.values(), arguments
    cls = getattr(importlib.import_module(algorithm.rsplit(".", 1)[0]), name)
    with pytest.raises(FileNotFoundError), contextlib.redirect_stdout(io.StringIO()):
        miner = cls(**arguments)
        (miner.mine if hasattr(miner, "mine") else miner.startMine)()


def test_fix_missingSecondFile_raisesFileNotFoundError(tmp_path):
    # the weights file of WUFIM and the neighbourhood file of the uncertain GFPGrowth are read like the database
    from PAMI.weightedUncertainFrequentPattern.basic.WUFIM import WUFIM
    from PAMI.uncertainGeoreferencedFrequentPattern.basic.GFPGrowth import GFPGrowth
    database = tmp_path / "u.txt"
    database.write_text("a\tb:0.5\t0.6\na:0.9\n")
    with pytest.raises(FileNotFoundError, match="w.txt"):
        WUFIM(str(database), str(tmp_path / "w.txt"), 1, 1).mine()
    with pytest.raises(FileNotFoundError, match="n.txt"):
        GFPGrowth(str(database), str(tmp_path / "n.txt"), 1).mine()


def test_fix_calculateMISValues_missingInputFile(tmp_path):
    from PAMI.extras.calculateMISValues.usingBeta import usingBeta
    from PAMI.extras.calculateMISValues.usingSD import usingSD
    with pytest.raises(FileNotFoundError, match="missing.txt"):
        usingBeta(str(tmp_path / "missing.txt"), 1, 1).calculateMIS()
    with pytest.raises(FileNotFoundError, match="missing.txt"):
        usingSD(str(tmp_path / "missing.txt"), 1, "\t").calculateMIS()


def test_fix_cuCMine_missingInputFile(monkeypatch, tmp_path):
    cls = _fuzzyShimForFixes(monkeypatch, "PAMI.coveragePattern.cuda.cuCMine")
    with pytest.raises(FileNotFoundError, match="missing.txt"):
        cls(str(tmp_path / "missing.txt"), 0.2, 0.5, 0.5).mine()


# ---------------------------------------------------------------------------------------------------------------
# Blank lines: a line that is empty, or holds only white space, is skipped by the miners of every kind of database
# except the transactional one, whose miners (but not the binary ones) read it as an empty transaction. The utility,
# fuzzy, AssociationRules and GPFgrowth miners failed on such a line (int(''), a missing ':' section).

# the CPU algorithms of PAMI.agent.registry() that PAMI.extras.inputOutputExamples.registry does not run, with the
# kind of their example database and their arguments
_BLANK_CUSTOM = {
    'SPPGrowthDump.SPPGrowth': ('temporal', [6, 6, 10]),
    'FSPGrowth.SpatialFPGrowth': ('transactional', ['@neighbours', 6]),
    'GeoBitGrowth.GeoBitGrowth': ('transactional', ['@neighbours', 6]),
    'GeoBitGrowth.GeoBitGrowthNoMerge': ('transactional', ['@neighbours', 6]),
    'GFPBitDFS.GFPBitDFS': ('transactional', ['@neighbours', 6]),
    'GFPBitDFSPlus.GFPBitDFSPlus': ('transactional', ['@neighbours', 6]),
    'GFPCBitDFS.GFPCBitDFS': ('transactional', ['@neighbours', 6]),
    'GFPCBitDFSPlus.GFPCBitDFSPlus': ('transactional', ['@neighbours', 6]),
    'GFPGrowthLocal.GFPGrowthLocal': ('transactional', ['@neighbours', 6]),
    'GFPTidDFS.GFPTidDFS': ('transactional', ['@neighbours', 6]),
    'GFPTidDFSPlus.GFPTidDFSPlus': ('transactional', ['@neighbours', 6]),
    'PGeoBitGrowth.PGeoBitGrowth': ('transactional', ['@neighbours', 6]),
    'PGeoBitGrowth.PGeoBitGrowth1': ('transactional', ['@neighbours', 6]),
    'GFSP_Miner.GFSP_Miner': ('sequence', ['@neighbours', 8]),
    'efimParallel.efimParallel': ('utility', [40]),
    'efimparallel.efimParallel': ('utility', [40]),
    'parallelRHUIM.efimParallel': ('utility', [40, 0.3]),
    'FPPFPMiner.FPPFPMiner': ('fuzzyMembershipsTemporal', [2, 5, 2]),
    'FPPFPTwoPhase.FPPFPTwoPhase': ('fuzzyMembershipsTemporal', [2, 5, 2]),
    'confidence.confidence': ('patterns', [0.3]),
    'leverage.leverage': ('patterns', [0.01]),
    'lift.lift': ('patterns', [1.0]),
}

_BLANK_MUSE = ("t # 0\nv 0 1\nv 1 2\nv 2 2\nv 3 1\ne 0 1 0 0.5\ne 1 2 0 0.5\ne 0 3 0 1.0\n"
               "t # 1\nv 0 1\nv 1 2\ne 0 1 0 0.9\nt # 2\nv 0 1\nv 1 1\nv 2 1\ne 0 1 0 0.5\ne 1 2 0 0.5\n")


@pytest.fixture(scope="module")
def _blankDatabases(tmp_path_factory):
    """The example databases of PAMI.extras.inputOutputExamples, a patterns file for the AssociationRules miners and
    a fuzzy-membership database with timestamps for FPPFPMiner."""
    import contextlib
    import io
    from PAMI.extras.inputOutputExamples import databases
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    folder = tmp_path_factory.mktemp("blankDatabases")
    for kind in databases.KINDS:
        databases.writeDatabase(kind, str(folder / (kind + ".txt")))
    memberships = (folder / "fuzzyMemberships.txt").read_text().splitlines()
    (folder / "fuzzyMembershipsTemporal.txt").write_text("".join(f"{i}\t{line}\n"
                                                                 for i, line in enumerate(memberships, 1)))
    miner = FPGrowth(str(folder / "transactional.txt"), 8)
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    (folder / "patterns.txt").write_text("".join(f"{pattern}:{support}\n"
                                                 for pattern, support in miner.getPatterns().items()))
    (folder / "muse.txt").write_text(_BLANK_MUSE)
    return folder


def _blankVariant(text, variant):
    """The database text with a blank line in the middle (mid), a line of white space in the middle (ws) or a
    blank line at the end (trail)."""
    if variant == "orig":
        return text
    if variant == "trail":
        return text + "\n"
    lines = text.split("\n")
    lines.insert(len([line for line in lines if line]) // 2, "" if variant == "mid" else "  \t ")
    return "\n".join(lines)


def _blankRun(algorithm, folder, work, variant, fraction):
    """The patterns that ``algorithm`` (an id of PAMI.agent.registry()) finds in its example database changed by
    ``variant``; with ``fraction``, the first int argument (a count threshold) is replaced by 0.15."""
    import contextlib
    import io
    from PAMI.extras.inputOutputExamples import registry as examples, run
    if algorithm.endswith("muse.muse.Muse"):
        from PAMI.uncertainGraphMining.muse.muse import Muse
        path = work / f"muse-{variant}.txt"
        path.write_text(_blankVariant((folder / "muse.txt").read_text(), variant))
        miner = Muse(str(path))
        miner.mine(0.4 if fraction else 0.5, mode="exact")
        return {str(k): str(v) for k, v in miner.getPatterns().items()}
    known = {a.module + "." + a.className: a for a in examples.ALGORITHMS}
    key = ".".join(algorithm.split(".")[-2:])
    if algorithm in known:
        entry = known[algorithm]
    else:
        module, cls = algorithm.rsplit(".", 1)
        kind, arguments = _BLANK_CUSTOM[key]
        entry = examples.Algorithm(cls, module, cls, kind, tuple(arguments), {}, "", "")
    if fraction:
        arguments = list(entry.arguments)
        for index, argument in enumerate(arguments):
            if isinstance(argument, int) and not isinstance(argument, bool):
                arguments[index] = 0.15
                break
        else:
            return None
        entry = entry._replace(arguments=tuple(arguments))
    path = work / f"{entry.kind}-{variant}.txt"
    path.write_text(_blankVariant((folder / (entry.kind + ".txt")).read_text(), variant))
    companions = {k: str(folder / (k + ".txt")) for k in ("neighbours", "weights", "minimumSupports")}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        if key in ("leverage.leverage", "lift.lift"):
            miner = examples.load(entry)(str(path), entry.arguments[0], sep="\t", dbLen=40)
        else:
            miner = run.construct(entry, str(path), companions, sep="\t",
                                  outputFile=str(work / f"stream-{variant}.txt"))
        run.mine(miner)
        if key in ("confidence.confidence", "leverage.leverage", "lift.lift"):
            return sorted(map(str, miner.getAssociationRules()))
        return run.patterns(miner, entry)


def _blankAlgorithms():
    from PAMI.agent._registry import registry
    return sorted(key for key, entry in registry().items() if entry["backend"] == "cpu" and entry["available"])


def _hasExample(algorithm):
    """True if the generic tests can run ``algorithm`` on an example database: an entry of
    PAMI.extras.inputOutputExamples or of _BLANK_CUSTOM, or Muse, which _blankRun runs itself."""
    from PAMI.extras.inputOutputExamples import registry as examples
    known = {a.module + "." + a.className for a in examples.ALGORITHMS}
    return (algorithm in known or ".".join(algorithm.split(".")[-2:]) in _BLANK_CUSTOM
            or algorithm.endswith("muse.muse.Muse"))


def _withExamples(algorithms):
    """The algorithms that the generic tests can run, those without an example database left out of the parameter
    list rather than skipped, since the full CI jobs fail on a skip whose reason they do not allow; the left-out set
    is checked by test_fix_withExamples_leavesOutOnlyGTCP, so that a new class without an example is noticed."""
    return [algorithm for algorithm in algorithms if _hasExample(algorithm)]


def test_fix_withExamples_leavesOutOnlyGTCP():
    # GTCP reads a database of graphs and returns a list of patterns, so that it has no example database
    # (the registry lacks GTCP where its dependency bitarray is not installed)
    gtcp = "PAMI.graphTransactionalCoveragePattern.basic.GTCP.GTCP"
    left = sorted(set(_blankAlgorithms()) - set(_withExamples(_blankAlgorithms())))
    assert left == ([gtcp] if gtcp in _blankAlgorithms() else [])


@pytest.mark.parametrize("algorithm", _withExamples(_blankAlgorithms()))
def test_fix_blankLines_skippedOrEmptyTransactions(_blankDatabases, tmp_path, algorithm):
    from PAMI._families import FAMILIES
    from PAMI.agent._profile import blankLinesAreTransactions
    from PAMI.agent._registry import registry
    entry = registry()[algorithm]
    counted = blankLinesAreTransactions(FAMILIES[entry["family"]][1], entry["output"])
    for fraction in (False, True):
        try:
            original = _blankRun(algorithm, _blankDatabases, tmp_path, "orig", fraction)
        except Exception:                               # noqa: BLE001 - e.g. a top-k miner given k = 0.15
            assert fraction, "the algorithm fails on its example database"
            continue
        if original is None:
            continue
        found = {variant: _blankRun(algorithm, _blankDatabases, tmp_path, variant, fraction)
                 for variant in ("mid", "ws", "trail")}
        if counted:
            # an empty transaction, wherever it is and whatever white space it holds; with a count threshold it
            # supports no pattern, with a proportion it counts in the number of transactions
            assert found["mid"] == found["ws"] == found["trail"], fraction
        else:
            for variant, patterns in found.items():
                assert patterns == original, (variant, fraction)


def test_fix_blankLines_transactionalMinersCountThem(tmp_path):
    # 40 transactions and a blank line: minSup = 0.15 is 0.15 * 41 = 6.15 transactions, so that the patterns are
    # those of minSup = 7 without the blank line, whereas without it 0.15 * 40 = 6 transactions
    import contextlib
    import io
    from PAMI.extras.inputOutputExamples import databases
    from PAMI.frequentPattern.basic.Apriori import Apriori
    from PAMI.frequentPattern.basic.ECLAT import ECLAT
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    plain = tmp_path / "t.txt"
    databases.writeDatabase("transactional", str(plain))
    text = plain.read_text()
    assert len(text.splitlines()) == 40
    blank = tmp_path / "b.txt"
    blank.write_text(_blankVariant(text, "mid"))
    for cls in (Apriori, ECLAT, FPGrowth):
        def patterns(path, minSup):
            miner = cls(str(path), minSup)
            with contextlib.redirect_stdout(io.StringIO()):
                miner.mine()
            return {frozenset(k.split("\t")) if isinstance(k, str) else frozenset(k): v
                    for k, v in miner.getPatterns().items()}
        assert patterns(blank, 0.15) == patterns(plain, 7) != patterns(plain, 0.15) == patterns(plain, 6), cls


def test_fix_noBreakpointInPAMI():
    # Muse stopped at a breakpoint() call; no module of PAMI may stop in the debugger
    import re
    from pathlib import Path
    import PAMI
    pattern = re.compile(r"^\s*(?:breakpoint\(|import i?pdb|from i?pdb |(?:i?pdb)\.set_trace\()", re.M)
    found = [str(path) for path in Path(PAMI.__file__).parent.rglob("*.py")
             if pattern.search(path.read_text(encoding="utf-8", errors="replace"))]
    assert not found


def test_fix_Muse_runsWithoutDebugger(tmp_path, monkeypatch):
    # a call of breakpoint() raises instead of waiting for input in the debugger
    import sys
    from PAMI.uncertainGraphMining.muse.muse import Muse
    monkeypatch.delenv("PYTHONBREAKPOINT", raising=False)

    def stop(*args, **kwargs):
        raise AssertionError("breakpoint() called")

    monkeypatch.setattr(sys, "breakpointhook", stop)
    path = tmp_path / "u.txt"
    path.write_text(_BLANK_MUSE)
    miner = Muse(str(path))
    miner.mine(0.5, mode="exact")
    assert miner.getPatterns()


# ---------------------------------------------------------------------------------------------------------------
# Pattern keys and values: the keys are the items joined by the separator, without a trailing one (PUFGrowth gave
# 'a\t' and 'b\ta\t'), and the utilities of EFIM, HMiner and SHUIM are ints, not strings, as in the other miners.

_KEYS_UNCERTAIN = "a\tb\tc:0.9\t0.7\t0.6\na\tb:0.8\t0.9\na\tc:0.7\t0.5\nb\tc:0.6\t0.9\na\tb\tc:1\t0.8\t0.4\n"


@pytest.mark.parametrize("module, name, arguments, temporal", [
    ("PAMI.uncertainFrequentPattern.basic.PUFGrowth", "PUFGrowth", (1,), False),
    ("PAMI.uncertainFrequentPattern.basic.CUFPTree", "CUFPTree", (1,), "bracketed"),
    ("PAMI.uncertainFrequentPattern.basic.TubeP", "TubeP", (1,), False),
    ("PAMI.uncertainFrequentPattern.basic.TubeS", "TubeS", (1,), False),
    ("PAMI.uncertainFrequentPattern.basic.UVECLAT", "UVEclat", (1,), False),
    ("PAMI.uncertainFrequentPattern.basic.TUFP", "TUFP", (5,), "bracketed"),
    ("PAMI.uncertainPeriodicFrequentPattern.basic.UPFPGrowth", "UPFPGrowth", (1, 3), True),
    ("PAMI.uncertainPeriodicFrequentPattern.basic.UPFPGrowthPlus", "UPFPGrowthPlus", (1, 3), True),
])
def test_fix_patternKeys_noTrailingSeparator(tmp_path, module, name, arguments, temporal):
    import contextlib
    import importlib
    import io
    rows = _KEYS_UNCERTAIN.splitlines()
    if temporal == "bracketed":
        rows = ["\t".join(f"{i}({p})" for i, p in zip(*(part.split("\t") for part in row.split(":"))))
                for row in rows]
    elif temporal:
        rows = [f"{k}\t{row}" for k, row in enumerate(rows, 1)]
    path = tmp_path / "u.txt"
    path.write_text("\n".join(rows) + "\n")
    miner = getattr(importlib.import_module(module), name)(str(path), *arguments)
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    keys = list(miner.getPatterns())
    assert keys and all(key == key.strip() and key.strip("\t ") == key for key in keys), keys
    separator = " " if name in ("UPFPGrowthPlus", "TUFP") else "\t"
    assert any(separator in key for key in keys) and all(item for key in keys for item in key.split(separator))
    frame = miner.getPatternsAsDataFrame()
    assert sorted(frame["Patterns"]) == sorted(key.replace("\t", " ") for key in keys)


def test_fix_patternKeys_weightedAndGeoreferencedUncertain(tmp_path):
    import contextlib
    import io
    from PAMI.uncertainGeoreferencedFrequentPattern.basic.GFPGrowth import GFPGrowth
    from PAMI.weightedUncertainFrequentPattern.basic.WUFIM import WUFIM
    database = tmp_path / "u.txt"
    database.write_text(_KEYS_UNCERTAIN)
    (tmp_path / "w.txt").write_text("a\t1\nb\t1\nc\t1\n")
    (tmp_path / "n.txt").write_text("a\tb\tc\nb\ta\tc\nc\ta\tb\n")
    for miner in (WUFIM(str(database), str(tmp_path / "w.txt"), 1, 1),
                  GFPGrowth(str(database), str(tmp_path / "n.txt"), 1)):
        with contextlib.redirect_stdout(io.StringIO()):
            miner.mine()
        keys = list(miner.getPatterns())
        assert any("\t" in key for key in keys) and not any(key.endswith("\t") for key in keys), keys


@pytest.mark.parametrize("name", ["EFIM", "HMiner"])
def test_fix_utilitiesAreNumbers_fromFileAndDataFrame(tmp_path, name):
    import contextlib
    import importlib
    import io
    import pandas as pd
    module = importlib.import_module(f"PAMI.highUtilityPattern.basic.{name}")
    path = tmp_path / "u.txt"
    path.write_text("a\tb:3:1\t2\na\tc:8:5\t3\nc:4:4\n")
    frame = pd.DataFrame({"Transactions": [["a", "b"], ["a", "c"], ["c"]], "Utilities": [[1, 2], [5, 3], [4]],
                          "UtilitySum": [3, 8, 4]})
    for database in (str(path), frame):
        miner = getattr(module, name)(database, 5)
        with contextlib.redirect_stdout(io.StringIO()):
            miner.mine()
        assert miner.getPatterns() == {"a": 6, "a\tc": 8, "c": 7}, database
        assert all(type(value) is int for value in miner.getPatterns().values())


def test_fix_SHUIM_utilitiesAreNumbers(tmp_path):
    import contextlib
    import io
    from PAMI.highUtilitySpatialPattern.basic.SHUIM import SHUIM
    path, neighbours = tmp_path / "u.txt", tmp_path / "n.txt"
    path.write_text("a\tb:3:1\t2:3\t3\na\tc:8:5\t3:8\t8\nc:4:4:4\n")
    neighbours.write_text("a\tb\tc\nb\ta\nc\ta\n")
    miner = SHUIM(str(path), str(neighbours), 5)
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    assert miner.getPatterns() and all(type(value) is int for value in miner.getPatterns().values())


# ---------------------------------------------------------------------------------------------------------------
# A DataFrame that lacks a column a miner reads raises ValueError, naming the missing column, the columns found and
# the columns expected (PAMI._databaseIO.checkColumns); about 45 miners returned no pattern, and others raised
# IndexError or KeyError. A DataFrame with the documented columns gives the patterns of the equivalent file.

# the sections that follow the items in a line of the example database of a kind, as the columns that the miners read
_FRAME_SECTIONS = {
    'transactional': [], 'temporal': [], 'utility': ['UtilitySum', 'Utilities'],
    'utilityNumbered': ['UtilitySum', 'Utilities'], 'utilityBounded': ['UtilitySum', 'Utilities', 'PMUs'],
    'uncertain': ['uncertain'], 'uncertainTemporal': ['uncertain'], 'fuzzy': ['fuzzyValues'],
    'fuzzyMemberships': ['fuzzyValues'], 'fuzzyTemporal': ['fuzzyValues'], 'fuzzyMembershipsTemporal': ['fuzzyValues'],
    'fuzzyTimeSections': ['fuzzyValues'],
}
_FRAME_SECTIONS_OF = {'SWFPGrowth.SWFPGrowth': ['Weights']}

# the miners that read a DataFrame of transactions whatever the name of its column (readTransactionalDatabase)
_FRAME_ANY_NAME = {
    'CoMine.CoMine', 'CoMinePlus.CoMinePlus', 'CorrelatedECLAT.CorrelatedECLAT', 'CMine.CMine', 'CPPG.CPPG',
    'FTApriori.FTApriori', 'FTECLAT.FTECLAT', 'FTFPGrowth.FTFPGrowth', 'Apriori.Apriori', 'Aprioribitset.Aprioribitset',
    'ECLAT.ECLAT', 'ECLATDiffset.ECLATDiffset', 'ECLATbitset.ECLATbitset', 'FPGrowth.FPGrowth', 'CHARM.CHARM',
    'GenMax.GenMax', 'MaxFPGrowth.MaxFPGrowth', 'MaxMiner.MaxMiner', 'FAE.FAE', 'CFPGrowth.CFPGrowth',
    'CFPGrowthPlus.CFPGrowthPlus', 'RSFPGrowth.RSFPGrowth', 'WFIM.WFIM',
}

# the miners whose patterns from a DataFrame differ from those of the file for another reason: F3PMiner does not read
# the timestamps of a DataFrame, VBFTMine reads the probabilities of the file as items, and PrefixSpan does not try
# the itemset separator ':' for a DataFrame as it does for a file
_FRAME_DIFFERS = {'F3PMiner.F3PMiner', 'VBFTMine.VBFTMine', 'PrefixSpan.PrefixSpan'}

# the temporal miners that read a DataFrame by the names of its columns TS and Transactions only, and therefore take
# no DataFrame of a single column
_FRAME_NAMED_COLUMNS = {'GPFPMiner.GPFPMiner', 'STEclat.STEclat'}

# the miners whose DataFrame may lack the timestamps, which are then 1, 2, ...
_FRAME_OPTIONAL_TS = {'UPFPGrowth.UPFPGrowth', 'UPFPGrowthPlus.UPFPGrowthPlus'}

# the miners that read a column not found by name by its position (_databaseIO.sectionColumns), so that a column of
# another name in the position of TS or Transactions is read as that column
_FRAME_BY_POSITION = {'FPPFPMiner.FPPFPMiner', 'FPPFPTwoPhase.FPPFPTwoPhase', 'efimParallel.efimParallel',
                      'efimparallel.efimParallel', 'HDSHUIM.HDSHUIM', 'SHUIM.SHUIM', 'TKSHUIM.TKSHUIM',
                      'parallelRHUIM.efimParallel', 'GPUEFIM.GPUEFIM', 'cuREFIM.GPUEFIM'}


def _frameNumber(text):
    try:
        return int(text)
    except ValueError:
        return float(text)


def _frameOfExample(kind, path, sections):
    """The example database in ``path`` as a DataFrame with the columns of the documentation: TS, Transactions (a
    list of items) and one column of numbers per section of the line."""
    import pandas as pd
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    if kind == 'patterns':
        return pd.DataFrame({'Patterns': [line.split(':')[0] for line in lines],
                             'Support': [int(line.split(':')[1]) for line in lines]})
    if kind in ('sequence', 'sequenceColons'):
        return pd.DataFrame({'Transactions': lines})
    if kind == 'uncertainBracketed':
        return pd.DataFrame({'Transactions': [line.split('\t') for line in lines]})
    temporal = kind in ('temporal', 'uncertainTemporal', 'fuzzyTemporal', 'fuzzyMembershipsTemporal')
    columns = {'TS': []} if temporal or kind == 'fuzzyTimeSections' else {}
    columns['Transactions'] = []
    columns.update({name: [] for name in sections})
    for line in lines:
        parts = line.split(':')
        if kind == 'fuzzyTimeSections':
            columns['TS'].append(int(parts[0].split('\t')[0]))
            parts = parts[1:]
        items = [item for item in parts[0].split('\t') if item]
        if temporal:
            columns['TS'].append(int(items[0]))
            items = items[1:]
        columns['Transactions'].append(items)
        for name, part in zip(sections, parts[1:]):
            values = [_frameNumber(value) for value in part.split('\t') if value]
            columns[name].append(values[0] if name == 'UtilitySum' else values)
    return pd.DataFrame(columns)


def _frameRun(algorithm, folder, work, database):
    """The patterns (or rules) that ``algorithm`` finds in ``database``, a file or a DataFrame, with the arguments of
    its example; the numbers are compared as numbers, since a DataFrame of ints may give 105 where a file gives
    105.0."""
    import contextlib
    import io
    import re
    from PAMI.extras.inputOutputExamples import registry as examples, run
    key = ".".join(algorithm.split(".")[-2:])
    entry = _frameEntry(algorithm)
    companions = {k: str(folder / (k + ".txt")) for k in ("neighbours", "weights", "minimumSupports")}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        if key in ("leverage.leverage", "lift.lift"):
            miner = examples.load(entry)(database, entry.arguments[0], sep="\t", dbLen=40)
        else:
            miner = run.construct(entry, database, companions, sep="\t", outputFile=str(work / "stream.txt"))
        run.mine(miner)
        if key in ("confidence.confidence", "leverage.leverage", "lift.lift"):
            return sorted(map(str, miner.getAssociationRules()))
        found = run.patterns(miner, entry)
    numbers = {}
    for pattern, value in found.items():
        try:
            numbers[pattern] = round(float(value), 9)
        except ValueError:                      # a list of patterns with their values, as HUPMS gives
            numbers[pattern] = re.sub(r"\b(\d+)\.0\b", r"\1", value)
    return numbers


def _frameEntry(algorithm):
    from PAMI.extras.inputOutputExamples import registry as examples
    known = {a.module + "." + a.className: a for a in examples.ALGORITHMS}
    if algorithm in known:
        return known[algorithm]
    module, cls = algorithm.rsplit(".", 1)
    kind, arguments = _BLANK_CUSTOM[".".join(algorithm.split(".")[-2:])]
    return examples.Algorithm(cls, module, cls, kind, tuple(arguments), {}, "", "")


def _frameAlgorithms():
    """The CPU algorithms of the registry that take a DataFrame of named columns: not the graph miners (Muse among
    them), which take no DataFrame, nor the binary miners and PositionMining, which read a table whatever the names
    of its columns."""
    return _withExamples([algorithm for algorithm in _blankAlgorithms() if not algorithm.endswith("muse.muse.Muse")
                          and (not _hasExample(algorithm)
                               or _frameEntry(algorithm).kind not in ("graph", "binaryMatrix", "dnaSequences"))])


@pytest.mark.parametrize("algorithm", _frameAlgorithms())
def test_fix_dataFrameWithoutColumn_raisesValueError(_blankDatabases, tmp_path, algorithm):
    import pandas as pd
    key = ".".join(algorithm.split(".")[-2:])
    entry = _frameEntry(algorithm)
    path = _blankDatabases / (entry.kind + ".txt")
    frame = _frameOfExample(entry.kind, path, _FRAME_SECTIONS_OF.get(key, _FRAME_SECTIONS.get(entry.kind, [])))
    expected = _frameRun(algorithm, _blankDatabases, tmp_path, str(path))
    if key not in _FRAME_DIFFERS:
        assert _frameRun(algorithm, _blankDatabases, tmp_path, frame) == expected
    items = "Patterns" if entry.kind == "patterns" else "Transactions"
    renamed = frame.rename(columns={items: "Items"})
    if key in _FRAME_ANY_NAME or key in _FRAME_BY_POSITION:
        assert _frameRun(algorithm, _blankDatabases, tmp_path, renamed) == expected
    else:
        with pytest.raises(ValueError, match=r"the DataFrame has no column '%s'.*; it has \[.*'Items'" % items):
            _frameRun(algorithm, _blankDatabases, tmp_path, renamed)
    if "TS" in frame.columns and key in _FRAME_BY_POSITION and list(frame.columns).index("TS") == 0:
        assert _frameRun(algorithm, _blankDatabases, tmp_path, frame.rename(columns={"TS": "Time"})) == expected
    elif "TS" in frame.columns and key not in _FRAME_OPTIONAL_TS and key != "F3PMiner.F3PMiner":
        with pytest.raises(ValueError, match=r"the DataFrame has no column 'TS'.*; it has \['Time'"):
            _frameRun(algorithm, _blankDatabases, tmp_path, frame.rename(columns={"TS": "Time"}))
    if entry.kind == "temporal" and key not in _FRAME_DIFFERS and key not in _FRAME_NAMED_COLUMNS:
        # the layouts of a single column that every temporal miner read before the check of the columns: whole lines,
        # and lists of the timestamp and the items, under the name Transactions or any other name
        lines = [line for line in path.read_text().splitlines() if line.strip()]
        values = [[_frameNumber(value) if i == 0 else value for i, value in enumerate(line.split("\t")) if value]
                  for line in lines]
        for layout in (pd.DataFrame({"Transactions": lines}), pd.DataFrame({"Transactions": values}),
                       pd.DataFrame({"Values": values})):
            assert _frameRun(algorithm, _blankDatabases, tmp_path, layout) == expected


def test_fix_dataFrameWithoutColumn_message():
    import pandas as pd
    from PAMI.fuzzyFrequentPattern.basic.FFIMiner import FFIMiner
    from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth
    miner = FFIMiner(pd.DataFrame({"Transactions": [["a", "b"]], "FuzzyValues": [[0.5, 0.5]]}), 1)
    with pytest.raises(ValueError) as error:
        miner.mine()
    assert str(error.value) == ("FFIMiner: the DataFrame has no column 'fuzzyValues'; it has ['Transactions', "
                                "'FuzzyValues']; a fuzzy database needs the columns 'Transactions' and 'fuzzyValues'")
    miner = PFPGrowth(pd.DataFrame({"Time": [1], "Items": [["a"]]}), 1, 2)
    with pytest.raises(ValueError, match=r"^PFPGrowth: the DataFrame has no columns 'TS' \(or 'Timestamp' or "
                                         r"'Timestamps', in any case\) and 'Transactions'; it has \['Time', "
                                         r"'Items'\]; a temporal database needs the columns 'TS' \(or 'Timestamp' or "
                                         r"'Timestamps', in any case\) and 'Transactions'$"):
        miner.mine()
    # a row of one item per cell, the first one the timestamp, is read as a line of the file
    miner = PFPGrowth(pd.DataFrame([[1, "a", "b"], [2, "a", None]]), 2, 2)
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    assert miner.getPatterns() == {"a": [2, 1]}


@pytest.mark.parametrize("name", ["GPFPMiner", "STEclat"])
def test_fix_dataFrameTimestampColumn_namedAsInTheOtherTemporalMiners(tmp_path, name):
    """GPFPMiner and STEclat read the timestamps of a column TS only, and raised IndexError for one named Timestamp."""
    import contextlib
    import importlib
    import io
    import pandas as pd
    module = {"GPFPMiner": "PAMI.geoReferencedPeriodicFrequentPattern.basic.GPFPMiner",
              "STEclat": "PAMI.georeferencedPartialPeriodicPattern.basic.STEclat"}[name]
    cls = getattr(importlib.import_module(module), name)
    neighbours = tmp_path / "n.txt"
    neighbours.write_text("a\tb\nb\ta\n")
    transactions = [["a", "b"], ["a", "b"], ["a"], ["a", "b"]]
    found = []
    for column in ("TS", "Timestamp", "timestamp"):
        miner = cls(pd.DataFrame({column: [1, 2, 3, 4], "Transactions": transactions}), str(neighbours), 2, 2)
        with contextlib.redirect_stdout(io.StringIO()):
            miner.mine()
        found.append(miner.getPatterns())
    assert found[0] and found[0] == found[1] == found[2]


@pytest.mark.parametrize("name", ["UPFPGrowth", "UPFPGrowthPlus"])
def test_fix_uncertainPeriodicTimestampColumn_namedAsInTheOtherTemporalMiners(name):
    """UPFPGrowth and UPFPGrowthPlus read the timestamps of a column named TS only, and silently used 1, 2, ... for a
    column named Timestamp."""
    import contextlib
    import importlib
    import io
    import pandas as pd
    cls = getattr(importlib.import_module("PAMI.uncertainPeriodicFrequentPattern.basic." + name), name)
    columns = {"Transactions": [["a", "b"], ["a"], ["a", "b"], ["b"]],
               "uncertain": [[0.9, 0.8], [0.9], [0.7, 0.9], [0.9]]}
    found = []
    for column in ("TS", "Timestamp", "timestamps", None):
        frame = pd.DataFrame({column: [2, 4, 6, 8], **columns} if column else columns)
        miner = cls(frame, 1, 2)
        with contextlib.redirect_stdout(io.StringIO()):
            miner.mine()
        found.append(miner.getPatterns())
    # with the timestamps 2, 4, 6, 8 only a, whose last occurrence is at 6, is periodic with maxPer = 2
    assert found[0] == found[1] == found[2] == {"a": [2.5, 2]}
    assert len(found[3]) == 3                   # the timestamps 1, 2, 3, 4


_SECTION_MINERS = [
    "PAMI.highUtilityPattern.basic.efimParallel.efimParallel", "PAMI.highUtilityPattern.parallel.efimparallel.efimParallel",
    "PAMI.highUtilitySpatialPattern.basic.HDSHUIM.HDSHUIM", "PAMI.highUtilitySpatialPattern.basic.SHUIM.SHUIM",
    "PAMI.highUtilitySpatialPattern.topk.TKSHUIM.TKSHUIM",
    "PAMI.relativeHighUtilityPattern.parallel.parallelRHUIM.efimParallel",
    "PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPMiner.FPPFPMiner",
    "PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPTwoPhase.FPPFPTwoPhase",
]


@pytest.mark.parametrize("algorithm", _SECTION_MINERS)
def test_fix_dataFrameColumns_lookedUpByName(_blankDatabases, tmp_path, algorithm):
    """The utility miners efimParallel, HDSHUIM, SHUIM, TKSHUIM and parallelRHUIM, and the fuzzy FPPFPMiner and
    FPPFPTwoPhase, read the columns of a DataFrame by position: with the columns Transactions, Utilities and UtilitySum
    efimParallel returned 2 wrong patterns instead of 7, and SHUIM given the three columns of the table of
    databases.rst raised IndexError. They now look the columns up by name, as EFIM does, read a DataFrame whose value
    columns have other names by position, and raise ValueError for a DataFrame that lacks a column."""
    key = ".".join(algorithm.split(".")[-2:])
    entry = _frameEntry(algorithm)
    path = _blankDatabases / (entry.kind + ".txt")
    frame = _frameOfExample(entry.kind, path, _FRAME_SECTIONS[entry.kind])
    expected = _frameRun(algorithm, _blankDatabases, tmp_path, str(path))
    assert expected
    leading = [name for name in ("TS", "Transactions") if name in frame.columns]
    values = [name for name in frame.columns if name not in leading]
    # the value columns in reverse order are found by their names
    assert _frameRun(algorithm, _blankDatabases, tmp_path, frame[leading + values[::-1]]) == expected
    # value columns of other names are read by position
    renamed = frame.rename(columns={name: "column%d" % i for i, name in enumerate(values)})
    assert _frameRun(algorithm, _blankDatabases, tmp_path, renamed) == expected
    # a column that is missing is named in the message
    with pytest.raises(ValueError, match=r"the DataFrame has no column '%s'" % values[0]):
        _frameRun(algorithm, _blankDatabases, tmp_path, frame.drop(columns=[values[0]]))
    if key == "SHUIM.SHUIM":                    # the probable maximum utilities are needed
        with pytest.raises(ValueError, match=r"the DataFrame has no column 'PMUs'"):
            _frameRun(algorithm, _blankDatabases, tmp_path, frame.drop(columns=["PMUs"]))
    if key == "TKSHUIM.TKSHUIM":                # the probable maximum utilities may be left out
        assert _frameRun(algorithm, _blankDatabases, tmp_path, frame.drop(columns=["PMUs"]))


@pytest.mark.parametrize("key", ["gPFMinerBit", "gPPMiner"])
def test_fix_GPUTemporalMiners_whiteSpaceLines(monkeypatch, tmp_path, key):
    """gPFMinerBit and gPPMiner read a line of white space as the token '   ', which raised ValueError as a timestamp;
    such lines, and white-space tokens, are now skipped, as by the other temporal miners."""
    cls, family = _shimForTimestampFixes(monkeypatch, key)
    db = [(1, ["a", "b"]), (2, ["a"]), (3, ["a", "b"]), (4, ["b"])]
    a, b = {"pf": (2, 2), "pp": (1, 1)}[family]
    expected = _runForTimestampFixes(cls, family, db, a, b, None, tmp_path)
    assert expected
    path = tmp_path / "spaces.txt"
    path.write_text("1\ta\tb\n   \n2\ta\t \n\t\n3\ta\tb\n4\tb\n")
    miner = _quietForGpuFixes(cls(str(path), a, b))
    got = {frozenset(x for x in k.split("\t") if x) if isinstance(k, str) else frozenset(k): v
           for k, v in miner.getPatterns().items()}
    assert set(got) == set(expected)


def test_fix_cuFCPGrowth_keysOfFCPGrowth(monkeypatch, tmp_path):
    """The keys of cuFCPGrowth were tuples of (item, region) pairs, such as (('a', 'M'),), whereas FCPGrowth writes
    the fuzzy items item.region of a pattern joined by a tab, in ascending order of their fuzzy supports; both now
    give the same key to a pattern, and save() and getPatternsAsDataFrame() write it."""
    import random
    import pandas as pd
    from PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth import FCPGrowth
    cls = _fuzzyShimForFixes(monkeypatch, "PAMI.fuzzyCorrelatedPattern.cuda.cuFCPGrowth")
    rng = random.Random(4)
    compared = 0
    for _ in range(60):
        items = "abcde"[:rng.randint(1, 5)]
        T = [rng.sample(items, rng.randint(1, len(items))) for _ in range(rng.randint(1, 9))]
        db = pd.DataFrame({"Transactions": T, "fuzzyValues": [[rng.randint(1, 11) for _ in t] for t in T]})
        arguments = (rng.choice([1, 2, 0.3]), rng.choice([0.1, 0.4, 0.6]))
        gpu = _quietForGpuFixes(cls(db, *arguments)).getPatterns()
        cpu = _quietForGpuFixes(FCPGrowth(db, *arguments)).getPatterns()
        assert all(isinstance(key, str) for key in gpu)
        # a pattern found by both has the same key; a ratio equal to minAllConf by definition, which the GPU miner
        # decides exactly, may be missed by FCPGrowth
        byItems = {frozenset(key.split("\t")): key for key in cpu}
        for key in gpu:
            if frozenset(key.split("\t")) in byItems:
                assert byItems[frozenset(key.split("\t"))] == key
                compared += 1
    assert compared > 100
    # b.L (fuzzy support 1.2) precedes a.L (2.0)
    db = pd.DataFrame({"Transactions": [["a", "b"]] * 2, "fuzzyValues": [[1, 3]] * 2})
    miner = _quietForGpuFixes(cls(db, 1, 1e-9))
    assert set(miner.getPatterns()) == {"a.L", "b.L", "b.L\ta.L"} == set(_quietForGpuFixes(FCPGrowth(db, 1, 1e-9))
                                                                         .getPatterns())
    assert set(miner.getPatternsAsDataFrame()["Patterns"]) == set(miner.getPatterns())
    miner.save(str(tmp_path / "patterns.txt"))
    assert {line.split(":")[0] for line in (tmp_path / "patterns.txt").read_text().splitlines()} == \
        set(miner.getPatterns())


@pytest.mark.parametrize("module, name, arguments", [
    ("PAMI.frequentPattern.basic.FPGrowth", "FPGrowth", (1,)),
    ("PAMI.frequentPattern.closed.CHARM", "CHARM", (1,)),
    ("PAMI.frequentPattern.maximal.MaxMiner", "MaxMiner", (1,)),
    ("PAMI.correlatedPattern.basic.CoMine", "CoMine", (1, 0.3)),
    ("PAMI.coveragePattern.basic.CMine", "CMine", (0.3, 0.5, 0.5)),
    ("PAMI.relativeFrequentPattern.basic.RSFPGrowth", "RSFPGrowth", (1, 0.3))])
def test_fix_sharedReader_listCellsWithoutTransactions(module, name, arguments):
    # a frame of several columns without Transactions whose cells hold lists was read as one item per cell, the
    # lists and the weights becoming items; the shared reader now names the missing column
    import importlib
    import pandas as pd
    cls = getattr(importlib.import_module(module), name)
    items = [["a", "b"], ["a"], ["b", "c"], ["a", "c"]]
    with pytest.raises(ValueError, match=r"%s: the DataFrame has no column 'Transactions'; it has \['Items', "
                                         r"'Weight'\]" % name):
        cls(pd.DataFrame({"Items": items, "Weight": [1, 2, 3, 4]}), *arguments).mine()
    # the layouts of origin/main still give the patterns of the file
    expected = _quietForGpuFixes(cls(pd.DataFrame({"Transactions": items}), *arguments)).getPatterns()
    cells = pd.DataFrame([row + [None] * (2 - len(row)) for row in items], columns=["i1", "i2"])
    for frame in (pd.DataFrame({"Items": items}), cells, pd.DataFrame([row + [None] * (2 - len(row))
                                                                        for row in items]),
                  pd.DataFrame({"Transactions": items, "Weight": [1, 2, 3, 4]})):
        assert _quietForGpuFixes(cls(frame, *arguments)).getPatterns() == expected


def test_fix_checkColumns_transactionsWithoutTimestamp():
    # a frame of several columns that has Transactions but no timestamp was accepted and read as "items:weight"
    import pandas as pd
    from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth
    frame = pd.DataFrame({"Transactions": ["5\t6", "5\t6", "5", "6\t7", "5\t6"], "weight": [1] * 5})
    with pytest.raises(ValueError, match=r"PFPGrowth: the DataFrame has no column 'TS' \(or 'Timestamp' or "
                                         r"'Timestamps', in any case\); it has \['Transactions', 'weight'\]"):
        PFPGrowth(frame, 1, 5).mine()
    # a single column of whole lines and integer-named cells (one item per cell) are still accepted
    lines = _quietForGpuFixes(PFPGrowth(pd.DataFrame({"Transactions": ["1\t5\t6", "2\t5\t6", "3\t5"]}), 1, 5))
    assert lines.getPatterns() == {"5": [3, 1], "6": [2, 1], "6\t5": [2, 1]}
    cells = _quietForGpuFixes(PFPGrowth(pd.DataFrame([[1, "5", "6"], [2, "5", "6"], [3, "5", None]]), 1, 5))
    assert cells.getPatterns() == lines.getPatterns()


def test_fix_sectionColumns_namedColumnsKeepTheirNames():
    # explicitly named TS and Transactions columns were renamed by position when a value column had another name
    import pandas as pd
    from PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPMiner import FPPFPMiner
    from PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPTwoPhase import FPPFPTwoPhase
    from PAMI.relativeHighUtilityPattern.parallel.parallelRHUIM import efimParallel
    from PAMI import _databaseIO
    frame = pd.DataFrame({"Transactions": [["a.L", "b.H"], ["a.L"], ["a.L", "b.H"]], "TS": [1, 2, 3],
                          "degrees": [[0.8, 0.3], [0.6], [0.8, 0.2]]})
    for cls in (FPPFPMiner, FPPFPTwoPhase):
        assert _quietForGpuFixes(cls(frame, 1, 1, 2)).getPatterns() == {"a.L": [2.2, 2]}       # as on origin/main
    # Transactions stands where Utilities would be read by position: an error, not Transactions read as utilities
    utility = pd.DataFrame({"utils": [[2, 3], [1]], "tu": [5, 1], "Transactions": [["a", "b"], ["a"]]})
    with pytest.raises(ValueError, match=r"efimParallel: the DataFrame has no columns 'UtilitySum' and "
                                         r"'Utilities'; it has \['utils', 'tu', 'Transactions'\]"):
        efimParallel(utility, 1, 0.1).mine()
    # an extra column is not taken for a missing one that is at another position
    extra = pd.DataFrame({"id": [1], "Transactions": [["a"]], "UtilitySum": [2], "Utilities": [[2]]})
    with pytest.raises(ValueError, match="no column 'PMUs'"):
        _databaseIO.sectionColumns(extra, "SHUIM", "utility", _databaseIO.UTILITY + ("PMUs",))
    # the columns not found by name are read by position when no named column stands in their place
    positional = _databaseIO.sectionColumns(pd.DataFrame([[["a"], 2, [2]]], columns=["Transactions", "tu", "u"]),
                                            "EFIM", "utility", _databaseIO.UTILITY)
    assert list(positional.columns) == ["Transactions", "UtilitySum", "Utilities"]


def test_fix_missingColumnsMessage_namesTimestamps():
    # every name of the timestamp column that openDatabase accepts is named, with "in any case"
    import pandas as pd
    from PAMI import _databaseIO
    with pytest.raises(ValueError) as error:
        _databaseIO.checkColumns(pd.DataFrame({"Items": [["a"]], "x": [1]}), "PFPGrowth", "temporal")
    assert "no columns 'TS' (or 'Timestamp' or 'Timestamps', in any case) and 'Transactions'" in str(error.value)
    assert _databaseIO.findColumn(pd.DataFrame({"TIMESTAMPS": [1]}), _databaseIO.TIMESTAMP) == "TIMESTAMPS"


def test_fix_openDatabase_fileWithListCellsWithoutTransactions(tmp_path):
    # a parquet or json file of several columns without Transactions whose cells hold lists gave the line
    # "['a' 'b']\t5\t[2 3]"; it is now an error that names the missing column
    import json
    import pandas as pd
    from PAMI import _databaseIO
    pytest.importorskip("pyarrow")
    frame = pd.DataFrame({"Items": [["a", "b"]], "UtilitySum": [5], "Utilities": [[2, 3]]})
    frame.to_parquet(tmp_path / "u.parquet")
    (tmp_path / "u.jsonl").write_text(json.dumps({"Items": ["a", "b"], "UtilitySum": 5, "Utilities": [2, 3]}))
    for name in ("u.parquet", "u.jsonl"):
        with pytest.raises(ValueError, match=r"has no column 'Transactions' \(or 'Patterns', in any case\); it has "
                                             r"\['Items', 'UtilitySum', 'Utilities'\]"):
            _databaseIO.openDatabase(str(tmp_path / name))
    # the layouts that were read correctly are unchanged
    frame.rename(columns={"Items": "Transactions"}).to_parquet(tmp_path / "t.parquet")
    pd.DataFrame({"Items": [["a", "b"]]}).to_parquet(tmp_path / "s.parquet")
    pd.DataFrame({"i1": ["a"], "i2": ["b"]}).to_parquet(tmp_path / "c.parquet")
    assert [_databaseIO.openDatabase(str(tmp_path / name)).read() for name in ("t.parquet", "s.parquet", "c.parquet")] \
        == ["a\tb:5:2\t3\n", "a\tb\n", "a\tb\n"]


def test_fix_numpyStringCells_readAsStrings():
    # cells of numpy.str_, which pandas < 3 keeps from a numpy array of strings, were taken for arrays: a frame of
    # one item per cell raised ValueError, a whole line was split into characters, and a Transactions string was
    # read as one item; they are now read as the str cells are read
    import contextlib
    import io
    import numpy as np
    import pandas as pd
    from PAMI import _databaseIO
    from PAMI.frequentPattern.basic.ECLAT import ECLAT
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth
    rows = [["bread", "milk"], ["bread", "egg"], ["bread", "milk"]]
    cells = pd.DataFrame([[np.str_(item) for item in row] for row in rows], dtype=object)
    lines = pd.DataFrame({"Transactions": [np.str_("\t".join(row)) for row in rows]}, dtype=object)
    expected = {("bread",): 3, ("milk",): 2, ("bread", "milk"): 2}
    for frame in (cells, lines):
        assert type(frame.iat[0, 0]) is np.str_
        for Miner in (FPGrowth, ECLAT):
            with contextlib.redirect_stdout(io.StringIO()):
                miner = Miner(frame, 2)
                miner.mine()
            assert miner.getPatterns() == expected, (Miner.__name__, frame.columns)
    whole = pd.DataFrame({"x": [np.str_("%d\t%s" % (i + 1, "\t".join(row))) for i, row in enumerate(rows)]},
                         dtype=object)
    stamped = pd.DataFrame([[i + 1] + [np.str_(item) for item in row] for i, row in enumerate(rows)], dtype=object)
    for frame in (whole, stamped):
        with contextlib.redirect_stdout(io.StringIO()):
            miner = PFPGrowth(frame, 2, 3)
            miner.mine()
        assert miner.getPatterns() == {"bread": [3, 1], "milk": [2, 2], "milk\tbread": [2, 2]}
    assert not _databaseIO._isListLike(np.str_("ab")) and not _databaseIO._isListLike(np.bytes_(b"ab"))


def test_fix_readTransactionalDatabase_fileNamedInMessage(tmp_path):
    # a parquet or feather file without the column Transactions gave "readTransactionalDatabase: the DataFrame has
    # no column ..."; the message now names the miner and the file
    import pandas as pd
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    pytest.importorskip("pyarrow")
    frame = pd.DataFrame({"tid": [1, 2], "items": [["a", "b"], ["a"]]})
    for name in ("ti.parquet", "ti.feather"):
        path = str(tmp_path / name)
        (frame.to_parquet if name.endswith("parquet") else frame.to_feather)(path)
        with pytest.raises(ValueError) as error:
            FPGrowth(path, 1).mine()
        assert str(error.value).startswith("FPGrowth: the file %r has no column 'Transactions'; it has "
                                           "['tid', 'items']" % path), str(error.value)
        assert "a file without it must have a single column" in str(error.value)


def test_fix_temporalMiners_frameWithoutTimestamps():
    # a single column Transactions of lines without timestamps gave "invalid literal for int() with base 10:
    # 'bread'"; the message now says that each line must begin with an int timestamp, or that a TS column is needed
    import contextlib
    import io
    import pandas as pd
    from PAMI.partialPeriodicPattern.basic.PPPGrowth import PPPGrowth
    from PAMI.periodicFrequentPattern.basic.PFECLAT import PFECLAT
    from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth
    from PAMI.periodicFrequentPattern.basic.PSGrowth import PSGrowth
    noStamps = pd.DataFrame({"Transactions": ["bread\tmilk", "bread\tegg", "bread\tmilk"]})
    stamped = pd.DataFrame({"Transactions": ["1\tbread\tmilk", "2\tbread\tegg", "3\tbread\tmilk"]})
    for Miner in (PFPGrowth, PSGrowth, PPPGrowth, PFECLAT):
        with pytest.raises(ValueError, match=r"^%s: the DataFrame has no timestamp column, .* first value must be an "
                                             r"int timestamp; the line of row 0 begins with 'bread' instead\. .* "
                                             r"column 'TS'" % Miner.__name__):
            with contextlib.redirect_stdout(io.StringIO()):
                Miner(noStamps, 2, 3).mine()
        with contextlib.redirect_stdout(io.StringIO()):
            miner = Miner(stamped, 2, 3)
            miner.mine()
        assert any("bread" in str(pattern) for pattern in miner.getPatterns()), Miner.__name__


def test_fix_uncertainTemporal_messageNamesTimestamps():
    # the note named 'TS' (or 'Timestamp') only, whereas 'Timestamps' is read as well
    import pandas as pd
    from PAMI.uncertainPeriodicFrequentPattern.basic import abstract
    with pytest.raises(ValueError, match=r"may have a column 'TS' \(or 'Timestamp' or 'Timestamps', in any case; "
                                         r"without it the timestamps are 1, 2, \.\.\.\)"):
        abstract._readUncertainTemporalDatabase(pd.DataFrame({"Transactions": [["a"]]}), "\t", "UPFPGrowth")


def test_fix_bitSPADE_deprecationOnStartMine(tmp_path):
    # the deprecation decorator of startMine sat on _recordJoin, so that mine() warned once per joined candidate
    # and startMine() did not warn
    import contextlib
    import io
    import warnings
    from PAMI.sequentialPattern.basic.bitSPADE import bitSPADE
    path = tmp_path / "s.txt"
    path.write_text("a -1 b -1 c -2\na -1 b -1 -2\na -1 c -1 b -2\nb -1 c -2\n")
    for method, expected in (("mine", 0), ("startMine", 1)):
        with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("always")
            miner = bitSPADE(str(path), 2)
            getattr(miner, method)()
        deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert len(deprecations) == expected, (method, [str(w.message) for w in deprecations])
        assert len(miner.getPatterns()) > 3
    assert "'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead." in \
        str(deprecations[0].message)


def test_fix_parallelPFPGrowth_items_are_names(sparkForSparkFixes, tmp_path):
    # the items were read as integers, so that a database of names could not be mined
    from PAMI.periodicFrequentPattern.basic.parallelPFPGrowth import parallelPFPGrowth
    path = tmp_path / "t.txt"
    path.write_text("1\tice cream\tb\n2\tb\tice cream\n3\tb\n")
    miner = parallelPFPGrowth(str(path), 2, 2)
    miner.mine()
    assert {frozenset(k.split("\t")): tuple(v) for k, v in miner.getPatterns().items()} == {
        frozenset(["b"]): (3, 1), frozenset(["ice cream"]): (2, 1), frozenset(["b", "ice cream"]): (2, 1)}
