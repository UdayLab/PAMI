"""FPGrowth: frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`FPGrowth`.
"""

__copyright__ = """
Copyright (C)  2026 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU General Public License for more details.

     You should have received a copy of the GNU General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""


from typing import Dict, List, Tuple

from PAMI.frequentPattern._miner import EncodedDatabase, FrequentPatternMiner, Pattern, runFromCommandLine
from itertools import combinations as _combinations


class _Tree:
    """An FP-tree stored in parallel lists; node 0 is the root.

    Attributes
    ----------
    item, count, parent : list of int
        Item, count and parent of every node.
    nodes : dict of int to list of int
        The nodes of every item (the header table).
    """

    __slots__ = ('item', 'count', 'parent', 'nodes')

    def __init__(self, paths) -> None:
        item, count, parent = [-1], [0], [-1]
        children: List[Dict[int, int]] = [{}]
        nodes: Dict[int, List[int]] = {}
        for path, c in paths:
            node = 0
            for x in path:
                child = children[node].get(x)
                if child is None:
                    child = len(item)
                    item.append(x)
                    count.append(0)
                    parent.append(node)
                    children.append({})
                    children[node][x] = child
                    nodes.setdefault(x, []).append(child)
                count[child] += c
                node = child
        self.item, self.count, self.parent, self.nodes = item, count, parent, nodes

    def singlePath(self) -> bool:
        """True if the tree is one path from the root, i.e. every item has one node and the nodes form a chain."""
        return all(len(n) == 1 for n in self.nodes.values()) and all(p == i - 1 for i, p in enumerate(self.parent) if i)


class FPGrowth(FrequentPatternMiner):
    r"""Frequent pattern mining with the frequent-pattern growth (FP-growth) algorithm.

    FP-growth [1]_ discovers the complete set of frequent patterns in a transactional database without generating
    candidate patterns. It compresses the database into a prefix tree, the frequent-pattern tree (FP-tree), in
    which each path stores the frequent items of one or more transactions in descending order of support. The
    patterns are then grown recursively from the conditional FP-tree of each item, so that the database is
    scanned only twice and no support is counted for a candidate that does not occur.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame. The format of a file (csv, tsv,
        txt, parquet, feather, json, jsonl or xlsx) is detected from its extension; any other extension is read as
        text.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1) is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of a text file, and of the items of a pattern in the output.
    verbose : bool, default=True
        Print a message when mining ends; False mines silently.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    Apriori : Level-wise candidate generation and test.
    ECLAT : Depth-first search over tid-sets.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    The first scan counts the support of every item; the second inserts the frequent items of each transaction
    into the FP-tree. The conditional FP-tree of an item is built from the prefix paths of its nodes, and the
    recursion stops when a conditional tree is a single path, whose patterns are all combinations of its nodes.
    No candidates are generated level by level; :meth:`getNumberOfCandidates` counts the patterns whose support
    is tested, namely every item of the database and every item of every conditional pattern base.

    *Implementation.* Items are encoded as integers in decreasing order of support, and a tree is stored in
    parallel lists (item, count and parent of each node) instead of one object per node; the children of a node
    are needed only while the tree is built and are then discarded. The items of a pattern are listed in
    decreasing order of support, the order of the FP-tree.

    *Invariant.* Every path of a (conditional) FP-tree lists its items in increasing code, that is, in decreasing
    support, and the count of a node is the number of transactions (of the conditional database) whose prefix is
    the path from the root to the node. Hence the support of a pattern :math:`X \cup \{x\}`, where :math:`X` is
    the suffix of the current conditional tree, is the sum of the counts of the nodes of :math:`x` in that tree.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by P. Likhitha and revised by Tarun Sreepada under the supervision of Professor
    Rage Uday Kiran.

    References
    ----------
    .. [1] J. Han, J. Pei, Y. Yin and R. Mao, "Mining frequent patterns without candidate generation: a
       frequent-pattern tree approach," *Data Mining and Knowledge Discovery*, vol. 8, pp. 53-87, 2004.
       https://doi.org/10.1023/B:DAMI.0000005258.31418.83

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    >>> miner = FPGrowth(db, minSup=3)
    >>> miner.mine()
    Frequent patterns were generated successfully using frequentPatternGrowth algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    ('bread',) 5
    ('bread', 'butter') 3
    ('bread', 'milk') 4
    ('butter',) 3
    ('milk',) 4

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("frequentPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (5, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to
    ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.frequentPattern.basic.FPGrowth inputFile outputFile minSup [sep]
    """


    _name = 'frequentPatternGrowth'

    def _search(self, database: EncodedDatabase, minSup: float) -> List[Tuple[Pattern, int]]:
        found: List[Tuple[Pattern, int]] = [((i,), s) for i, s in enumerate(database.supports)]
        counts: Dict[Tuple[int, ...], int] = {}
        for t in database.transactions:                     # identical transactions share one insertion
            counts[t] = counts.get(t, 0) + 1
        self._grow(_Tree(counts.items()), (), minSup, found, top=True)
        return found

    def _grow(self, tree: _Tree, suffix: Pattern, minSup: float, found: list, top: bool = False) -> None:
        """Add to ``found`` every frequent pattern ``P + suffix`` of the conditional tree of ``suffix``.

        At the top level, the patterns of one item were added already by :meth:`_search`.
        """
        item, count, parent = tree.item, tree.count, tree.parent
        if not top and tree.singlePath():
            # every combination of the nodes of a single path is a pattern; its support is the count of its
            # deepest node, since the counts decrease along the path
            chain = list(range(1, len(item)))
            for r in range(1, len(chain) + 1):
                for nodes in _combinations(chain, r):
                    found.append((tuple(item[n] for n in nodes) + suffix, count[nodes[-1]]))
            return
        for x, nodes in tree.nodes.items():
            pattern = (x,) + suffix
            if not top:
                found.append((pattern, sum(count[n] for n in nodes)))
            # the conditional pattern base of x: the prefix path of every node of x, with the count of the node
            base: List[Tuple[List[int], int]] = []
            local: Dict[int, int] = {}
            for n in nodes:
                c = count[n]
                path = []
                p = parent[n]
                while p > 0:
                    y = item[p]
                    path.append(y)
                    local[y] = local.get(y, 0) + c
                    p = parent[p]
                if path:
                    base.append((path, c))
            # the support of every item of the base is computed and tested: each is a candidate y + pattern
            self._candidatePatterns.count += len(local)
            if self._keepEncoded is not None:          # path items are ancestors, so they precede x in code order
                self._keepEncoded.extend((y,) + pattern for y in local)
            keep = {y for y, s in local.items() if s >= minSup}
            if not keep:
                continue
            # a prefix path lists its items from the node upwards: reversed, they are in increasing code
            conditional = _Tree(([y for y in reversed(path) if y in keep], c) for path, c in base)
            self._grow(conditional, pattern, minSup, found)


if __name__ == "__main__":
    runFromCommandLine(FPGrowth, 'PAMI.frequentPattern.basic.FPGrowth')
