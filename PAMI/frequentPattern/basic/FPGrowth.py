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
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1] is a proportion of the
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
    keepCandidates : bool or None, default=None
        True keeps the candidates tested by :meth:`mine`, so that :meth:`getCandidatePatterns` can return them,
        and False does not keep them; None, the default, takes the class attribute ``keepCandidates``, which is
        False. Their number, :meth:`getNumberOfCandidates`, is counted in either case.

    Attributes
    ----------
    verbose : bool
        Whether :meth:`mine` prints a message when it ends.
    timeout : float or None
        Time limit of one call of :meth:`mine`, in seconds; None means no limit.
    memoryLimitMB : float or None
        Limit of the resident memory of the process during :meth:`mine`, in mebibytes; None means no limit.
    keepCandidates : bool
        Whether :meth:`getCandidatePatterns` keeps the candidates tested by :meth:`mine` (see
        :meth:`getNumberOfCandidates`).

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("FPGrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``verbose``: True or False.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``seperator`` of save() (use ``sep``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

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

    An FP-tree is a prefix tree whose root is empty and whose every other node stores an item and a count. The
    conditional pattern base of an item :math:`x` with respect to a suffix :math:`S` is the multiset of prefix
    paths of the nodes of :math:`x` in the FP-tree of :math:`S`, each counted as often as its node; its FP-tree is
    the conditional FP-tree of :math:`\{x\} \cup S`. A candidate is a pattern whose support the algorithm
    computes and compares with minSup.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by P. Likhitha and revised by Tarun Sreepada under the supervision of Professor
    Rage Uday Kiran.

    How it works
    ------------
    FP-growth replaces the generation of candidate patterns by a recursive partitioning of the database into
    conditional databases, each stored as an FP-tree. The algorithm has the following steps.

    1. *Support of the items.* One scan of the database counts the support of every item. Since every superset of
       an infrequent item is infrequent, the infrequent items are removed, and the frequent items are encoded as
       integers in decreasing order of support (ties in order of name), so that item 0 is the most frequent.
    2. *Construction of the FP-tree.* Every transaction, reduced to its frequent items and sorted by code, is
       inserted as a path from the root; identical transactions are inserted once with their multiplicity, and
       the count of every node on the path grows by that number. A header table lists the nodes of every item.
       The tree is stored in parallel lists (the item, count and parent of every node), and the children of a
       node, which are needed only while the tree is built, are discarded afterwards.
    3. *Pattern growth.* For every item :math:`x` of the FP-tree of a suffix :math:`S` (initially empty), the
       pattern :math:`\{x\} \cup S` is frequent, and its support is the sum of the counts of the nodes of
       :math:`x`. The prefix paths of these nodes form the conditional pattern base of :math:`x`, in which the
       local support of every item :math:`y` equals :math:`sup(\{y, x\} \cup S)`. Each such item is a candidate;
       the items whose local support is below minSup are removed, since no frequent pattern contains them together
       with :math:`\{x\} \cup S`, and the remaining paths form the conditional FP-tree of :math:`\{x\} \cup S`,
       which is mined recursively.
    4. *Single paths.* When a conditional FP-tree is one path, every combination of its nodes, together with the
       suffix, is a frequent pattern whose support is the count of its deepest node, since the counts do not
       increase along a path; these patterns are output without further recursion.
    5. *Termination.* A branch ends when a conditional pattern base has no locally frequent item. The patterns are
       decoded into item names, listed in decreasing order of support, and returned by :meth:`getPatterns`.

    *Invariant.* Every path of a (conditional) FP-tree lists its items in increasing code, that is, in decreasing
    support, and the count of a node is the number of transactions of the conditional database whose prefix is the
    path from the root to the node. The conditional FP-tree of a suffix :math:`S` therefore holds only items that
    precede the items of :math:`S`, which implies that every frequent pattern is generated exactly once, in the
    branch of its least frequent item.

    *Running example* (the database of the Examples, minSup = 3). The first scan gives the supports bread 5,
    milk 4, butter 3 and jam 1, so jam is removed and bread, milk and butter receive the codes 0, 1 and 2. The
    FP-tree has the path bread:5, milk:4, butter:2 and a second branch bread:5, butter:1. The conditional pattern
    base of milk is {bread:4}, which yields (bread, milk) with support 4. The conditional pattern base of butter is
    {(bread, milk):2, (bread):1}; the local support of milk, 2, is below minSup, so only bread is kept, which yields
    (bread, butter) with support 3. The candidates are the four items, (bread, milk), (bread, butter) and
    (milk, butter), so :meth:`getNumberOfCandidates` returns 7, and five frequent patterns are found.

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
