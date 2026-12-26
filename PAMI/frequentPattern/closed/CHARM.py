"""CHARM: closed frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`CHARM`.
"""

__copyright__ = """
Copyright (C)  2021 Rage Uday Kiran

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


from operator import itemgetter as _itemgetter
from typing import Callable, Dict, List, Tuple

from PAMI.frequentPattern import _tidsets
from PAMI.frequentPattern._miner import (EncodedDatabase, FrequentPatternMiner, Pattern, TextSaveMixin,
                                         runFromCommandLine)

_bySupport = _itemgetter(2)


class _VerticalDatabase(EncodedDatabase):
    """A transactional database encoded straight into the tid-lists of its frequent items.

    The items are encoded as in :class:`~PAMI.frequentPattern._miner.EncodedDatabase` (item ``0`` is the most
    frequent one, ties are ordered by name), but the database is stored vertically: ``tidLists[i]`` lists, in
    increasing order, the indices of the transactions that contain item ``i``. The encoded transactions are not
    built, so ``transactions`` is empty. It is shared by the miners that search over tid-sets (CHARM, GenMax and
    MaxMiner).

    Attributes
    ----------
    tidLists : list of list of int
        The indices of the transactions of every frequent item.
    allItems : list of str
        Every item of the database, frequent or not, in the order of its first occurrence.
    """

    __slots__ = ('tidLists',)

    def __init__(self, database, minSup: float) -> None:          # pylint: disable=super-init-not-called
        tids: Dict[str, List[int]] = {}
        get = tids.get
        for index, transaction in enumerate(database):
            for item in transaction:
                tidList = get(item)
                if tidList is None:
                    tids[item] = [index]
                else:
                    tidList.append(index)
        frequent = sorted((item for item, tidList in tids.items() if len(tidList) >= minSup),
                          key=lambda item: (-len(tids[item]), item))
        self.names: List[str] = frequent
        self.supports: List[int] = [len(tids[item]) for item in frequent]
        self.tidLists: List[List[int]] = [tids[item] for item in frequent]
        self.allItems: List[str] = list(tids)
        self.numberOfTransactions: int = len(database)
        self.transactions: list = []

    def tidsets(self) -> Tuple[list, Callable, bool]:
        """Return the tid-set of every item, the function that gives the size of a tid-set, and whether the
        tid-sets are bitsets; the tid-lists are released.

        The tid-sets are Python sets or integer bitsets, whichever
        :func:`PAMI.frequentPattern._tidsets.preferBitsets` expects to be faster for the database; both give the
        same patterns.
        """
        n = self.numberOfTransactions
        bitsets = _tidsets.preferBitsets(self.supports, n)
        vertical, size = _tidsets.vertical(dict(enumerate(self.tidLists)), n, bitsets)
        self.tidLists = []
        return [vertical[x] for x in range(len(self.supports))], size, bitsets


class CHARM(TextSaveMixin, FrequentPatternMiner):
    r"""Closed frequent pattern mining with the CHARM algorithm.

    CHARM (Closed Association Rule Mining) [1]_ discovers the complete set of closed frequent patterns in a
    transactional database, the frequent patterns that have no proper superset with the same support. It searches
    the itemset-tidset tree depth first, as ECLAT does, but joins two nodes whose tid-sets are equal or nested
    into one node instead of enumerating their combinations, so that most non-closed patterns are never generated.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame with a column ``Transactions``
        whose values are lists of items (or strings of items separated by ``sep``). A text file holds one
        transaction per line, its items separated by ``sep``. The format of a file (csv, tsv, txt, parquet, feather,
        json, jsonl or xlsx) is detected from its extension; any other extension is read as text.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1] is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of a text file. The items of a pattern in :meth:`getPatterns` are always
        separated by a tab, and by a space in :meth:`getPatternsAsDataFrame`.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("CHARM", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``verbose``: True or False.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    MaxFPGrowth : Maximal frequent patterns, a smaller summary without the supports of the subsets.
    ECLAT : All frequent patterns by depth-first search over tid-sets.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended. A frequent pattern :math:`X` is closed if no proper superset :math:`Y \supset X` has
    :math:`sup(Y) = sup(X)`. The closed frequent patterns and their supports determine the support of every frequent
    pattern, since :math:`sup(X)` is the largest support of a closed pattern that contains :math:`X`.

    The tid-set of a pattern :math:`X`, :math:`t(X)`, is the set of the indices of the transactions that contain
    :math:`X`, so that :math:`sup(X) = |t(X)|` and :math:`t(X \cup Y) = t(X) \cap t(Y)`. In the itemset-tidset
    tree, a node is a pair :math:`(X, t(X))`, and the equivalence class of a prefix :math:`P` is the set of the
    nodes whose patterns extend :math:`P` by one item. A candidate is a pattern whose support the algorithm
    computes and compares with minSup: every single item and every pair of nodes that is combined.
    :meth:`getNumberOfCandidates` counts the candidates, and :meth:`getCandidatePatterns` returns them when
    ``keepCandidates`` is set.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by P. Likhitha and revised by Tarun Sreepada under the supervision of Professor
    Rage Uday Kiran.

    How it works
    ------------
    CHARM searches the itemset-tidset tree depth first and uses the relation between the tid-sets of two nodes to
    merge items into a pattern, so that the closure of a pattern is built during the search rather than tested
    afterwards. The algorithm has the following steps.

    1. *Vertical database.* One scan encodes the database straight into the tid-lists of the frequent items,
       without building encoded transactions; the infrequent items are removed, since no superset of an infrequent
       item is frequent, and the frequent items are encoded as integers in decreasing order of support. The
       tid-sets are stored as Python sets or as integer bitsets, whichever is expected to be faster for the
       database; both give the same patterns.
    2. *Combination of nodes.* The nodes of an equivalence class are kept in increasing order of support, and node
       :math:`X` is combined with each later node :math:`Y`; the candidate :math:`X \cup Y` has the tid-set
       :math:`t(X) \cap t(Y)` and is discarded if its support is below minSup. Otherwise the four properties of
       CHARM apply:

       a. if :math:`t(X) = t(Y)`, item :math:`Y` joins the pattern of :math:`X` and node :math:`Y` is removed,
          since every pattern that contains one of them has the same tid-set with the other added;
       b. if :math:`t(X) \subset t(Y)`, item :math:`Y` joins the pattern of :math:`X`, since every transaction of
          :math:`X` contains :math:`Y`;
       c. if :math:`t(X) \supset t(Y)`, node :math:`Y` would be removed and :math:`X \cup Y` would become a node of
          the class of :math:`X`; the order by increasing support excludes this case;
       d. otherwise, :math:`X \cup Y` becomes a node of the equivalence class of :math:`X`.

    3. *Recursion.* The new class of :math:`X`, sorted by increasing support, is mined recursively before the
       pattern of :math:`X` is considered for output.
    4. *Closure test.* After its class has been mined, the pattern of :math:`X` is saved unless a pattern saved
       earlier with the same support contains it. The saved patterns are hashed on the sum (or the hash) of their
       tid-sets, so that the test compares only patterns that may have equal tid-sets, and each is stored as an
       integer bitmask of its items, which makes the test a single ``&`` per saved pattern.
    5. *Termination.* The search ends when every class has been mined. The items of a reported pattern are in
       decreasing order of support, and :meth:`getPatterns` returns the complete set of closed frequent patterns.

    *Invariant.* Within an equivalence class with prefix :math:`P`, the tid-set stored with a node
    :math:`P \cup \{x\}` is :math:`t(P \cup \{x\})`, and the nodes are in increasing order of support. Hence, when
    the pattern of node :math:`X` is saved, every closed pattern that strictly contains it and was reached through
    an earlier node or through the class of :math:`X` has been saved already, so a non-closed pattern is always
    contained in an earlier saved pattern with the same tid-set and is discarded.

    *Running example* (the database of the Examples, minSup = 3). With the transactions numbered 0 to 4, the nodes
    in increasing order of support are butter {1, 2, 4}, milk {0, 1, 3, 4} and bread {0, 1, 2, 3, 4}. Butter is
    combined with milk, which gives the support 2 and is discarded, and with bread, whose tid-set contains that of
    butter (property b), so the pattern of the node becomes (butter, bread); its class is empty, and
    (bread, butter) is saved with support 3. Milk is combined with bread by the same property and
    (bread, milk) is saved with support 4, and finally (bread) is saved with support 5. The candidates are the four
    items and the three pairs, so :meth:`getNumberOfCandidates` returns 7, and three closed frequent patterns are
    found; butter and milk alone are not closed.

    References
    ----------
    .. [1] M. J. Zaki and C.-J. Hsiao, "CHARM: An efficient algorithm for closed itemset mining," in *Proc. SIAM
       International Conference on Data Mining (SDM)*, 2002, pp. 457-473.
       https://doi.org/10.1137/1.9781611972726.27

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.closed.CHARM import CHARM
    >>> miner = CHARM(db, minSup=3)
    >>> miner.mine()
    Closed Frequent patterns were generated successfully using CHARM algorithm
    >>> sorted(miner.getPatterns().items())
    [('bread\t', 5), ('bread\tbutter\t', 3), ('bread\tmilk\t', 4)]

    The frequent pattern ``butter`` is not closed, since ``bread butter`` has the same support.

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("patterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (3, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the
    closed frequent patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.frequentPattern.closed.CHARM inputFile outputFile minSup [sep]
    """

    _name = 'CHARM'
    _message = 'Closed Frequent patterns were generated successfully using CHARM algorithm'
    _keyStyle = 'tab+'
    _frameSep = ' '
    _resultsTitle = 'Total number of Closed Frequent Patterns'

    def _encode(self, transactions: List[List[str]], threshold) -> _VerticalDatabase:
        database = _VerticalDatabase(transactions, threshold)
        return database

    def _search(self, database: _VerticalDatabase, minSup: float) -> List[Tuple[Pattern, int]]:
        tidsets, size, bitsets = database.tidsets()
        supports = database.supports
        # increasing support is decreasing code
        nodes = [(x, tidsets[x], supports[x]) for x in range(len(supports) - 1, -1, -1)]
        del tidsets
        found: List[Tuple[Pattern, int]] = []
        self._extend([], 0, nodes, minSup, size, hash if bitsets else sum, {}, found)
        return found

    def _extend(self, prefix: List[int], prefixMask: int, nodes: list, minSup: float, size: Callable,
                tidsetKey: Callable, closedSets: Dict[int, List[Tuple[int, int]]], found: list) -> None:
        """The CHARM-EXTEND step: mine the equivalence class of ``prefix`` and save its closed patterns.

        Parameters
        ----------
        prefix : list of int
            The items shared by the patterns of the class.
        prefixMask : int
            The bitmask of ``prefix``: bit ``x`` is one if item ``x`` is in ``prefix``.
        nodes : list of (int, tid-set, int)
            The nodes of the class as (item, tid-set of ``prefix`` and the item, support), in increasing order of
            support.
        minSup : int or float
            Minimum support, as a number of transactions.
        size : callable
            Gives the number of transactions of a tid-set.
        tidsetKey : callable
            Gives the hash key of a tid-set: equal tid-sets have equal keys.
        closedSets : dict
            Maps the key of a tid-set to the (bitmask, support) of the closed patterns saved with it.
        found : list
            Receives the closed patterns, as (encoded items, support).
        """
        candidate = self._candidate
        count = len(nodes)
        removed = [False] * count
        for i in range(count):
            if removed[i]:
                continue
            x, tidsX, supportX = nodes[i]
            pattern = prefix + [x]
            mask = prefixMask | (1 << x)
            children = []
            for j in range(i + 1, count):
                if removed[j]:
                    continue
                y, tidsY, supportY = nodes[j]
                candidate(tuple(pattern) + (y,))
                tidsXY = tidsX & tidsY
                supportXY = size(tidsXY)
                if supportXY < minSup:
                    continue
                if supportXY == supportX:          # t(X) is a subset of t(Y): properties 1 and 2
                    pattern.append(y)
                    mask |= 1 << y
                    if supportXY == supportY:      # t(X) = t(Y): property 1
                        removed[j] = True
                else:                              # property 4
                    children.append((y, tidsXY, supportXY))
            if children:
                children.sort(key=_bySupport)
                self._extend(pattern, mask, children, minSup, size, tidsetKey, closedSets, found)
            bucket = closedSets.setdefault(tidsetKey(tidsX), [])
            for other, support in bucket:
                if support == supportX and other & mask == mask:
                    break                          # an earlier closed pattern with the same tid-set contains it
            else:
                bucket.append((mask, supportX))
                found.append((tuple(sorted(pattern)), supportX))


if __name__ == "__main__":
    runFromCommandLine(CHARM, 'PAMI.frequentPattern.closed.CHARM')
