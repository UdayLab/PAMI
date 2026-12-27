"""FSPGrowth: geo-referenced frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`FSPGrowth`; :class:`SpatialFPGrowth` is its former name.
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
     Copyright (C)  2021 Rage Uday Kiran

"""

from PAMI.georeferencedFrequentPattern.basic import abstract as _ab
from typing import List, Dict, Union
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


class _FPNode:
    """
    A compact node of the FP-tree used by the optimized mining engine.

    :Attributes:

        item : int or str
            The item stored at this node.
        parent : _FPNode
            Pointer to the parent node, used to walk prefix paths upward
            when building conditional pattern bases.
        count : int
            Support (weight) accumulated at this node.
        children : dict
            Mapping of child-item -> child node.
        node_link : _FPNode
            Link to the next node holding the same item, forming the
            header-table chain for this item.
    """

    __slots__ = ("item", "parent", "count", "children", "node_link")

    def __init__(self, item, parent):
        self.item = item
        self.parent = parent
        self.count = 0
        self.children = {}
        self.node_link = None


from PAMI._candidatePatterns import CandidatePatternsMixin


class FSPGrowth(CandidatePatternsMixin, _ab._spatialFrequentPatterns):
    r"""Geo-referenced frequent pattern mining with the frequent spatial pattern growth (FSP-growth) algorithm.

    FSP-growth [1]_ discovers the complete set of geo-referenced frequent patterns (GFPs) in a transactional
    database whose items are spatial objects, given a neighbourhood file that lists the neighbours of every
    item. A GFP is a set of pairwise neighbouring items whose support reaches minSup. FSP-growth extends
    FP-growth: the database is compressed into a frequent-pattern tree (FP-tree), and the patterns are grown from
    conditional pattern bases, in which only the common neighbours of the current prefix are kept, so that no
    candidate pattern with a pair of non-neighbouring items is ever counted.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame. In a file every line is a
        transaction whose items (e.g. locations such as ``Point(0 0)``) are separated by ``sep``; the format (csv,
        tsv, txt, parquet, feather, json, jsonl or xlsx) is detected from the extension. A data frame has a column
        ``Transactions`` (or ``Patterns``) whose rows are lists of items or strings of items joined by ``sep``.
        Duplicate items of a transaction are removed.
    nFile : str, os.PathLike or pandas.DataFrame
        Neighbourhood file: the name or URL of a file in which every line holds an item followed by its neighbours,
        separated by ``sep``, or a data frame with the columns ``items`` and ``Neighbours`` (a list of the
        neighbours of the item in every row). An item without a line has no neighbours.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1] is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of a text file, and of the items of a pattern in the output.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("FSPGrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``item<sep>neighbour<sep>...``.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    SpatialECLAT : Depth-first search over tid-sets.
    GFPBitDFS : Vertical mining over bit vectors (GeoVert).
    GeoBitGrowth : Pattern growth over neighbourhood-local bitsets.

    Notes
    -----
    Let :math:`I` be a set of items (spatial objects such as the locations ``Point(x y)``), let a transactional
    database :math:`TDB` be a list of transactions, each a subset of :math:`I`, and let :math:`N(i) \subseteq I` be
    the neighbours of item :math:`i` given by the neighbourhood file. The support of a pattern :math:`X \subseteq I`,
    :math:`sup(X)`, is the number of transactions that contain :math:`X`. :math:`X` is a geo-referenced frequent
    pattern (GFP) if :math:`sup(X) \geq minSup` and its items are pairwise neighbours, that is,
    :math:`j \in N(i)` for every two distinct items :math:`i, j \in X`; a single item is a GFP if it is frequent,
    whether or not it has neighbours. Since both conditions are anti-monotone, no superset of a pattern that
    violates either of them is examined.

    The common neighbours of a pattern :math:`P` are :math:`C(P) = \bigcap_{i \in P} (N(i) \cup \{i\})`, the items
    that can be added to :math:`P` without breaking the pairwise neighbourhood. An FP-tree is a prefix tree whose
    root is empty and whose every other node stores an item and a count; the conditional pattern base of an item
    :math:`x` with respect to a prefix :math:`P` is the multiset of the prefix paths of the nodes of :math:`x` in
    the FP-tree of :math:`P`, each weighted by the count of its node.

    Two items are neighbours only if each lists the other (mutual rule), as the definition requires; for an
    asymmetric neighbourhood file a pair that is listed in one direction only is therefore not a pair of neighbours,
    and the patterns equal those of the other miners of the family.

    The original program was written by Yudai Masu under the supervision of Professor Rage Uday Kiran.
    This optimized, API-compatible implementation retains that public interface while replacing the
    internal mining engine.

    How it works
    ------------
    FSP-growth partitions the database recursively into conditional databases, as FP-growth does, and enforces the
    neighbourhood constraint at every level of the recursion, so that a conditional FP-tree never holds an item
    that cannot extend its prefix. The algorithm has the following steps.

    1. *Input.* The transactions are read, duplicate items of a transaction removed, and the neighbourhood file is
       reduced to the pairs of mutual neighbours; every item is its own neighbour.
    2. *Support of the items.* One scan counts the support of every item. The frequent items are ordered by
       descending support, ties broken by name; this order fixes the order of the items in every tree.
    3. *Conditional database.* The recursion receives a weighted conditional database (initially every transaction
       with weight 1) and a prefix :math:`P` (initially empty). It computes the local support of every item, keeps
       the items whose local support reaches minSup and, if :math:`P` is not empty, only those that belong to
       :math:`C(P)`, and inserts the transactions, restricted to the kept items and sorted, into an FP-tree with a
       header table that links the nodes of every item.
    4. *Pattern growth.* For every item :math:`x` of the tree, from the least to the most frequent, the pattern
       :math:`P \cup \{x\}` is output with the local support of :math:`x`. The prefix paths of the nodes of
       :math:`x`, weighted by their counts, form the conditional pattern base of :math:`x`, which is mined
       recursively with the prefix :math:`P \cup \{x\}`.
    5. *Termination.* A branch ends when a conditional pattern base is empty or has no kept item. The patterns are
       joined into strings of item names and returned by :meth:`getPatterns`.

    *Pruning.* An item whose local support in the base of :math:`P` is below minSup is removed, since every pattern
    that contains it and :math:`P` is infrequent; an item outside :math:`C(P)` is removed, since every pattern that
    contains it and :math:`P` has two items that are not neighbours. Both removals are therefore safe.

    *Invariant.* Every item of the FP-tree of a prefix :math:`P` precedes every item of :math:`P` in the order of
    step 2 and belongs to :math:`C(P)`, which implies that every pattern output is pairwise neighbouring and is
    generated exactly once, in the branch of its least frequent item. Unlike FP-growth, the implementation has no
    shortcut for a tree that is a single path.

    *Running example* (the database of the Examples, minSup = 3). The order is Point(0 0):6, Point(0 1):5,
    Point(1 0):5, Point(2 0):4 and Point(5 5):3. The base of Point(5 5) gives the local supports 2 to
    Point(0 0), Point(1 0) and Point(2 0) and 1 to Point(0 1), so no pattern extends it. In the base of Point(2 0),
    Point(0 0) has local support 4, but it is removed, since it is not a neighbour of Point(2 0); this is the
    frequent set {Point(0 0), Point(2 0)} that is not a GFP. The base of Point(1 0) keeps Point(0 0) and Point(0 1),
    both with local support 4, and the base of Point(0 1) within it, {Point(0 0)} with weight 3, gives
    {Point(0 0), Point(0 1), Point(1 0)} with support 3. The base of Point(0 1) gives {Point(0 0), Point(0 1)} with
    support 4, which completes the nine patterns of the Examples.

    References
    ----------
    .. [1] R. U. Kiran, S. Shrivastava, P. Fournier-Viger, K. Zettsu, M. Toyoda and M. Kitsuregawa, "Discovering
       frequent spatial patterns in very large spatiotemporal databases," in *Proc. 28th International
       Conference on Advances in Geographic Information Systems (SIGSPATIAL)*, 2020, pp. 445-448.
       https://doi.org/10.1145/3397536.3422206

    Examples
    --------
    The running example of the geo-referenced frequent-pattern miners has seven transactions over five locations.
    Two locations are neighbours when their Euclidean distance is at most 1.5, so that ``Point(0 0)``,
    ``Point(0 1)`` and ``Point(1 0)`` are pairwise neighbours, ``Point(2 0)`` is a neighbour of ``Point(1 0)`` only, and
    ``Point(5 5)`` has no neighbour. Although ``{Point(0 0), Point(2 0)}`` occurs in four transactions, it is not a
    GFP, since its items are not neighbours.

    >>> import pandas as pd
    >>> A, B, C, F, D = "Point(0 0)", "Point(0 1)", "Point(1 0)", "Point(2 0)", "Point(5 5)"
    >>> db = pd.DataFrame({"Transactions": [
    ...     [A, B, C, F], [A, B, C], [A, B, F], [A, C, F, D], [B, C, D], [A, F, D], [A, B, C]]})
    >>> nb = pd.DataFrame({"items": [A, B, C, F, D],
    ...                    "Neighbours": [[B, C], [A, C], [A, B, F], [C], []]})
    >>> from PAMI.georeferencedFrequentPattern.basic.FSPGrowth import FSPGrowth
    >>> miner = FSPGrowth(db, nb, minSup=3)
    >>> miner.mine()
    Frequent Spatial Patterns successfully generated using FSPGrowth
    >>> patterns = {tuple(sorted(p.split("\t"))): s for p, s in miner.getPatterns().items()}
    >>> for pattern, support in sorted(patterns.items()):
    ...     print(pattern, support)
    ('Point(0 0)',) 6
    ('Point(0 0)', 'Point(0 1)') 4
    ('Point(0 0)', 'Point(0 1)', 'Point(1 0)') 3
    ('Point(0 0)', 'Point(1 0)') 4
    ('Point(0 1)',) 5
    ('Point(0 1)', 'Point(1 0)') 4
    ('Point(1 0)',) 5
    ('Point(2 0)',) 4
    ('Point(5 5)',) 3

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("geoFrequentPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (9, 2)

    From a terminal, the program reads ``inputFile`` and ``neighbourFile``, mines them with ``minSup``
    and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.georeferencedFrequentPattern.basic.FSPGrowth inputFile outputFile neighbourFile minSup [sep]
    """

    _minSup = float()
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _nFile = " "
    _oFile = " "
    _sep = "\t"
    _lno = 0
    _memoryUSS = float()
    _memoryRSS = float()

    def __init__(self, iFile, nFile, minSup, sep="\t"):
        super().__init__(iFile, nFile, minSup, sep)
        self._iFile = iFile
        self._nFile = nFile
        self._minSup = minSup
        self._sep = sep
        self._Database = []
        self._neighbourList = {}
        self._NeighboursMap = {}
        self._fpList = []
        self._finalPatterns = {}
        self._lno = 0
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._startTime = float()
        self._endTime = float()

    def _split_line(self, line):
        """
        Split one input line using the configured separator, stripping empty tokens.

        :param line: A single raw line from the input.
        :type line: str
        :return: List of non-empty, right-stripped tokens.
        :rtype: list
        """
        return [x.rstrip() for x in line.strip().split(self._sep) if x.rstrip()]

    def _dedupe_transaction(self, transaction):
        """
        Remove duplicate items within a transaction while preserving order.

        :param transaction: A single transaction.
        :type transaction: list
        :return: Transaction with duplicate items removed.
        :rtype: list
        """
        return list(dict.fromkeys(transaction))

    def _creatingItemSets(self):
        """
        Read the transactional database into self._Database and set self._lno.
        Accepts a DataFrame, a file path, or a URL.
        """
        self._Database = []
        self._lno = 0

        if isinstance(self._iFile, _ab._pd.DataFrame):
            if self._iFile.empty:
                print("its empty..")
            columns = self._iFile.columns.values.tolist()
            _dbIO.checkColumns(self._iFile, type(self).__name__, 'transactional',
                               columns=(("Transactions", "Patterns"),))
            if "Transactions" in columns:
                raw = self._iFile["Transactions"].tolist()
            else:
                raw = self._iFile["Patterns"].tolist()

            for transaction in raw:
                if isinstance(transaction, str):
                    transaction = self._split_line(transaction)
                elif not isinstance(transaction, list):
                    transaction = list(transaction)
                transaction = [str(x).rstrip() for x in transaction if str(x).rstrip()]
                if transaction:
                    self._Database.append(self._dedupe_transaction(transaction))

            self._lno = len(self._Database)
            return

        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line = line.decode("utf-8")
                    transaction = self._split_line(line)
                    if transaction:
                        self._Database.append(self._dedupe_transaction(transaction))
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            transaction = self._split_line(line)
                            if transaction:
                                self._Database.append(self._dedupe_transaction(transaction))
                except IOError:
                    raise

        self._lno = len(self._Database)

    def _mapNeighbours(self):
        """
        Read the neighbourhood file (see _readNeighbours) and keep in self._NeighboursMap only the pairs of mutual
        neighbours, as the model requires.
        """
        self._readNeighbours()
        self._NeighboursMap = _ab._mutualNeighbours(self._NeighboursMap)

    def _readNeighbours(self):
        """
        Read the neighbourhood file. Maintains the original self._neighbourList (item -> list of neighbours) and an
        internal set-based self._NeighboursMap (item -> set of neighbours including the item itself) used for fast
        intersection during spatial pruning. Accepts a DataFrame, a file path, or a URL.
        """
        self._neighbourList = {}
        self._NeighboursMap = {}

        if isinstance(self._nFile, _ab._pd.DataFrame):
            if self._nFile.empty:
                print("its empty..")
            columns = self._nFile.columns.values.tolist()

            item_col = next((c for c in ("items", "item", "Items", "Item") if c in columns), None)
            neigh_col = next((c for c in ("Neighbours", "neighbors", "NeighboursMap", "neighbours") if c in columns), None)
            _dbIO.checkColumns(self._nFile, type(self).__name__, 'neighbourhood', argument='nFile',
                               columns=(("items", "item", "Items", "Item"),
                                        ("Neighbours", "neighbors", "NeighboursMap", "neighbours")))

            if item_col is not None and neigh_col is not None:
                items = self._nFile[item_col].tolist()
                neighbours = self._nFile[neigh_col].tolist()
                for item, neighs in zip(items, neighbours):
                    item = str(item).rstrip()
                    if isinstance(neighs, str):
                        neigh_set = set(self._split_line(neighs))
                    else:
                        neigh_set = set(str(x).rstrip() for x in neighs if str(x).rstrip())
                    self._neighbourList[item] = list(neigh_set)
                    neigh_set.add(item)
                    self._NeighboursMap[item] = neigh_set
            return

        if isinstance(self._nFile, str):
            if _ab._validators.url(self._nFile):
                data = _dbIO.openUrl(self._nFile, self._sep)
                for line in data:
                    line = line.decode("utf-8")
                    parts = self._split_line(line)
                    if not parts:
                        continue
                    item = parts[0]
                    neigh_set = set(parts[1:])
                    self._neighbourList[item] = list(neigh_set)
                    neigh_set.add(item)
                    self._NeighboursMap[item] = neigh_set
            else:
                try:
                    with _dbIO.openDatabase(self._nFile, self._sep) as f:
                        for line in f:
                            parts = self._split_line(line)
                            if not parts:
                                continue
                            item = parts[0]
                            neigh_set = set(parts[1:])
                            self._neighbourList[item] = list(neigh_set)
                            neigh_set.add(item)
                            self._NeighboursMap[item] = neigh_set
                except IOError:
                    raise

    def _readDatabase(self):
        """
        Backward-compatible wrapper for the original method name. The original FSPGrowth read both the transactional
        database and the neighbourhood file inside _readDatabase(); this preserves that behaviour for callers/tests
        that invoke the method directly.
        """
        self._creatingItemSets()
        self._mapNeighbours()

    def _convert(self, value):
        """
        Convert the user-specified minSup to an absolute count. Integers are treated as counts; floats and decimal
        strings are treated as proportions of the database size.

        :param value: User-specified minSup.
        :type value: int or float or str
        :return: Converted minimum support value.
        :rtype: int or float
        """
        if type(value) is int:
            return int(value)
        if type(value) is float:
            return self._lno * value
        if type(value) is str:
            if "." in value:
                return self._lno * float(value)
            return int(value)
        return value

    def _getFrequentItems(self):
        """
        Count 1-item supports and prepare self._fpList. Retained for compatibility with the original private method;
        the optimized mine() applies the same logic internally.
        """
        item_counts = _ab._defaultdict(int)
        for transaction in self._Database:
            for item in transaction:
                item_counts[item] += 1
        frequent = {item: cnt for item, cnt in item_counts.items() if cnt >= self._minSup}
        self._finalPatterns = dict(frequent)
        self._fpList = sorted(frequent.keys(), key=lambda i: (-frequent[i], i))
        return frequent

    def _sortTransaction(self):
        """
        Sort each transaction according to self._fpList. Retained for compatibility; uses a rank dictionary rather
        than repeated list.index() calls.
        """
        rank = {item: idx for idx, item in enumerate(self._fpList)}
        for idx, transaction in enumerate(self._Database):
            filtered = [item for item in transaction if item in rank]
            filtered.sort(key=lambda item: rank[item])
            self._Database[idx] = filtered

    def _createFPTree(self):
        """
        Compatibility placeholder for the original private method. The optimized implementation builds FP-trees inside
        _mine_fp_growth() because each conditional database has its own header table, so this method is intentionally
        not used by mine().
        """
        return None

    def _get_common_neighbours(self, itemset):
        """
        Return the common neighbour set of all items in itemset (the items that may extend it while keeping every pair
        mutual neighbours).

        :param itemset: Current pattern items.
        :type itemset: tuple or list
        :return: Set of items that are neighbours of every item in itemset.
        :rtype: set
        """
        if not itemset:
            return set()
        iterator = iter(itemset)
        first = next(iterator)
        common = set(self._NeighboursMap.get(first, set()))
        for item in iterator:
            common &= self._NeighboursMap.get(item, set())
            if not common:
                break
        return common

    # ----------------------------------------------------------------------
    # Optimized FP-Growth core with recursive spatial pruning
    # ----------------------------------------------------------------------

    def _mine_fp_growth(self, transactions, min_count, f_order, prefix=()):
        """
        Mine frequent spatial patterns from a weighted conditional database.

        :param transactions: List of (transaction, weight) pairs.
        :type transactions: list
        :param min_count: Absolute minimum support.
        :type min_count: int or float
        :param f_order: Global item -> rank mapping for canonical ordering.
        :type f_order: dict
        :param prefix: Current pattern prefix.
        :type prefix: tuple
        :return: Mapping of canonical pattern tuple -> support.
        :rtype: dict
        """
        item_counts = _ab._defaultdict(int)
        for transaction, weight in transactions:
            for item in transaction:
                item_counts[item] += weight

        # the support of every item of the (conditional) database is computed and tested: each is a candidate
        store = self._candidatePatterns
        if store.patterns is None:
            store.count += len(item_counts)
        elif prefix:
            self._recordCandidates(tuple(sorted(prefix + (item,), key=lambda x: f_order[x])) for item in item_counts)
        else:
            self._recordCandidates((item,) for item in item_counts)

        frequent_items = {
            item: count
            for item, count in item_counts.items()
            if count >= min_count and item in f_order
        }
        if not frequent_items:
            return {}

        # Enforce the spatial constraint during recursion, not only at output time.
        if prefix:
            allowed = self._get_common_neighbours(prefix)
            frequent_items = {item: count for item, count in frequent_items.items() if item in allowed}
            if not frequent_items:
                return {}

        f_list = sorted(frequent_items.keys(), key=lambda item: f_order[item])
        valid_items = set(f_list)

        root = _FPNode(None, None)
        header_table = {item: [frequent_items[item], None, None] for item in f_list}

        for transaction, weight in transactions:
            filtered = sorted(
                (item for item in transaction if item in valid_items),
                key=lambda item: f_order[item],
            )
            if not filtered:
                continue
            node = root
            for item in filtered:
                child = node.children.get(item)
                if child is None:
                    child = _FPNode(item, node)
                    child.count = weight
                    node.children[item] = child
                    if header_table[item][1] is None:
                        header_table[item][1] = child
                        header_table[item][2] = child
                    else:
                        header_table[item][2].node_link = child
                        header_table[item][2] = child
                else:
                    child.count += weight
                node = child

        results = {}
        for item in reversed(f_list):
            new_pattern = prefix + (item,)
            canonical_pattern = tuple(sorted(new_pattern, key=lambda x: f_order[x]))
            results[canonical_pattern] = frequent_items[item]

            conditional_pattern_base = []
            current = header_table[item][1]
            while current is not None:
                path = []
                parent = current.parent
                while parent is not None and parent.item is not None:
                    path.append(parent.item)
                    parent = parent.parent
                if path:
                    conditional_pattern_base.append((path[::-1], current.count))
                current = current.node_link

            if conditional_pattern_base:
                results.update(
                    self._mine_fp_growth(conditional_pattern_base, min_count, f_order, new_pattern)
                )

        return results

    def _pattern_to_key(self, pattern):
        """
        Convert a tuple/list pattern to the tab-joined string key used by getPatterns().

        :param pattern: Pattern as a tuple, list, or string.
        :return: Tab-joined string key.
        :rtype: str
        """
        if isinstance(pattern, str):
            return pattern
        if isinstance(pattern, (tuple, list)):
            return "\t".join(str(x) for x in pattern)
        return str(pattern)

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of geo-referenced frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of geo-referenced frequent patterns from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`.


        Raises
        ------
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        self._resetCandidatePatterns()
        self._startTime = _ab._time.time()
        self._finalPatterns = {}

        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")

        self._creatingItemSets()
        self._minSup = self._convert(self._minSupInput)
        self._mapNeighbours()

        item_counts = _ab._defaultdict(int)
        for transaction in self._Database:
            for item in transaction:
                item_counts[item] += 1

        eligible = {item: count for item, count in item_counts.items() if count >= self._minSup}
        self._fpList = sorted(eligible.keys(), key=lambda item: (-eligible[item], item))
        f_order = {item: rank for rank, item in enumerate(self._fpList)}

        weighted_transactions = [(transaction, 1) for transaction in self._Database]
        mined = self._mine_fp_growth(weighted_transactions, self._minSup, f_order)

        self._finalPatterns = {
            self._pattern_to_key(pattern): support for pattern, support in mined.items()
        }

        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent Spatial Patterns successfully generated using FSPGrowth")

    def getMemoryUSS(self):
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """
        return self._memoryUSS

    def getMemoryRSS(self):
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """
        return self._memoryRSS

    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """
        return self._endTime - self._startTime

    def getPatternsAsDataFrame(self):
        """Return the geo-referenced frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern
        """
        data = []
        for pattern, support in self._finalPatterns.items():
            data.append([pattern.replace("\t", " "), support])
        return _ab._pd.DataFrame(data, columns=["Patterns", "Support"])

    @_renamedParameters('oFile')
    def save(self, outFile, fileFormat="csv"):
        """Write the geo-referenced frequent patterns to a file.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file.
        fileFormat : str, default='csv'
            Format of the output file: ``'csv'``, ``'tsv'``, ``'txt'``, ``'parquet'``, ``'feather'``, ``'json'``, ``'jsonl'`` or ``'xlsx'``.
        """
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), outFile, fileFormat)
            return
        self._oFile = outFile
        with open(self._oFile, "w+", encoding="utf-8") as writer:
            for pattern, support in self._finalPatterns.items():
                writer.write("%s:%s \n" % (pattern.strip(), str(support)))

    def getPatterns(self):
        """Return the geo-referenced frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of geo-referenced frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Spatial Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())

class SpatialFPGrowth(FSPGrowth):
    r"""Geo-referenced frequent pattern mining with FSP-growth under its former name SpatialFPGrowth.

    SpatialFPGrowth is a subclass of :class:`FSPGrowth` that adds nothing, so that programs written for the
    former name keep working. It discovers the complete set of geo-referenced frequent patterns (GFPs), the
    sets of pairwise neighbouring items whose support reaches minSup, with the FSP-growth algorithm [1]_.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame. In a file every line is a
        transaction whose items (e.g. locations such as ``Point(0 0)``) are separated by ``sep``; the format (csv,
        tsv, txt, parquet, feather, json, jsonl or xlsx) is detected from the extension. A data frame has a column
        ``Transactions`` (or ``Patterns``) whose rows are lists of items or strings of items joined by ``sep``.
        Duplicate items of a transaction are removed.
    nFile : str, os.PathLike or pandas.DataFrame
        Neighbourhood file: the name or URL of a file in which every line holds an item followed by its neighbours,
        separated by ``sep``, or a data frame with the columns ``items`` and ``Neighbours`` (a list of the
        neighbours of the item in every row). An item without a line has no neighbours.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1] is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of a text file, and of the items of a pattern in the output.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("SpatialFPGrowth", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``item<sep>neighbour<sep>...``.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    FSPGrowth : The same algorithm under its current name.
    SpatialECLAT : Depth-first search over tid-sets.

    Notes
    -----
    Let :math:`I` be a set of items (spatial objects such as the locations ``Point(x y)``), let a transactional
    database :math:`TDB` be a list of transactions, each a subset of :math:`I`, and let :math:`N(i) \subseteq I` be
    the neighbours of item :math:`i` given by the neighbourhood file. The support of a pattern :math:`X \subseteq I`,
    :math:`sup(X)`, is the number of transactions that contain :math:`X`. :math:`X` is a geo-referenced frequent
    pattern (GFP) if :math:`sup(X) \geq minSup` and its items are pairwise neighbours, that is,
    :math:`j \in N(i)` for every two distinct items :math:`i, j \in X`; a single item is a GFP if it is frequent,
    whether or not it has neighbours. Since both conditions are anti-monotone, no superset of a pattern that
    violates either of them is examined.

    The common neighbours of a pattern :math:`P` are :math:`C(P) = \bigcap_{i \in P} (N(i) \cup \{i\})`, the items
    that can be added to :math:`P` without breaking the pairwise neighbourhood. An FP-tree is a prefix tree whose
    root is empty and whose every other node stores an item and a count; the conditional pattern base of an item
    :math:`x` with respect to a prefix :math:`P` is the multiset of the prefix paths of the nodes of :math:`x` in
    the FP-tree of :math:`P`, each weighted by the count of its node.

    Two items are neighbours only if each lists the other (mutual rule), as the definition requires; for an
    asymmetric neighbourhood file a pair that is listed in one direction only is therefore not a pair of neighbours,
    and the patterns equal those of the other miners of the family.

    The original program was written by Yudai Masu under the supervision of Professor Rage Uday Kiran.
    This optimized, API-compatible implementation retains that public interface while replacing the
    internal mining engine.

    How it works
    ------------
    SpatialFPGrowth inherits :meth:`mine` from :class:`FSPGrowth` unchanged. FSP-growth partitions the
    database recursively into conditional databases, as FP-growth does, and enforces the neighbourhood
    constraint at every level of the recursion, so that a conditional FP-tree never holds an item that
    cannot extend its prefix. The algorithm has the following steps.

    1. *Input.* The transactions are read, duplicate items of a transaction removed, and the neighbourhood file is
       reduced to the pairs of mutual neighbours; every item is its own neighbour.
    2. *Support of the items.* One scan counts the support of every item. The frequent items are ordered by
       descending support, ties broken by name; this order fixes the order of the items in every tree.
    3. *Conditional database.* The recursion receives a weighted conditional database (initially every transaction
       with weight 1) and a prefix :math:`P` (initially empty). It computes the local support of every item, keeps
       the items whose local support reaches minSup and, if :math:`P` is not empty, only those that belong to
       :math:`C(P)`, and inserts the transactions, restricted to the kept items and sorted, into an FP-tree with a
       header table that links the nodes of every item.
    4. *Pattern growth.* For every item :math:`x` of the tree, from the least to the most frequent, the pattern
       :math:`P \cup \{x\}` is output with the local support of :math:`x`. The prefix paths of the nodes of
       :math:`x`, weighted by their counts, form the conditional pattern base of :math:`x`, which is mined
       recursively with the prefix :math:`P \cup \{x\}`.
    5. *Termination.* A branch ends when a conditional pattern base is empty or has no kept item. The patterns are
       joined into strings of item names and returned by :meth:`getPatterns`.

    *Pruning.* An item whose local support in the base of :math:`P` is below minSup is removed, since every pattern
    that contains it and :math:`P` is infrequent; an item outside :math:`C(P)` is removed, since every pattern that
    contains it and :math:`P` has two items that are not neighbours. Both removals are therefore safe.

    *Invariant.* Every item of the FP-tree of a prefix :math:`P` precedes every item of :math:`P` in the order of
    step 2 and belongs to :math:`C(P)`, which implies that every pattern output is pairwise neighbouring and is
    generated exactly once, in the branch of its least frequent item. Unlike FP-growth, the implementation has no
    shortcut for a tree that is a single path.

    *Running example* (the database of the Examples, minSup = 3). The order is Point(0 0):6, Point(0 1):5,
    Point(1 0):5, Point(2 0):4 and Point(5 5):3. The base of Point(5 5) gives the local supports 2 to
    Point(0 0), Point(1 0) and Point(2 0) and 1 to Point(0 1), so no pattern extends it. In the base of Point(2 0),
    Point(0 0) has local support 4, but it is removed, since it is not a neighbour of Point(2 0); this is the
    frequent set {Point(0 0), Point(2 0)} that is not a GFP. The base of Point(1 0) keeps Point(0 0) and Point(0 1),
    both with local support 4, and the base of Point(0 1) within it, {Point(0 0)} with weight 3, gives
    {Point(0 0), Point(0 1), Point(1 0)} with support 3. The base of Point(0 1) gives {Point(0 0), Point(0 1)} with
    support 4, which completes the nine patterns of the Examples.

    References
    ----------
    .. [1] R. U. Kiran, S. Shrivastava, P. Fournier-Viger, K. Zettsu, M. Toyoda and M. Kitsuregawa, "Discovering
       frequent spatial patterns in very large spatiotemporal databases," in *Proc. 28th International
       Conference on Advances in Geographic Information Systems (SIGSPATIAL)*, 2020, pp. 445-448.
       https://doi.org/10.1145/3397536.3422206

    Examples
    --------
    The running example of the geo-referenced frequent-pattern miners has seven transactions over five locations.
    Two locations are neighbours when their Euclidean distance is at most 1.5, so that ``Point(0 0)``,
    ``Point(0 1)`` and ``Point(1 0)`` are pairwise neighbours, ``Point(2 0)`` is a neighbour of ``Point(1 0)`` only, and
    ``Point(5 5)`` has no neighbour. Although ``{Point(0 0), Point(2 0)}`` occurs in four transactions, it is not a
    GFP, since its items are not neighbours.

    >>> import pandas as pd
    >>> A, B, C, F, D = "Point(0 0)", "Point(0 1)", "Point(1 0)", "Point(2 0)", "Point(5 5)"
    >>> db = pd.DataFrame({"Transactions": [
    ...     [A, B, C, F], [A, B, C], [A, B, F], [A, C, F, D], [B, C, D], [A, F, D], [A, B, C]]})
    >>> nb = pd.DataFrame({"items": [A, B, C, F, D],
    ...                    "Neighbours": [[B, C], [A, C], [A, B, F], [C], []]})
    >>> from PAMI.georeferencedFrequentPattern.basic.FSPGrowth import SpatialFPGrowth
    >>> miner = SpatialFPGrowth(db, nb, minSup=3)
    >>> miner.mine()
    Frequent Spatial Patterns successfully generated using FSPGrowth
    >>> patterns = {tuple(sorted(p.split("\t"))): s for p, s in miner.getPatterns().items()}
    >>> for pattern, support in sorted(patterns.items()):
    ...     print(pattern, support)
    ('Point(0 0)',) 6
    ('Point(0 0)', 'Point(0 1)') 4
    ('Point(0 0)', 'Point(0 1)', 'Point(1 0)') 3
    ('Point(0 0)', 'Point(1 0)') 4
    ('Point(0 1)',) 5
    ('Point(0 1)', 'Point(1 0)') 4
    ('Point(1 0)',) 5
    ('Point(2 0)',) 4
    ('Point(5 5)',) 3

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("geoFrequentPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (9, 2)
    """
    pass


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = FSPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = FSPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Spatial Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: FSPGrowth.py <inputFile> <outputFile> <neighbourFile> <minSup> [<separator>]")
        _ab._sys.exit(1)
