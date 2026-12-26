"""GPFgrowth: partial periodic-frequent pattern mining in temporal databases.

The algorithm is implemented by the class :class:`GPFgrowth`.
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

from abc import ABC

import deprecated
from PAMI.partialPeriodicFrequentPattern.basic.abstract import *
from PAMI import _databaseIO as _dbIO

orderOfItem = {}


class _Node(object):
    """
    A class used to represent the node of frequentPatternTree

    :**Attributes**:    - **item** (*int or None*) -- *Storing item of a node.*
                        - **timeStamps** (*list*) -- *To maintain the timestamps of a database at the end of the branch.*
                        - **parent** (*list*) -- *To maintain the parent of every node.*
                        - **children** (*list*) -- *To maintain the children of a node.*

    :**Methods**:    -**addChild(itemName)** -- *Storing the children to their respective parent nodes.*
    """

    def __init__(self, item, locations, parent=None):
        self.item = item
        self.locations = locations
        self.parent = parent
        self.children = {}

    def addChild(self, item, locations):
        """
        This method takes an item and locations as input, adds a new child node
        if the item does not already exist among the current node's children, or
        updates the locations of the existing child node if the item is already present.

        :param item: Represents the distinct item to be added as a child node.
        :type item: Any
        :param locations: Represents the locations associated with the item.
        :type locations: list
        :return: The child node associated with the item.
        :rtype: _Node
        """
        if item not in self.children:
            self.children[item] = _Node(item, locations, self)
        else:
            self.children[item].locations = locations + self.children[item].locations
            
        return self.children[item]

    def traverse(self):
        """
        This method constructs a transaction by traversing from the current node to the root node, collecting items along the way.

        :return: A tuple containing the transaction and the locations associated with the current node.
        :rtype: tuple(list, Any)
        """
        transaction = []
        locs = self.locations
        node = self.parent
        while node.parent is not None:
            transaction.append(node.item)
            node = node.parent
        return transaction[::-1], locs


from PAMI._candidatePatterns import CandidatePatternsMixin


class GPFgrowth(CandidatePatternsMixin, partialPeriodicPatterns, ABC):
    r"""Partial periodic-frequent pattern mining with the GPF-growth algorithm.

    GPF-growth [1]_ discovers the complete set of partial periodic-frequent patterns in a temporal database: the
    patterns that occur in at least minSup transactions and whose periods are at most maxPer in at least the
    fraction minPR of the cases. Unlike the periodic-frequent model, which requires every period to be at most
    maxPer, the partial model tolerates irregular occurrences. GPF-growth compresses the database into a prefix tree
    whose nodes carry the timestamps of their transactions and grows the patterns from conditional trees, in the
    manner of FP-growth.

    Parameters
    ----------
    iFile : str or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame with the columns ``TS`` (int timestamps)
        and ``Transactions`` (lists of items). In a text file every line is one transaction,
        ``timestamp<sep>item<sep>item...``, with an integer timestamp; several lines may share a timestamp. Lines
        need not be sorted by timestamp. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx)
        is detected from its extension; any other extension is read as text.
    minSup : int, float or str
        Minimum support (minSup). An int is used as it is, and a float is multiplied by the number of transactions
        (lines) of the database. A str is read as a float if it contains a decimal point and as an int otherwise.
    maxPer : int, float or str
        Maximum period (maxPer), in units of the timestamps. An int is used as it is, and a float is multiplied by
        the number of transactions (lines) of the database, not by the largest timestamp. A str is read as a float
        if it contains a decimal point and as an int otherwise.
    minPR : float or str
        Minimum periodic-ratio (minPR), in [0, 1]; it is converted with ``float``.
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file.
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
    oFile : str or None
        Name of the file written by the last call of :meth:`save` in a text format; None before.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("GPFgrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``minPR``: a number in (0, 1].
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    GPPF_DFS : Depth-first search over tid-lists with periodic-ratio pruning.
    PPF_DFS : Depth-first search over tid-sets.

    Notes
    -----
    Let :math:`I` be a set of items. A temporal database :math:`TDB` is a list of transactions
    :math:`t_k = (ts_k, Y_k)`, where :math:`ts_k` is an integer timestamp and :math:`Y_k \subseteq I`; several
    transactions may share a timestamp. The ts-list :math:`TS^X = (ts^X_1, \ldots, ts^X_m)` of a pattern
    :math:`X \subseteq I` is the list of the timestamps of the transactions that contain :math:`X`, in increasing
    order and with repetition, and the support of :math:`X` is :math:`sup(X) = m`.

    The periods of :math:`X` are :math:`per_1 = ts^X_1 - ts_{initial}`, :math:`per_k = ts^X_k - ts^X_{k-1}` for
    :math:`1 < k \leq m`, and :math:`per_{m+1} = ts_{final} - ts^X_m`, where :math:`ts_{initial} = 0` and
    :math:`ts_{final}` is the largest timestamp of the database; two transactions with the same timestamp give a
    period of 0. A period is interesting if it is at most the user-specified maximum period :math:`maxPer`, and
    :math:`IP^X` is the set of the interesting periods of :math:`X`. Since :math:`X` has :math:`sup(X) + 1` periods,
    its periodic-ratio :math:`PR(X) = |IP^X| / (sup(X) + 1)` lies in [0, 1]. :math:`X` is a partial
    periodic-frequent pattern if :math:`sup(X) \geq minSup` and :math:`PR(X) \geq minPR`. Support is anti-monotone,
    whereas the periodic-ratio is not, so that a pattern whose periodic-ratio fails minPR may still have supersets
    that satisfy it.

    The running example of the temporal families is the five transactions of the frequent-pattern miners with the
    timestamps 1, 2, 3, 5 and 6, so that timestamp 4 is empty. For example, butter occurs at the timestamps 2, 3 and
    6, whose periods are 2, 1, 3 and 0; with maxPer = 2 three of the four periods are interesting, so that
    :math:`PR(butter) = 3/4 = 0.75`.

    The complete program was written by Nakamura and revised by Tarun Sreepada under the supervision of Professor
    Rage Uday Kiran.

    How it works
    ------------
    GPF-growth partitions the database recursively into conditional databases, each stored as a prefix tree whose
    nodes carry the timestamps of the transactions that pass through them, so that the ts-list, and hence the support
    and the periodic-ratio, of every pattern is obtained from the tree without a further scan of the database. The
    algorithm has the following steps.

    1. *Ts-lists of the items.* One scan of the database collects the ts-list of every item; an item that is
       repeated in a line is counted once. Every item with :math:`sup \geq minSup` whose periodic-ratio reaches
       minPR is output as a pattern of length one.
    2. *Construction of the tree.* Every transaction, reduced to the items with :math:`sup \geq minSup` and sorted
       in descending order of support (ties in descending order of name), is inserted as a path from the root, and
       its timestamp is appended to every node of the path. A header table maps every item to its nodes.
    3. *Pattern growth.* For every item :math:`x` of the tree of a prefix :math:`P` (initially empty), the prefix
       path of every node of :math:`x` is read together with the timestamps stored at the node, which gives the
       conditional pattern base of :math:`P \cup \{x\}` and, for every item :math:`y` of the base, the ts-list of
       :math:`P \cup \{x, y\}`. Every such :math:`y` with :math:`sup \geq minSup` is a pattern of the output if
       its periodic-ratio, :math:`|IP| / (sup + 1)`, reaches minPR.
    4. *Pruning.* The items of the base whose support is below minSup are removed before the conditional tree of
       :math:`P \cup \{x\}` is built from the remaining paths, since support is anti-monotone and no superset of
       an infrequent pattern can satisfy minSup. The periodic-ratio is not used for pruning, because it is not
       anti-monotone; a pattern whose periodic-ratio fails minPR is still extended.
    5. *Termination.* A branch ends when a conditional pattern base has no item with :math:`sup \geq minSup`. The
       patterns are returned by :meth:`getPatterns` with their items joined by a tab, in the order in which the
       recursion found them (the item of the conditional tree first, the items of the prefix after it).

    *Invariant.* Every node of a conditional tree of :math:`P` stores the timestamps of the transactions of the
    conditional database of :math:`P` whose path passes through that node, so that the timestamps of the nodes of
    an item :math:`x` form exactly the ts-list of :math:`P \cup \{x\}`, and those of a node together with its
    prefix path form the ts-list of every item of that path joined with :math:`P \cup \{x\}`. Since the items of a path are in
    descending order of support, every pattern is generated once, from the branch of its least frequent item.

    *Candidates.* :meth:`getNumberOfCandidates` counts every item of the first scan and every item of a
    conditional pattern base, that is, every pattern :math:`P \cup \{x\}` whose support is computed, whether or not
    it reaches minSup.

    *Running example* (the database of the Examples, minSup = 3, maxPer = 2, minPR = 0.75). The first scan gives
    the ts-lists bread (1, 2, 3, 5, 6), milk (1, 2, 5, 6), butter (2, 3, 6) and jam (5); jam is removed since its
    support is 1. With :math:`ts_{final} = 6`, bread has the periods 1, 1, 1, 2, 1, 0, all interesting, so that
    :math:`PR = 6/6 = 1.0`; milk has the periods 1, 1, 3, 1, 0, so that :math:`PR = 4/5 = 0.8`; and butter has
    :math:`PR = 0.75`. The tree has the node bread with the timestamps (1, 2, 3, 5, 6), below it milk with
    (1, 2, 5, 6) and butter with (3), and below milk a node butter with (2, 6). The conditional pattern base of milk gives bread with the ts-list (1, 2, 5, 6), which yields
    (milk, bread) with support 4 and :math:`PR = 0.8`; that of butter gives bread with (2, 3, 6) and milk with
    (2, 6), so that milk is removed (support 2 < 3) and (butter, bread) is output with support 3 and
    :math:`PR = 0.75`. Five patterns are found. The candidates are the four items, (milk, bread), (butter, bread)
    and (butter, milk), so that :meth:`getNumberOfCandidates` returns 7.

    References
    ----------
    .. [1] R. U. Kiran, J. N. Venkatesh, M. Toyoda, M. Kitsuregawa and P. K. Reddy, "Discovering partial
       periodic-frequent patterns in a transactional database," *Journal of Systems and Software*, vol. 125, pp.
       170-182, 2017. https://doi.org/10.1016/j.jss.2016.11.035

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 5, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.partialPeriodicFrequentPattern.basic.GPFgrowth import GPFgrowth
    >>> miner = GPFgrowth(db, minSup=3, maxPer=2, minPR=0.75)
    >>> miner.mine()
    >>> for pattern, (support, ratio) in sorted(miner.getPatterns().items()):
    ...     print(pattern.split("\t"), support, ratio)
    ['bread'] 5 1.0
    ['butter'] 3 0.75
    ['butter', 'bread'] 3 0.75
    ['milk'] 4 0.8
    ['milk', 'bread'] 4 0.8

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``,
    ``Support`` and ``Periodic Ratio``:

    >>> miner.save("partialPeriodicFrequentPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (5, 3)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup``, ``maxPer`` and ``minPR`` and writes
    the patterns to ``outputFile``; the optional ``sep`` is the separator of a line:

    .. code-block:: console

       $ python -m PAMI.partialPeriodicFrequentPattern.basic.GPFgrowth inputFile outputFile minSup maxPer minPR [sep]
    """
    _partialPeriodicPatterns__iFile = ' '
    _partialPeriodicPatterns__oFile = ' '
    _partialPeriodicPatterns__sep = str()
    _partialPeriodicPatterns__startTime = float()
    _partialPeriodicPatterns__endTime = float()
    _partialPeriodicPatterns__minSup = str()
    _partialPeriodicPatterns__maxPer = str()
    _partialPeriodicPatterns__minPR = str()
    _partialPeriodicPatterns__finalPatterns = {}
    runTime = 0
    _partialPeriodicPatterns__memoryUSS = float()
    _partialPeriodicPatterns__memoryRSS = float()
    __Database = []
    _maxTS = None
    __runTime = None
    oFile = None



    def __convert(self, value):
        """
        To convert the type of user specified minSup value

        :param value: user specified minSup value
        :return: converted type
        """
        if type(value) is int:
            value = int(value)
        # a float is a fraction of the number of transactions (rows), for minSup and maxPer alike
        if type(value) is float:
            value = (len(self.__Database) * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (len(self.__Database) * value)
            else:
                value = int(value)
        return value

    def __creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self.__Database = []
        if isinstance(self._partialPeriodicPatterns__iFile, (str, pd.DataFrame)):
            if isinstance(self._partialPeriodicPatterns__iFile, str) and validators.url(self._partialPeriodicPatterns__iFile):
                data = _dbIO.openUrl(self._partialPeriodicPatterns__iFile, self._partialPeriodicPatterns__sep)
                for line in data:
                    if not line.strip():
                        continue
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._partialPeriodicPatterns__sep)]
                    temp = [x for x in temp if x]
                    self.__Database.append(temp)
            else:
                try:
                    _dbIO.checkColumns(self._partialPeriodicPatterns__iFile, type(self).__name__, 'temporal',
                                       cells=True)
                    with _dbIO.openDatabase(self._partialPeriodicPatterns__iFile, self._partialPeriodicPatterns__sep) as f:
                        for line in f:
                            if not line.strip():
                                continue
                            temp = [i.rstrip() for i in line.split(self._partialPeriodicPatterns__sep)]
                            temp = [x for x in temp if x]
                            self.__Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
        # an item counts once per transaction: keep only the first occurrence of a repeated item in a line
        self.__Database = [line[:1] + list(dict.fromkeys(line[1:])) for line in self.__Database]

    def startMine(self):
        """Mine the complete set of partial periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def _ratioCalc(self, v):
        """
        This function take input v as input and returns the ratio.

        :param v: here v is an item.
        :type v: int or float.
        :return: int or float.
        """
        ratio = self._getPerSup(v) / (len(v) + 1)

        return ratio
    
    def _getPerSup(self, arr):
        """
        This function takes the arr as input and returns locs as output

        :param arr: an array contains the items.
        :type arr: array
        :return: locs
        """
        # every row is one transaction: timestamps are kept with repetition (a repeated timestamp is a period of
        # 0), and the periods run from 0 to the first timestamp and from the last one to the database's last
        arr = list(arr) + [self._maxTS, 0]
        sorted_arr = sorted(arr)
        count = 0
        for i in range(1, len(sorted_arr)):
            if sorted_arr[i] - sorted_arr[i-1] <= self._partialPeriodicPatterns__maxPer:
                count += 1
        return count
    
    def _construct(self, items, data):

        """
        This method filters the items based on the minimum support (minSup) and
        maximum period (maxPer). It then constructs a tree structure from the
        filtered items and data.

        :param items: A dictionary where keys are items and values are lists of timestamps.
        :type items: dict
        :param data: The dataset used to construct the tree, where each entry is a list with
                     an index followed by items.
        :type data: list of lists
        :param minSup: The minimum support threshold.
        :type minSup: int
        :param maxPer: The maximum period threshold.
        :type maxPer: int or float
        :param maxTS: The maximum timestamp.
        :type maxTS: int or float
        :param patterns: A dictionary to store the patterns discovered during the construction.
        :type patterns: dict
        :return: A tuple containing the root node of the constructed tree and a dictionary
                 of item nodes.
        :rtype: tuple(_Node, dict)
        """


        # the first scan computes the support of every item of the database: each is a candidate
        self._recordCandidates((item,) for item in items)
        items = {k: v for k, v in items.items() if len(v) >= self._partialPeriodicPatterns__minSup}

        for item, ts in items.items():
            ratio = self._ratioCalc(ts)
            if ratio >= self._partialPeriodicPatterns__minPR:
                self._partialPeriodicPatterns__finalPatterns[tuple([item])] = [len(ts), ratio]

        root = _Node([], None, None)
        itemNodes = {}
        for line in data:
            currNode = root
            index = int(line[0])
            line = line[1:]
            # items of equal support are ordered by name: every transaction must use the same order of items
            line = sorted([item for item in line if item in items], key = lambda x: (len(items[x]), x), reverse = True)
            for item in line:
                currNode = currNode.addChild(item, [index])   # heavy
                if item in itemNodes:
                    itemNodes[item].add(currNode)
                else:
                    itemNodes[item] = set([currNode])

        return root, itemNodes

    def _recursive(self, root, itemNode):
        """
        This method recursively constructs a pattern tree from the given root node,
        filtering items based on the minimum support (minSup) and maximum period (maxPer).
        It updates the patterns dictionary with the discovered patterns.

        :param root: The current root node of the pattern tree.
        :type root: _Node
        :param itemNode: A dictionary where keys are items and values are sets of nodes associated with those items.
        :type itemNode: dict
        :param minSup: The minimum support threshold.
        :type minSup: int
        :param maxPer: The maximum period threshold.
        :type maxPer: int or float
        :param patterns: A dictionary to store the patterns discovered during the recursion.
        :type patterns: dict
        :param maxTS: The maximum timestamp.
        :type maxTS: int or float
        """

        for item in itemNode:
            newRoot = _Node(root.item + [item], None, None)

            itemLocs = {}
            transactions = {}
            for node in itemNode[item]:
                transaction, locs = node.traverse()
                if len(transaction) < 1:
                    continue
                # transactions.append((transaction, locs))
                if tuple(transaction) in transactions:
                    transactions[tuple(transaction)].extend(locs)
                else:
                    transactions[tuple(transaction)] = list(locs)  # a copy: extend() must not change the node

                for item in transaction:
                    if item in itemLocs:
                        itemLocs[item] += locs
                    else:
                        itemLocs[item] = list(locs)

            # Precompute getMaxPer results for itemLocs
            # maxPerResults = {item: self._getMaxPer(itemLocs[item], maxTS) for item in itemLocs if len(itemLocs[item]) >= minSup}
            # the support of every item of the conditional database is computed and tested: each is a candidate
            # newRoot.item + [item]
            store = self._candidatePatterns
            store.count += len(itemLocs)
            if store.patterns is not None:
                for y in itemLocs:
                    store.patterns.setdefault(tuple(newRoot.item + [y]), None)
            maxPerResults = {item: self._ratioCalc(itemLocs[item]) for item in itemLocs if len(itemLocs[item]) >= self._partialPeriodicPatterns__minSup}

            for item in maxPerResults:
                if maxPerResults[item] >= self._partialPeriodicPatterns__minPR:
                    self._partialPeriodicPatterns__finalPatterns[tuple(newRoot.item + [item])] = [len(itemLocs[item]), maxPerResults[item]]

            # Filter itemLocs based on minSup and maxPer
            itemLocs = {k: len(v) for k, v in itemLocs.items() if len(v) >= self._partialPeriodicPatterns__minSup}

            if not itemLocs:
                continue

            newItemNodes = {}

            for transaction, locs in transactions.items():
                transaction = sorted([item for item in transaction if item in itemLocs], key = lambda x: itemLocs[x], reverse = True)
                if len(transaction) < 1:
                    continue
                currNode = newRoot
                for item in transaction:
                    currNode = currNode.addChild(item, locs)
                    if item in newItemNodes:
                        newItemNodes[item].add(currNode)
                    else:
                        newItemNodes[item] = set([currNode])

            self._recursive(newRoot, newItemNodes)

    def mine(self):
        """Mine the complete set of partial periodic-frequent patterns from the input database.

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
        self._partialPeriodicPatterns__startTime = time.time()
        self._partialPeriodicPatterns__finalPatterns = {}
        self.__creatingItemSets()
        
        # convert from the user's inputs, so that a second mine() gives the same result
        if not hasattr(self, '_minSupInput'):
            self._minSupInput = self._partialPeriodicPatterns__minSup
            self._maxPerInput = self._partialPeriodicPatterns__maxPer
            self._minPRInput = self._partialPeriodicPatterns__minPR
        self._partialPeriodicPatterns__minPR = float(self._minPRInput)
        
        self._maxTS = 0
        items = {}
        for line in self.__Database:
            index = int(line[0])
            self._maxTS = max(self._maxTS, index)
            for item in line[1:]:
                if item not in items:
                    items[item] = []
                items[item].append(index)

        self._partialPeriodicPatterns__minSup = self.__convert(self._minSupInput)
        self._partialPeriodicPatterns__maxPer = self.__convert(self._maxPerInput)

        # def _construct(self, items, data, patterns):
        root, itemNodes = self._construct(items, self.__Database)
        self._recursive(root, itemNodes)
        
        temp = {}
        for k,v in self._partialPeriodicPatterns__finalPatterns.items():
            k = list(k)
            k = "\t".join(k)
            temp[k] = v
        self._partialPeriodicPatterns__finalPatterns = temp


        self._partialPeriodicPatterns__endTime = time.time()
        self.__runTime = self._partialPeriodicPatterns__endTime - self._partialPeriodicPatterns__startTime
        process = psutil.Process(os.getpid())
        self._partialPeriodicPatterns__memoryUSS = float()
        self._partialPeriodicPatterns__memoryRSS = float()
        self._partialPeriodicPatterns__memoryUSS = process.memory_full_info().uss
        self._partialPeriodicPatterns__memoryRSS = process.memory_info().rss


    def getMemoryUSS(self):
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """

        return self._partialPeriodicPatterns__memoryUSS

    def getMemoryRSS(self):
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """

        return self._partialPeriodicPatterns__memoryRSS

    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """

        return self.__runTime

    def save(self, outFile, fileFormat="csv"):
        """Write the partial periodic-frequent patterns to a file.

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
        self.oFile = outFile
        # writer = open(self.oFile, 'w+')
        # for x, y in self._partialPeriodicPatterns__finalPatterns.items():
        #     if len(x) == 1:
        #         writer.write(f'{x[0][0]}:{y[0]}:{y[1]}\n')
        #     else:
        #         writer.write(f'{x[0][0]}')
        #         for item in x[1:]:
        #             writer.write(f'\t{item[0]}')
        #         writer.write(f':{y[0]}:{y[1]}\n')\

        with open(self.oFile, 'w') as f:
            for x, y in self._partialPeriodicPatterns__finalPatterns.items():
                # print(list(x), y)
                f.write(x + ":" + str(y[0]) + ":" + str(y[1]) + "\n")

    def getPatternsAsDataFrame(self):
        """Return the partial periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a tab) and ``Support``, ``Periodic Ratio``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Periodic Ratio`` (float) -- periodic-ratio of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._partialPeriodicPatterns__finalPatterns.items():
            data.append([a, b[0], b[1]])
        dataFrame = pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodic Ratio'])
        return dataFrame
    
    def getPatterns(self):
        """Return the partial periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the list ``[support, periodic-ratio]`` of the pattern (list of int and float).
        """
        return self._partialPeriodicPatterns__finalPatterns


    def printResults(self):
        """Print the number of partial periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Partial Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())

if __name__ == "__main__":
    if len(sys.argv) in (6, 7):
        _ap = GPFgrowth(sys.argv[1], *sys.argv[3:])
        _ap.mine()
        print("Total number of Partial Periodic Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.partialPeriodicFrequentPattern.basic.GPFgrowth inputFile outputFile minSup maxPer minPR [sep]")
        sys.exit(1)
