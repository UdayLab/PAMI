"""CoMine: correlated pattern mining in transactional databases.

The algorithm is implemented by the class :class:`CoMine`.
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

from PAMI.correlatedPattern.basic import abstract as _ab
import pandas as _pd
from typing import List, Dict, Tuple, Union
from deprecated import deprecated
from collections import Counter
from PAMI import _databaseIO as _dbIO


class _Node:
    """
    A class used to represent the node of frequentPatternTree

    :**Attributes**:    - **itemId** (*int*) -- *storing item of a node.*
                        - **counter** (*int*) -- *To maintain the support of node.*
                        - **parent** (*node*) -- *To maintain the parent of node.*
                        - **children** (*list*) -- *To maintain the children of node.*

    :**Methods**:   - **addChild(node)** -- *Updates the nodes children list and parent for the given node.*
    """

    def __init__(self, item, count, parent) -> None:
        self.item = item
        self.count = count
        self.parent = parent
        self.children = {}

    def addChild(self, item, count = 1):
        """

        Adds a child node to the current node with the specified item and count.

        :param item: The item associated with the child node.
        :type item: List
        :param count: The count or support of the item. Default is 1.
        :type count: int
        :return: The child node added.
        :rtype: List
        """
        if item not in self.children:
            self.children[item] = _Node(item, count, self)
        else:
            self.children[item].count += count
        return self.children[item]
    
    def traverse(self) -> Tuple[List[int], int]:
        """
        Traversing the tree to get the transaction

        :return: transaction and count of each item in transaction
        :rtype: Tuple, List and int
        """
        transaction = []
        count = self.count
        node = self.parent
        while node.parent is not None:
            transaction.append(node.item)
            node = node.parent
        return transaction[::-1], count

from PAMI._candidatePatterns import CandidatePatternsMixin


class CoMine(CandidatePatternsMixin, _ab._correlatedPatterns):
    r"""Correlated pattern mining with the CoMine algorithm.

    CoMine [1]_ discovers the complete set of correlated patterns in a transactional database, i.e., the frequent
    patterns whose items occur together often relative to their individual supports, as measured by
    all-confidence [2]_. It extends the pattern growth of FP-growth: the database is compressed into a
    frequent-pattern tree (FP-tree) and the patterns are grown from conditional FP-trees, where both the minimum
    support and the minimum all-confidence prune the search, since both measures are anti-monotone.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame. A text file holds one transaction
        per line, the items separated by ``sep``; a data frame holds one transaction per row, as a list of items or
        as a string of items joined by ``sep``. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl
        or xlsx) is detected from its extension.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1] is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    minAllConf : float
        Minimum all-confidence (minAllConf), a proportion in [0, 1]. A pattern is reported only if its all-
        confidence is at least minAllConf.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("CoMine", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``minAllConf``: a number in (0, 1].
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    CoMinePlus : CoMine with an additional bound on the items of the first conditional trees.
    CorrelatedECLAT : Depth-first search over tid-sets.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`. The all-confidence [2]_ of :math:`X` is

    .. math::

       allConf(X) = \frac{sup(X)}{\max_{i \in X} sup(\{i\})},

    and :math:`X` is a correlated pattern if :math:`sup(X) \geq minSup` and :math:`allConf(X) \geq minAllConf`. A
    single item has all-confidence 1. Both measures are anti-monotone (no superset of a pattern has a larger value), so a
    pattern that fails either threshold is never extended.

    An FP-tree is a prefix tree whose root is empty and whose every other node stores an item and a count. The
    conditional pattern base of a pattern :math:`S` is the multiset of prefix paths, in the FP-tree from which
    :math:`S` was grown, of the nodes of the item added last to :math:`S`, each counted as often as its node; its
    FP-tree is the conditional FP-tree of :math:`S`.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example

       The running example of the transactional miners: five transactions over the items bread, butter, jam and milk.

    The complete program was written by B. Sai Chitra and revised by Tarun Sreepada under the supervision of
    Professor Rage Uday Kiran.

    How it works
    ------------
    CoMine grows the correlated patterns from conditional FP-trees, as FP-growth grows the frequent patterns, and
    applies the all-confidence test to every extension before it is grown. The algorithm has the following steps.

    1. *Support of the items.* One scan of the database counts the support of every item in a counter. The items
       whose support is below minSup are removed, since no superset of an infrequent item is frequent, and the
       supports of the remaining items are kept as the denominators of all-confidence.
    2. *Construction of the FP-tree.* Every transaction, reduced to its frequent items and sorted in descending
       order of support (ties in descending order of name), is inserted as a path from the root; a header table
       records the nodes and the total count of every item.
    3. *Pattern growth.* Every frequent item :math:`x` is a correlated pattern with all-confidence 1. For the
       current pattern :math:`S` (initially :math:`\{x\}`), the prefix paths of the nodes of its last item give the
       local support of every item :math:`y` of the conditional pattern base, which equals
       :math:`sup(S \cup \{y\})`. The items whose local support is below minSup are removed, and the remaining paths
       form the conditional FP-tree of :math:`S`.
    4. *All-confidence test.* For every remaining item :math:`y`,
       :math:`allConf(S \cup \{y\}) = sup(S \cup \{y\}) / \max_{i \in S \cup \{y\}} sup(\{i\})` is computed from
       the global item supports. The extension is recorded and grown recursively (step 3) only if its all-confidence
       reaches minAllConf. The pruning is safe since, for :math:`X \subseteq Y`, :math:`sup(Y) \leq sup(X)` and
       :math:`\max_{i \in Y} sup(\{i\}) \geq \max_{i \in X} sup(\{i\})`, which implies
       :math:`allConf(Y) \leq allConf(X)`.
    5. *Termination.* A branch ends when the conditional pattern base has no item whose local support reaches
       minSup. The items of a pattern key are listed in the order of the growth, the suffix item first, and the
       patterns are returned by :meth:`getPatterns`.

    *Invariant.* Every path of a (conditional) FP-tree lists its items in descending order of global support, so
    the conditional FP-tree of :math:`S` holds only items that precede the last item of :math:`S` in that order;
    hence every correlated pattern is generated exactly once, in the branch of its least frequent item.

    *Running example* (the database of the Examples, minSup = 2, minAllConf = 0.5). The first scan gives the
    supports bread 5, milk 4, butter 3 and jam 1, so jam is removed. The FP-tree has the path bread:5, milk:4,
    butter:2 and the second branch bread:5, butter:1. The conditional pattern base of milk is {bread:4}, which
    yields (milk, bread) with support 4 and all-confidence 4/5 = 0.8. The conditional pattern base of butter is
    {(bread, milk):2, (bread):1}, which yields (butter, bread) with 3/5 = 0.6 and (butter, milk) with 2/4 = 0.5. In
    the conditional tree of (butter, milk), bread has local support 2, but the all-confidence of
    (butter, milk, bread) is 2/5 = 0.4 < 0.5, so it is rejected, and six correlated patterns are found.

    References
    ----------
    .. [1] Y.-K. Lee, W.-Y. Kim, D. Cai and J. Han, "CoMine: efficient mining of correlated patterns," in
       *Proc. IEEE International Conference on Data Mining (ICDM)*, 2003, pp. 581-584.
       https://doi.org/10.1109/ICDM.2003.1250982
    .. [2] E. R. Omiecinski, "Alternative interest measures for mining associations in databases," *IEEE
       Transactions on Knowledge and Data Engineering*, vol. 15, no. 1, pp. 57-69, 2003.
       https://doi.org/10.1109/TKDE.2003.1161582

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.correlatedPattern.basic.CoMine import CoMine
    >>> miner = CoMine(db, minSup=2, minAllConf=0.5)
    >>> miner.mine()
    Correlated patterns were generated successfully using CoMine algorithm
    >>> for pattern, (support, allConf) in sorted(miner.getPatterns().items()):
    ...     print(pattern, support, round(allConf, 2))
    ('bread',) 5 1
    ('butter',) 3 1
    ('butter', 'bread') 3 0.6
    ('butter', 'milk') 2 0.5
    ('milk',) 4 1
    ('milk', 'bread') 4 0.8

    Each value is the list ``[support, allConfidence]``. The patterns can also be written to a file, or returned as a
    data frame with the columns ``Patterns``, ``Support`` and ``Confidence``:

    >>> miner.save("correlatedPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (6, 3)

    From a terminal, the arguments are read in the following order:

    .. code-block:: console

       $ python -m PAMI.correlatedPattern.basic.CoMine inputFile outputFile minSup minAllConf [sep]
    """

    _startTime = float()
    _endTime = float()
    _minSup = float()
    _iFile = " "
    _oFile = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _minAllConf = 0.0
    _lno = 0
    _tree = str()
    _itemSetBuffer = None
    _itemSetCount = 0
    _maxPatternLength = 1000
    _sep = "\t"
    _counter = 0

    def __init__(self, iFile: Union[str, _pd.DataFrame], minSup: Union[int, float, str], minAllConf: float, sep: str="\t") ->None:
        """
        param iFile: give the input file
        type iFile: str or DataFrame or url
        param minSup: minimum support
        type minSup:   int or float
        param sep: Delimiter of input file
        type sep: str
        """
        self._finalPatterns = {}
        self._Database = []
        self._mapSupport = {}
        self._fpNodeTempBuffer = []

        super().__init__(iFile, minSup, minAllConf, sep)

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            # a dataframe holds the transactions as lists of items or as strings joined by the separator
            self._Database = _dbIO.readTransactionalDatabase(self._iFile, self._sep, type(self).__name__)
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self._Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            self._Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    
    def _convert(self, value: Union[int, float, str]):
        """
        To convert the type of user specified minSup value

        :param value: user specified minSup value
        :type value: int or float or str
        :return: None
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (len(self._Database) * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (len(self._Database) * value)
            else:
                value = int(value)
        return value

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of correlated patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def _maxSup(self, itemSet, item):
        """
        Calculate the maximum support value for a given itemSet and item.

        :param itemSet: A set of items to compare.
        :type itemSet: list or set
        :param item: An individual item to compare.
        :type item: Any
        :return: The maximum support value from the itemSet and the individual item.
        :rtype: float or int
        """
        sups = [self._mapSupport[i] for i in itemSet] + [self._mapSupport[item]]
        return max(sups)

    def _allConf(self, itemSet):
        """
        Calculate the all-confidence value for a given itemSet.

        :param itemSet: A set of items for which to calculate the all-confidence.
        :type itemSet: list or set
        :return: The all-confidence value for the itemSet.
        :rtype: float
        """
        return self._finalPatterns[itemSet] / max([self._mapSupport[i] for i in itemSet])
    
    def recursive(self, item, nodes, root):
        """
        Recursively build the tree structure for itemsets and find patterns that meet
        the minimum support and all-confidence thresholds.

        :param item: The current item being processed.
        :type item: Any
        :param nodes: The list of nodes to be processed.
        :type nodes: list of _Node
        :param root: The root node of the current tree.
        :type root: _Node
        :return: None
        """

        if root.item is None:
            newRoot = _Node([item], 0, None)
        else:
            newRoot = _Node(root.item + [item], 0, None)

        itemCounts = {}
        transactions = []
        for node in nodes:
            transaction, count = node.traverse()
            transactions.append([transaction, count])
            for _i in transaction:
                if _i not in itemCounts:
                    itemCounts[_i] = 0
                itemCounts[_i] += count

        # the support of every item of the conditional base is computed and tested: each is a candidate
        store = self._candidatePatterns
        store.count += len(itemCounts)
        if store.patterns is not None:
            for _i in itemCounts:
                store.patterns.setdefault(tuple(newRoot.item + [_i]), None)
        itemCounts = {k:v for k, v in itemCounts.items() if v >= self._minSup}
        if len(itemCounts) == 0:
            return

        itemNodes = {}
        for transaction, count in transactions:
            transaction = [i for i in transaction if i in itemCounts]
            transaction = sorted(transaction, key=lambda _item: (itemCounts[_item], _item), reverse=True)
            node = newRoot
            for _i in transaction:
                node = node.addChild(_i, count)
                if _i not in itemNodes:
                    itemNodes[_i] = [set(), 0]
                itemNodes[_i][0].add(node)
                itemNodes[_i][1] += count

        itemNodes = {k:v for k, v in sorted(itemNodes.items(), key=lambda x: x[1][1], reverse=True)}


        for item in itemCounts:
            conf = itemNodes[item][1] / self._maxSup(newRoot.item, item)
            if conf >= self._minAllConf:
                self._finalPatterns[tuple(newRoot.item + [item])] = [itemCounts[item], conf]
                self.recursive(item, itemNodes[item][0], newRoot)

    def mine(self) -> None:
        """Mine the complete set of correlated patterns from the input database.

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
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        self._finalPatterns = {}
        self._creatingItemSets()
        self._minSup = self._convert(self._minSupInput)

        itemCount = Counter()
        for transaction in self._Database:
            itemCount.update(transaction)

        # the support of every item of the database is computed and tested in the first scan
        self._recordCandidates((item,) for item in itemCount)
        self._mapSupport = {k: v for k, v in itemCount.items() if v >= self._minSup}
        self._Database = [[item for item in transaction if item in self._mapSupport] for transaction in self._Database]
        self._Database = [sorted(transaction, key=lambda item: (self._mapSupport[item], item), reverse=True) for transaction in self._Database]
        
        root = _Node(None, 0, None)
        itemNode = {}
        # itemNode[item] = [node, count]
        for transaction in self._Database:
            node = root
            for item in transaction:
                node = node.addChild(item)
                if item not in itemNode:
                    itemNode[item] = [set(), 0]
                itemNode[item][0].add(node)
                itemNode[item][1] += 1

        itemNode = {k:v for k, v in sorted(itemNode.items(), key=lambda x: x[1][1], reverse=True)}

        for item in itemNode:
            self._finalPatterns[tuple([item])] = [itemNode[item][1],1]
            self.recursive(item, itemNode[item][0], root)

        print("Correlated patterns were generated successfully using CoMine algorithm")
        self._endTime = _ab._time.time()
        self._memoryUSS = float()
        self._memoryRSS = float()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

    def getMemoryUSS(self) -> float:
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """

        return self._memoryUSS

    def getMemoryRSS(self) -> float:
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """

        return self._memoryRSS

    def getRuntime(self) -> float:
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """

        return self._endTime - self._startTime

    def getPatternsAsDataFrame(self) -> _pd.DataFrame:
        """Return the correlated patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern, separated by a space) and ``Support``, ``Confidence``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Confidence`` (float) -- all-confidence of the pattern
        """

        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            pat = " "
            for i in a:
                pat += str(i) + " "
            data.append([pat.strip(), b[0], b[1]])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Confidence'])
        return dataframe

    def save(self, outFile, fileFormat="csv") -> None:
        """Write the correlated patterns to a file.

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
        with open(self._oFile, 'w+') as writer:
            for x, y in self._finalPatterns.items():
                pat = ""
                for i in x:
                    pat += str(i) + "\t"
                patternsAndSupport = pat.strip() + ":" + str(y[0]) + ":" + str(y[1])
                writer.write("%s \n" % patternsAndSupport)

    def getPatterns(self) -> Dict[Tuple[int], List[Union[int, float]]]:
        """Return the correlated patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern) to the list ``[support, allConfidence]`` of the pattern (list of an int and a float).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of correlated patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Correlated Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())

if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = CoMine(_ab._sys.argv[1], _ab._sys.argv[3], float(_ab._sys.argv[4]), _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = CoMine(_ab._sys.argv[1], _ab._sys.argv[3], float(_ab._sys.argv[4]))
        _ap.mine()
        print("Total number of Correlated-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.correlatedPattern.basic.CoMine inputFile outputFile minSup minAllConf [sep]")
        _ab._sys.exit(1)
