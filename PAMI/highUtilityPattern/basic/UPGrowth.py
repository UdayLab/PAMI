"""UPGrowth: high utility pattern mining in transactional utility databases.

The algorithm is implemented by the class :class:`UPGrowth`.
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

from PAMI.highUtilityPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod


class _UPItem:
    """
    A class to represent the UPItem

    :Attributes:

        name: int
            name of item
        utility: int
            utility of item

    :Methods:

    getUtility()
        method to get node utility
    setUtility()
        method to set node utility
    getName()
        method to get name of particular item
    """
    name = 0
    utility = 0

    def __init__(self, name: int, utility: int):
        self.name = name
        self.utility = utility

    def getUtility(self) -> int:
        """
        method to get node utility
        :return: Utility value of Node
        :rtype: int
        """
        return self.utility

    def setUtility(self, utility: int) -> None:
        """
        method to set node utility
        :param utility: the utility to set
        :type utility: int
        :return: None
        """
        self.utility = utility

    def getName(self) -> int:
        """
        method to get name for particular item
        :return: name of particular item
        :rtype: int
        """
        return self.name


class _UPNode:
    """
    A class that represent UPNode

    :Attributes:

        itemId :int
            name of the item
        count: int
            represent the count of items
        nodeUtility: int
            Represent the utility of current node
        nodeLink: UPNode
            represent the link to next node with same itemid
        childs: list
            link to next node with same item id (for the header table)
    :Methods:

        getChildWithId( name):
            method to get child node Return the immediate child of this node having a given name
    """
    itemId = -1
    count = 1
    nodeUtility = 0
    nodeLink = -1
    parent = -1

    def __init__(self) -> None:
        self.itemId = -1
        self.count = 1
        self.nodeUtility = 0
        self.childs = []
        self.nodeLink = -1
        self.parent = -1

    def getChildWithId(self, name: int) -> int:
        """
        method to get child node Return the immediate child of this node having a given name
        :param name: represent id of item
        :type name: int
        :return: id of child node with same itemid
        :rtype: int
        """
        for child in self.childs:
            if child.itemId == name:
                return child
        return -1


class _UPTree:
    """
    A class to represent UPTree

    :Attributes:

        headerList: list
            Lists of items in the header table
        mapItemNodes: map
            Maps that indicates the last node for each item using the node links
        root : UPNode
            root of the tree
        mapItemToLastNode: map
            List of pairs (item, Utility) of the header table
        hasMoreThanOnePath :bool
            Variable that indicate if the tree has more than one path

    :Methods:

        addTransaction(transaction,rtu)
            To add a transaction (for initial construction)
        addLocalTransaction(localPath, pathUtility, mapItemToMinimumItemUtility, pathCount)
            Add a transaction to the UP-Tree (for a local UP-Tree)
        insertNewNode(currentLocalNode, itemName, nodeUtility)
            Insert a new node in the UP-Tree as child of a parent node
        createHeaderList(mapItemToTwu)
            Method for creating the list of items in the header table, in descending order of TWU or path utility.
    """
    hasMoreThanOnePath = False

    def __init__(self) -> None:
        self.headerList = []
        self.hasMoreThanOnePath = False
        self.mapItemToLastNode = {}
        self.mapItemNodes = {}
        self.root = _UPNode()

    def addTransaction(self, transaction: list, RTU: int) -> int:
        """
        A Method to add new Transaction to tree
        :param transaction: the reorganised transaction
        :type transaction: list
        :param RTU :reorganised transaction utility
        :type RTU: int
        :return: the number of transactions added
        :rtype: int
        """
        currentNode = self.root
        NumberOfNodes = 0
        RemainingUtility = 0
        # for idx, item in enumerate(transaction):
        #     itemName = item.name
        #     child = currentNode.getChildWithId(itemName)
        #     RemainingUtility += item.utility
        #     if child == -1:
        #         NumberOfNodes += 1
        #         nodeUtility = RemainingUtility
        #         currentNode = self.insertNewNode(currentNode, itemName, nodeUtility)
        #     else:
        #         child.count += 1
        #         child.nodeUtility += RemainingUtility
        #         currentNode = child
        for idx, item in enumerate(transaction):
            for k in range(idx + 1, len(transaction)):
                RemainingUtility += transaction[k].getUtility()
            itemName = item.name
            child = currentNode.getChildWithId(itemName)
            if child == -1:
                NumberOfNodes += 1
                nodeUtility = RTU - RemainingUtility
                RemainingUtility = 0
                currentNode = self.insertNewNode(currentNode, itemName, nodeUtility)
            else:
                currentNU = child.nodeUtility
                nodeUtility = currentNU + (RTU - RemainingUtility)
                RemainingUtility = 0
                child.count += 1
                child.nodeUtility = nodeUtility
                currentNode = child
        return NumberOfNodes

    def addLocalTransaction(self, localPath: list, pathUtility: int, mapItemToMinimumItemutility: dict, pathCount: int) -> int:
        """
        A Method to add addLocalTransaction to tree
        :param localPath: The path to insert
        :type localPath: list
        :param pathUtility: the Utility of path
        :type pathUtility: int
        :param mapItemToMinimumItemutility: the map storing minimum item utility
        :type mapItemToMinimumItemutility: map
        :param pathCount: the Path count
        :type pathCount: int
        :return: The number of nodes in the tree that have been added or removed from the tree
        :rtype: int
        """
        currentLocalNode = self.root
        RemainingUtility = 0
        NumberOfNodes = 0
        # for item in localPath:
        #     RemainingUtility += mapItemToMinimumItemutility[item] * pathCount
        # for item in localPath:
        #     RemainingUtility -= mapItemToMinimumItemutility[item] * pathCount
        #     child = currentLocalNode.getChildWithId(item)
        #     if child == -1:
        #         NumberOfNodes += 1
        #         currentLocalNode = self.insertNewNode(currentLocalNode, item, pathUtility - RemainingUtility)
        #     else:
        #         child.count += 1
        #         child.nodeUtility += (pathUtility - RemainingUtility)
        #         currentLocalNode = child
        for idx, item in enumerate(localPath):
            for k in range(idx + 1, len(localPath)):
                search = localPath[k]
                RemainingUtility += mapItemToMinimumItemutility[search] * pathCount
            child = currentLocalNode.getChildWithId(item)
            if child == -1:
                NumberOfNodes += 1
                nodeUtility = pathUtility - RemainingUtility
                RemainingUtility = 0
                currentLocalNode = self.insertNewNode(currentLocalNode, item, nodeUtility, pathCount)
            else:
                currentNU = child.nodeUtility
                nodeUtility = currentNU + (pathUtility - RemainingUtility)
                RemainingUtility = 0
                # the path stands for pathCount transactions, all of which pass through the node
                child.count += pathCount
                child.nodeUtility = nodeUtility
                currentLocalNode = child
        return NumberOfNodes

    def insertNewNode(self, currentlocalNode: _UPNode, itemName: int, nodeUtility: int, count: int = 1) -> _UPNode:
        """
        A method to Insert a new node in the UP-Tree as child of a parent node
        :param currentlocalNode: The parent Node
        :type currentlocalNode: UPNode
        :param itemName: name of item in new Node
        :type itemName: int
        :param nodeUtility: Utility of new node
        :type nodeUtility: int
        :param count: the number of transactions that the new node represents
        :type count: int
        :return: The newly created UPNode
        :rtype: _UPNode
        """
        newNode = _UPNode()
        newNode.itemId = itemName
        newNode.count = count
        newNode.nodeUtility = nodeUtility
        newNode.parent = currentlocalNode
        currentlocalNode.childs.append(newNode)
        if not self.hasMoreThanOnePath and len(currentlocalNode.childs) > 1:
            self.hasMoreThanOnePath = True
        if itemName in self.mapItemNodes:
            lastNode = self.mapItemToLastNode[itemName]
            lastNode.nodeLink = newNode
            self.mapItemToLastNode[itemName] = newNode
        else:
            self.mapItemNodes[itemName] = newNode
            self.mapItemToLastNode[itemName] = newNode
        return newNode

    def createHeaderList(self, mapItemToTwu: dict) -> None:
        """
        A Method for creating the list of items in the header table, in descending order of TWU or path utility.
        :param mapItemToTwu: the Utilities of each item
        :type mapItemToTwu: map
        :return: None
        """
        self.headerList = list(self.mapItemNodes.keys())
        # ties are broken by the item, so that the header list follows the order of the items in the paths
        self.headerList = sorted(self.headerList, key=lambda x: (mapItemToTwu[x], x), reverse=True)


from PAMI._candidatePatterns import CandidatePatternsMixin


class UPGrowth(CandidatePatternsMixin, _ab._utilityPatterns):
    r"""High utility pattern mining with the UP-Growth algorithm.

    UP-Growth (Utility Pattern Growth) [1]_ discovers the complete set of high utility itemsets (HUIs) in a
    transactional utility database in two phases. The first phase compresses the database into a utility pattern
    tree (UP-tree) and grows potential high utility itemsets (PHUIs) from conditional UP-trees, in the manner of
    FP-growth; the second phase scans the database once more to compute the exact utility of every PHUI. Unlike the
    one-phase miners EFIM and HMiner, the overestimated node utilities of the tree can produce many PHUIs that are
    not HUIs.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input utility database: the name or URL of a file, or a data frame. Each line of a text file is one
        transaction of the form ``items:transactionUtility:utilities``, in which ``items`` and ``utilities`` are
        lists separated by ``sep`` and ``transactionUtility`` is the sum of the utilities of the transaction, e.g.
        ``bread milk:5:3 2`` for ``sep=' '``. Files in the parquet, feather, json, jsonl and xlsx formats are
        converted to lines of this form, and the format is detected from the extension. A data frame has the columns
        ``Transactions`` (lists of items), ``Utilities`` (lists of utilities) and ``UtilitySum`` (transaction
        utilities).
    minUtil : int or float
        Minimum utility (minUtil), compared with the sum of the utilities of a pattern; it is used as given, so that
        it must be a number.
    sep : str, default='\t'
        Separator of the items and of the utilities in a line of the input files.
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
        Name of the file written by the latest call of :meth:`save` in a text format; None before such a call.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("UPGrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
       - ``minUtil``: a number greater than 0 (a utility).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    EFIM : One-phase mining over projected databases.
    HMiner : One-phase mining over compact utility lists.

    Notes
    -----
    Let :math:`I` be a set of items and let a utility database :math:`UDB` be a list of transactions. Every
    transaction :math:`T \subseteq I` stores, for each item :math:`i \in T`, a positive utility :math:`u(i, T)`, such as
    the quantity of the item multiplied by its unit price. The utility of an itemset :math:`X \subseteq T` in :math:`T`
    is :math:`u(X, T) = \sum_{i \in X} u(i, T)`, and the utility of :math:`X` in the database is
    :math:`u(X) = \sum_{T \in UDB,\, X \subseteq T} u(X, T)`. The transaction utility of :math:`T` is
    :math:`tu(T) = \sum_{i \in T} u(i, T)`, and the transaction-weighted utility (TWU) of :math:`X` is
    :math:`TWU(X) = \sum_{T \in UDB,\, X \subseteq T} tu(T)`. An itemset :math:`X` is a high utility itemset (HUI) if
    :math:`u(X) \geq minUtil`, where minUtil is the user-specified minimum utility. Utility is neither monotone nor
    anti-monotone, so that a superset of a low-utility itemset may be a HUI. However,
    :math:`u(Y) \leq TWU(Y) \leq TWU(X)` for every :math:`Y \supseteq X`, which implies that no superset of an itemset
    whose TWU is below minUtil is a HUI (the transaction-weighted downward-closure property).

    A utility pattern tree (UP-tree) is a prefix tree whose every node stores an item, a count and a node utility,
    an overestimate of the utility of the itemsets that end at the node in the transactions that pass through it. The
    minimum item utility :math:`miu(i)` of an item is the smallest utility :math:`u(i, T)` over the transactions that
    contain it. An itemset whose estimated utility, the sum of the node utilities of its last item in a conditional
    UP-tree, is at least minUtil is a potential high utility itemset (PHUI); every HUI is a PHUI, whereas a PHUI need
    not be a HUI.

    The running example of the utility miners has five transactions over the items bread, milk, butter and jam,
    whose unit prices are 1, 2, 4 and 5:

    ===  ===================================  =====
    TID  items with their utilities           tu(T)
    ===  ===================================  =====
    1    bread (3), milk (2)                  5
    2    bread (1), butter (8), milk (4)      13
    3    bread (2), butter (4)                6
    4    bread (1), milk (2), jam (10)        13
    5    bread (2), butter (4), milk (6)      12
    ===  ===================================  =====

    For example, :math:`u(\{bread, milk\}) = 5 + 5 + 3 + 8 = 21` and
    :math:`TWU(\{bread, milk\}) = 5 + 13 + 13 + 12 = 43`. At minUtil = 20 the HUIs are {bread, milk} (21),
    {bread, butter} (21), {butter, milk} (22) and {bread, butter, milk} (25). No single item is a HUI, since the largest
    utility of an item is :math:`u(\{butter\}) = 16`, which shows that utility is not anti-monotone.

    The complete program was written by Pradeep Pallikila under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    UP-Growth separates the search into a first phase, which overestimates utilities on UP-trees to find the PHUIs,
    and a second phase, which computes their exact utilities. The algorithm has the following steps.

    1. *TWU of the items.* One scan of the database computes the TWU of every item. The items whose TWU is below
       minUtil are discarded (DGU, discarding global unpromising items), since no HUI contains them, and the minimum
       item utility :math:`miu(i)` of every remaining item is recorded.
    2. *Global UP-tree.* Every transaction is reduced to its remaining items, whose sum of utilities is its reorganized
       transaction utility (RTU), and sorted in descending order of TWU (ties by name). It is inserted as a path from
       the root; the node of its :math:`k`-th item receives the RTU minus the utilities of the items after it, that
       is, the utility of the first :math:`k` items (DGN, decreasing global node utilities), and its count grows by
       one. A header table links the nodes of every item.
    3. *Pattern growth (phase I).* For every item :math:`i` of the header table of the UP-tree of a prefix
       :math:`\alpha`, in ascending order of TWU, :math:`\alpha \cup \{i\}` is a candidate, and the sum of the node
       utilities of :math:`i` is its estimated utility. If the estimate is at least minUtil, :math:`\alpha \cup \{i\}`
       is a PHUI and is grown; otherwise it is discarded with all its extensions in this branch, which is safe, since
       the estimate is an upper bound of the utility of every itemset that consists of :math:`\alpha \cup \{i\}` and
       items above the nodes of :math:`i`.
    4. *Local UP-tree.* The prefix paths of the nodes of :math:`i` form the conditional pattern base of
       :math:`\alpha \cup \{i\}`; the path utility of an item is the sum of the node utilities of :math:`i` over the
       paths that contain it. The items whose path utility is below minUtil are removed from every path, and the
       utility of a path decreases by its count times the :math:`miu` of every removed item (DLU, discarding local
       unpromising items). The remaining items are sorted in descending order of path utility and inserted into the
       local UP-tree, in which each node receives the path utility minus the count times the :math:`miu` of the items
       below it (DLN, decreasing local node utilities). Since every subtracted quantity is at most the utility that the
       removed items contribute, the node utilities remain upper bounds, which implies that no HUI is lost.
    5. *Exact utilities (phase II).* A final scan of the database tests every PHUI for containment in every
       transaction and sums its exact utility; the PHUIs whose utility is at least minUtil are the HUIs, which
       :meth:`getPatterns` returns with every item followed by a tab.

    *Invariant.* The utility of a node of a (local) UP-tree is at least the utility, in the transactions that the
    node represents, of every itemset formed by the item of the node, any items on its path to the root and the
    prefix :math:`\alpha` of the tree.

    *Implementation.* In a local UP-tree the count of a node grows by the count of every prefix path inserted through
    it, so that it is the number of transactions that the node represents, which the decrements of DLU and DLN at
    the next level multiply by the minimum item utilities. Phase II tests every PHUI against every transaction, so
    that its cost grows with the product of the number of PHUIs and the size of the database.

    *Running example* (the database of the Examples, minUtil = 20). The TWUs are bread 49, milk 43, butter 31 and
    jam 13, so jam is discarded, and the minimum item utilities are bread 1, milk 2 and butter 4. The global UP-tree
    has the path bread (count 5, node utility 9), milk (4, 21), butter (2, 25) and the branch bread, butter (1, 6).
    {butter} has the estimate 25 + 6 = 31 and is a PHUI; its local UP-tree, built from the paths (bread, milk) with
    utility 25 and (bread) with utility 6, yields the PHUIs {butter, milk} (25), {butter, milk, bread} (25) and
    {butter, bread} (27). {milk} (estimate 21) yields {milk, bread} (21), whereas {bread} (9) is not a PHUI. Of the
    seven candidates, six are PHUIs, and phase II discards {butter} (utility 16) and {milk} (14), which leaves the
    four HUIs.

    References
    ----------
    .. [1] V. S. Tseng, C.-W. Wu, B.-E. Shie and P. S. Yu, "UP-Growth: an efficient algorithm for high utility
       itemset mining," in *Proc. 16th ACM SIGKDD International Conference on Knowledge Discovery and Data
       Mining (KDD)*, 2010, pp. 253-262. https://doi.org/10.1145/1835804.1835839

    Examples
    --------
    >>> rows = ["bread milk:5:3 2", "bread butter milk:13:1 8 4", "bread butter:6:2 4",
    ...         "bread milk jam:13:1 2 10", "bread butter milk:12:2 4 6"]
    >>> with open("utilityDatabase.txt", "w") as f:
    ...     _ = f.write("\n".join(rows) + "\n")
    >>> from PAMI.highUtilityPattern.basic.UPGrowth import UPGrowth
    >>> miner = UPGrowth("utilityDatabase.txt", minUtil=20, sep=" ")
    >>> miner.mine()
    High Utility patterns were generated successfully using UPGrowth algorithm
    >>> for pattern, utility in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), repr(utility))
    'butter\tbread\t' 21
    'butter\tmilk\t' 22
    'butter\tmilk\tbread\t' 25
    'milk\tbread\t' 21

    Every item of a key is followed by a tab, and the utilities are integers. The patterns can also be written to a file,
    or returned as a data frame with the columns ``Patterns`` and ``Utility``:

    >>> miner.save("highUtilityPatterns.txt", fileFormat="txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (4, 2)

    From a terminal, the program reads ``inputFile``, mines it with the integer ``minUtil`` and writes the
    patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.highUtilityPattern.basic.UPGrowth inputFile outputFile minUtil [sep]
    """

    _maxMemory = 0
    _startTime = 0
    _endTime = 0
    _minUtil = 0
    _memoryUSS = float()
    _memoryRSS = float()
    _iFile = " "
    _oFile = " "
    _NumberOfNodes = 0
    _ParentNumberOfNodes = 0
    _sep = " "

    def __init__(self, iFile: str, minUtil: int, sep: str='\t') -> None:
        self._finalPatterns = {}
        self._MapItemToMinimumUtility = {}
        self._MapItemsetsToUtilities = _ab._defaultdict(int)
        self._phuis = []
        self._Database = []
        self._MapItemToTwu = {}
        super().__init__(iFile, minUtil, sep)
        self.oFile = None

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        :return: None
        """
        self._Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'UPGrowth', 'utility')
            data, utilities, utilitySum = [], [], []
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                data = self._iFile['Transactions'].tolist()
            if 'Utilities' in i:
                utilities = self._iFile['Utilities'].tolist()
            if 'UtilitySum' in i:
                utilitySum = self._iFile['UtilitySum'].tolist()
            for k in range(len(data)):
                line = self._sep.join(str(x) for x in data[k]) + ":" + str(utilitySum[k]) + ":" + \
                       self._sep.join(str(x) for x in utilities[k])
                self._Database.append(line)
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    if not line.strip():
                        continue
                    line = line.decode("utf-8")
                    self._Database.append(line)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            if not line.strip():
                                continue
                            self._Database.append(line)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of high utility patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of high utility patterns from the input database.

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
        tree = _UPTree()
        self._NumberOfNodes = 0
        self._ParentNumberOfNodes = 0
        self._MapItemToMinimumUtility = {}
        self._MapItemsetsToUtilities = _ab._defaultdict(int)
        self._phuis = []
        self._MapItemToTwu = {}
        self._creatingItemSets()
        self._finalPatterns = {}
        for line in self._Database:
            line = line.split("\n")[0]
            transaction = line.strip().split(':')
            items = transaction[0].split(self._sep)
            transactionUtility = int(transaction[1])
            for item in items:
                Item = item
                if Item in self._MapItemToTwu:
                    self._MapItemToTwu[Item] += transactionUtility
                else:
                    self._MapItemToTwu[Item] = transactionUtility
        for line in self._Database:
            line = line.split("\n")[0]
            transaction = line.strip().split(':')
            items = transaction[0].split(self._sep)
            utilities = transaction[2].split(self._sep)
            remainingUtility = 0
            revisedTransaction = []
            for idx, item in enumerate(items):
                Item = item
                utility = int(utilities[idx])
                if self._MapItemToTwu[Item] >= self._minUtil:
                    element = _UPItem(Item, utility)
                    revisedTransaction.append(element)
                    remainingUtility += utility
                    if Item in self._MapItemToMinimumUtility:
                        minItemUtil = self._MapItemToMinimumUtility[Item]
                        if minItemUtil >= utility:
                            self._MapItemToMinimumUtility[Item] = utility
                    else:
                        self._MapItemToMinimumUtility[Item] = utility
            # a total order (TWU, then item) gives every transaction the same order of the items in the tree
            revisedTransaction = sorted(revisedTransaction, key=lambda x: (self._MapItemToTwu[x.name], x.name), reverse=True)
            self._ParentNumberOfNodes += tree.addTransaction(revisedTransaction, remainingUtility)
        tree.createHeaderList(self._MapItemToTwu)
        alpha = []
        self._finalPatterns = {}
        # print("number of nodes in parent tree", self.ParentNumberOfNodes)
        self._UPGrowth(tree, alpha)
        # self.phuis = sorted(self.phuis, key=lambda x: len(x))
        # print(self.phuis[0:10])
        for line in self._Database:
            line = line.split("\n")[0]
            transaction = line.strip().split(':')
            items = transaction[0].split(self._sep)
            utilities = transaction[2].split(self._sep)
            mapItemToUtility = {}
            for idx, item in enumerate(items):
                Item = item
                utility = int(utilities[idx])
                if self._MapItemToTwu[Item] >= self._minUtil:
                    mapItemToUtility[Item] = utility
            for itemset in self._phuis:
                l = len(itemset)
                count = 0
                utility = 0
                for item in itemset:
                    if item in mapItemToUtility:
                        utility += mapItemToUtility[item]
                        count += 1
                if count == l:
                    self._MapItemsetsToUtilities[tuple(itemset)] += utility

        for itemset in self._phuis:
            util = self._MapItemsetsToUtilities[tuple(itemset)]
            if util >= self._minUtil:
                s = str()
                for item in itemset:
                    s = s + str(item)
                    s = s + "\t"
                self._finalPatterns[s] = util
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("High Utility patterns were generated successfully using UPGrowth algorithm")

    def _UPGrowth(self, tree: _UPTree, alpha: list) -> None:
        """
        A Method to Mine UP Tree recursively
        :param tree: UPTree to mine
        :type tree: UPTree
        :param alpha: prefix itemset
        :type alpha: list
        :return: None
        """
        for item in reversed(tree.headerList):
            self._recordCandidate(tuple(alpha) + (item,))
            localTree = self._createLocalTree(tree, item)
            node = tree.mapItemNodes[item]
            ItemTotalUtility = 0
            while node != -1:
                ItemTotalUtility += node.nodeUtility
                node = node.nodeLink
            if ItemTotalUtility >= self._minUtil:
                beta = alpha + [item]
                self._phuis.append(beta)
                # str1 = ' '.join(map(str, beta))
                # self.finalPatterns[str1] = ItemTotalUtility
                if len(localTree.headerList) > 0:
                    self._UPGrowth(localTree, beta)

    def _createLocalTree(self, tree: _UPTree, item: int) -> _UPTree:
        """
        A Method to Construct conditional pattern base
        :param tree: the UPtree
        :type tree: UP Tree
        :param item: item that need to construct conditional patterns
        :type item: int
        :return: the conditional pattern based UPTree
        :rtype: _UPTree
        """
        prefixPaths = []
        path = tree.mapItemNodes[item]
        itemPathUtility = {}
        while path != -1:
            nodeUtility = path.nodeUtility
            if path.parent != -1:
                prefixPath = [path]
                ParentNode = path.parent
                while ParentNode.itemId != -1:
                    prefixPath.append(ParentNode)
                    itemName = ParentNode.itemId
                    if itemName in itemPathUtility:
                        itemPathUtility[itemName] += nodeUtility
                    else:
                        itemPathUtility[itemName] = nodeUtility
                    ParentNode = ParentNode.parent
                prefixPaths.append(prefixPath)
            path = path.nodeLink
        localTree = _UPTree()
        for prefixPath in prefixPaths:
            pathUtility = prefixPath[0].nodeUtility
            pathCount = prefixPath[0].count
            localPath = []
            for i in range(1, len(prefixPath)):
                node = prefixPath[i]
                if itemPathUtility[node.itemId] >= self._minUtil:
                    localPath.append(node.itemId)
                else:
                    pathUtility -= pathCount * self._MapItemToMinimumUtility[node.itemId]
            localPath = sorted(localPath, key=lambda x: (itemPathUtility[x], x), reverse=True)
            self._NumberOfNodes += localTree.addLocalTransaction(localPath, pathUtility, self._MapItemToMinimumUtility,
                                                                pathCount)
        localTree.createHeaderList(itemPathUtility)
        return localTree

    def printStats(self) -> None:
        """
        A Method to print number of phuis
        :return: None
        """
        print('number of PHUIS are ' + str(len(self._phuis)))

    PrintStats = _deprecatedMethod('printStats', 'PrintStats')

    def getPatternsAsDataFrame(self) -> _ab._pd.DataFrame:
        """Return the high utility patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Utility``:

            * ``Utility`` (int) -- utility of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.strip().replace('\t', ' '), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Utility'])
        return dataFrame

    def getPatterns(self) -> dict:
        """Return the high utility patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern, each followed by a tab character) to the utility of the pattern (int).
        """
        return self._finalPatterns

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the high utility patterns to a file.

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
        writer = open(self.oFile, 'w+')
        for x, y in self._finalPatterns.items():
            patternsAndSupport = x.strip() + " : " + str(y)
            writer.write("%s\n" % patternsAndSupport)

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

    def printResults(self) -> None:
        """Print the number of high utility patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of High Utility Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = UPGrowth(_ab._sys.argv[1], int(_ab._sys.argv[3]), _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = UPGrowth(_ab._sys.argv[1], int(_ab._sys.argv[3]))
        _ap.mine()
        print("Total number of High Utility Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.highUtilityPattern.basic.UPGrowth inputFile outputFile minUtil [sep]")
        _ab._sys.exit(1)
