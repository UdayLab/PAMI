"""HUPMS: high utility pattern mining in data streams with a sliding window.

The algorithm is implemented by the class :class:`HUPMS`.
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

from PAMI.highUtilityPatternsInStreams import abstract as _hus
import pandas as pd
from functools import reduce
from operator import and_ 
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters

_minSup = str()
_hus._sys.setrecursionlimit(20000)


class _Node:
    """
    A class used to represent a node in the HUS tree

    :Attributes:

        itemName : str
            name of the item

        utility : int
            utility of the item

        children : dict
            dictionary of children of the node

        next : _Node
            pointer to the next node with same item in the tree

        batchIndex : int
            index of the batch with respect to window to which the node belongs

        utility : list
            List of utilities of the node with respect to each batch in the window

        parent : _Node
            pointer to the parent of the node

    :Methods:

        addUtility(utility, batchIndex)
            Adds utility to the node at specified batch index

        removeUtility(utility)
            Removes utility from the node

        shiftUtility()
            Shifts the utility values of the node to the left useful for removing the oldest batch information
    """

    def __init__(self, itemName, utility, batchSize, batchIndex):
        self.itemName = itemName
        self.utility = [0 for _ in range(batchSize)]
        self.children = dict()
        self.next = None
        self.batchIndex = batchIndex
        self.utility[batchIndex] = utility
        self.parent = None

    def addUtility(self, utility, batchIndex):
        """
        Adds utility to the node

        :param utility : Next utility value to be added

        :type utility : int

        :param batchIndex : Index of the batch with respect to window to which the node belongs

        :type batchIndex : int
        """

        self.utility[batchIndex] += utility

    def removeUtility(self, utility):
        """
        Removes utility from the node

        :param utility : Next utility value to be removed

        :type utility : int
        """

        self.utility -= utility

    def shiftUtility(self):
        """
        Shifts the utility values of the node to the left
        """

        self.utility.pop(0)
        self.utility.append(0)


class _HeaderTable:
    """
    A class used to represent the header table of the HUS tree

    :Attributes:

        table : dict
            dictionary of items as keys and list of utility and pointer to the node in the tree as values
            representing the header table

        orderedItems : list
            list of items in the header table in lexicographical order

    :Methods:

        updateUtility(item, utility, node)
            Updates the utility of the item with node pointer in the header table

        addUtility(item, utility)
            Adds utility to the item in the header table

        removeUtility(item, utility)
            Removes utility from the item in the header table

        itemOrdering()
            Orders the items in the header table in lexicographical order
    """

    def __init__(self):
        self.table = dict()
        self.orderedItems = list()

    def updateUtility(self, item, utility, node):
        """
        Updates the utility of the item in the header table

        :param item: name of the item to which utility needs to be updated

        :type item: str

        :param utility: Next utility of the item to be updated

        :type utility: int

        :param node: pointer to the node in the tree to which the item belongs

        :type node: _Node
        """

        if item in self.table:
            self.table[item][0] += utility
            tempNode = self.table[item][1]

            while tempNode.next is not None:
                tempNode = tempNode.next
            
            tempNode.next = node

        else:
            self.table[item] = [utility, node]
    
        self.itemOrdering()

    def addUtility(self, item, utility):
        """
        Adds utility to the item in the header table

        :param item: Name of the item to which utility needs to be added

        :type item: str

        :param utility: Next utility of the item to be added

        :type utility: int
        """
        self.table[item][0] += utility
    

    def removeUtility(self, item, utility):
        """
        Removes utility from the item in the header table

        :param item: Name of the item to which utility needs to be removed

        :type item: str

        :param utility: The utility of the item to be removed

        :type utility: int
        """
        self.table[item][0] -= utility

        if self.table[item][0] == 0:
            del self.table[item]

        self.itemOrdering()

    def itemOrdering(self):
        """
        Orders the items in the header table in lexicographical order
        """        
        self.orderedItems = list(sorted(self.table.keys()))

class _HUSTree:

    """
    A class used to represent the HUS tree

    :Attributes:

        root : _Node
            root node of the tree

        headerTable : _HeaderTable
            header table of the tree

        batchSize : int
            size of the batch

        windowSize : int
            size of the window

        batchIndex : int
            index of the current batch with respect to window

        windowUtility : int
            utility of the current window

    :Methods:

        addTransaction(transaction, utility)
            Adds transaction to the tree

        removeBatch()
            Removes the oldest batch from the tree

        removeBatchUtility()
            Removes the utility of the oldest batch from each subtree

    """

    def __init__(self, batchSize, windowSize):
        self.root = _Node(None, 0, batchSize, 0)
        self.headerTable = _HeaderTable()
        self.batchSize = batchSize
        self.windowSize = windowSize
        self.batchIndex = 0
        self.windowUtility = 0

    def addTransaction(self, transaction, utility):
        """
        Adds transaction to the tree

        :param transaction: list of items in the transaction

        :type transaction: list

        :param utility: Next utility of the transaction

        :type utility: int
        """
        transaction.sort()
        currentNode = self.root
        self.windowUtility += utility
        for item in transaction:
            if item in currentNode.children:
                currentNode = currentNode.children[item]
                currentNode.addUtility(utility, self.batchIndex)
                self.headerTable.addUtility(item, utility)

            else:
                newNode = _Node(item, utility, self.batchSize, self.batchIndex)
                currentNode.children[item] = newNode
                newNode.parent = currentNode
                self.headerTable.updateUtility(item, utility, newNode)
                currentNode = newNode

    def removeBatch(self):

        """
        Removes the oldest batch from the tree
        """

        currentNode = self.root

        curChilds = list(currentNode.children.keys())

        for child in curChilds:
            self.windowUtility -= currentNode.children[child].utility[0]
            self.removeBatchUtility(currentNode.children[child])

            if sum(currentNode.children[child].utility) == 0:
                del currentNode.children[child]


    def removeBatchUtility(self, tempNode):
        
        """
        Removes the utility of the oldest batch from each subtree

        :param tempNode:  pointer to the node in the tree

        :type tempNode: _Node
        """
        if tempNode is None:
            return

        for item in tempNode.children:
            self.removeBatchUtility(tempNode.children[item])

        curBatchUtility = tempNode.utility[0]
        tempNode.shiftUtility()

        if sum(tempNode.utility) == 0:
            if tempNode.itemName in self.headerTable.table:
                curNode = self.headerTable.table[tempNode.itemName][1]

                if curNode == tempNode:
                    self.headerTable.table[tempNode.itemName][1] = tempNode.next

                else:
                    while curNode is not None and curNode.next is not tempNode:
                        curNode = curNode.next

                    if curNode is not None:
                        curNode.next = tempNode.next
        
        self.headerTable.removeUtility(tempNode.itemName, curBatchUtility)

        curChilds = list(tempNode.children.keys())
        for child in curChilds:
            if sum(tempNode.children[child].utility) == 0:
                del tempNode.children[child]

    
from PAMI._candidatePatterns import CandidatePatternsMixin


class HUPMS(CandidatePatternsMixin, _hus._highUtilityPatternStreamMining):
    r"""High utility pattern mining over data streams with the HUPMS algorithm.

    HUPMS (High Utility Pattern Mining over Stream data) [1]_ discovers the high utility itemsets (HUIs) of every
    sliding window of a transactional data stream. It keeps the transactions of the current window in a prefix
    tree, the HUS-tree, whose nodes store one transaction-weighted utility per pane, so that the tree is updated by
    removing the oldest pane and adding the newest one instead of being rebuilt for every window.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input data stream: the name of a file, or a data frame. Each line of a text file is one transaction of the
        form ``items:transactionUtility:utilities``, in which ``items`` and ``utilities`` are lists separated by
        ``sep`` and ``transactionUtility`` is the sum of the utilities of the transaction, e.g. ``bread milk:5:3 2``
        for ``sep=' '``; the utilities may be real numbers. Files in the parquet, feather, json, jsonl and xlsx
        formats are converted to lines of this form, and the format is detected from the extension. A data frame has
        the columns ``Transactions`` (lists of items), ``Utilities`` (lists of utilities) and ``UtilitySum``
        (transaction utilities). A stream with fewer than windowSize * paneSize transactions has no complete window,
        so that no patterns are found.
    outFile : str or os.PathLike
        Name of the output file that :meth:`save` writes by default.
    minUtil : int, float or str
        Minimum utility (minUtil) of a pattern in a window; it is converted with ``float``.
    windowSize : int or str
        Number of panes in a window; it is converted with ``int``.
    paneSize : int or str
        Number of transactions in a pane; it is converted with ``int``.
    sep : str, default=','
        Separator of the items and of the utilities in a line of the input file.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("HUPMS", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
       - ``outFile``: the output file, written by save().
       - ``minUtil``: a number greater than 0 (a utility).
       - ``windowSize``: an int of at least 1 (panes per window).
       - ``paneSize``: an int of at least 1 (transactions per pane).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``oFile`` (use ``outFile``). They are still accepted, with a DeprecationWarning,
       and will be removed in a future version.

    See Also
    --------
    SHUGrowth : Sliding-window mining with the tighter bounds of the SHU-tree.
    EFIM : High utility itemsets of a static database.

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

    A data stream is a sequence of transactions :math:`T_0, T_1, \ldots`. It is divided into panes (batches)
    of paneSize consecutive transactions, and a sliding window :math:`W` holds windowSize consecutive panes; after the
    patterns of a window are reported, the window slides by one pane, so that the oldest pane is removed and the next
    one is added. An itemset :math:`X` is a high utility itemset of :math:`W` if
    :math:`u_W(X) = \sum_{T \in W,\, X \subseteq T} u(X, T) \geq minUtil`, and the patterns of every window are reported
    separately. The windows are identified by the 0-based index of their first transaction and the index after their
    last one; the last transactions that do not fill a whole pane are not mined.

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

    With windowSize = 2 and paneSize = 1 the windows are :math:`\{T_1, T_2\}`, :math:`\{T_2, T_3\}`,
    :math:`\{T_3, T_4\}` and :math:`\{T_4, T_5\}`, identified as (0, 2), (1, 3), (2, 4) and (3, 5). At minUtil = 12, for
    example, the HUIs of (1, 3) are {butter} (12), {butter, milk} (12), {bread, butter} (15) and {bread, butter, milk}
    (13).

    The code is written by Vipul Chhabra under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    HUPMS separates the mining of every window into a generation phase, which finds by pattern growth every itemset
    whose TWU in the window is at least minUtil, and a verification phase, which computes the exact utilities of these
    candidates; the HUS-tree is updated incrementally between two windows. The algorithm has the following steps.

    1. *Reading the stream.* The transactions, their item utilities and their transaction utilities are read into
       lists, and every transaction is also stored as a dictionary from its items to their utilities, which the
       verification phase uses.
    2. *Construction of the HUS-tree.* The first windowSize * paneSize transactions are inserted into the HUS-tree, a
       prefix tree in which every transaction is a path whose items are in lexicographic order. Every node keeps a list
       of windowSize entries, one per pane, and adds :math:`tu(T)` to the entry of the pane of :math:`T`; a header
       table stores, for every item, its TWU in the window and a linked list of its nodes.
    3. *Generation of the candidates.* The items of a (conditional) tree are visited in reverse lexicographic order.
       For an item :math:`x` whose header value is at least minUtil, the pattern :math:`\{x\} \cup S` of the current
       suffix :math:`S` is a candidate. The prefix paths of the nodes of :math:`x`, each weighted by the sum of the
       pane entries of its node, form the conditional pattern base of :math:`x`; the items whose TWU in this base is
       below minUtil are removed, and the remaining paths form the conditional HUS-tree, in which the pane entries are
       merged into one, and which is mined recursively. The pruning is safe, since
       :math:`u_W(Y) \leq TWU_W(Y) \leq TWU_W(\{x\} \cup S)` for every :math:`Y \supseteq \{x\} \cup S`.
    4. *Verification.* A scan of the transactions of the window computes the exact utility :math:`u_W(X)` of every
       candidate :math:`X`, and the candidates with :math:`u_W(X) \geq minUtil` are the HUIs of the window.
    5. *Sliding the window.* The entries of the oldest pane are subtracted from the header table, the entries of every
       node are shifted by one position, and the nodes whose entries are all zero are removed together with their
       header links; the transactions of the next pane are then inserted into the last entry.
    6. *Termination.* Mining stops when the stream has no further complete pane. :meth:`getPatterns` returns the HUIs
       of every window, keyed by the window.

    *Invariant.* Before the generation phase of a window :math:`W`, the sum of the entries of a node is the sum of
    :math:`tu(T)` over the transactions of :math:`W` whose prefix is the path from the root to the node, so that the
    header value of an item is its TWU in :math:`W`. Since a candidate is accepted only after its exact utility is
    computed, every reported pattern is a HUI of its window, and the TWU bound ensures that no HUI is missed.

    *Running example* (the stream of the Examples, minUtil = 12, windowSize = 2, paneSize = 1). In window (0, 2), the
    TWUs are bread 18, butter 13 and milk 18, so that no item is pruned. Pattern growth from milk, butter and bread
    yields seven candidates, {milk}, {butter, milk}, {bread, butter, milk}, {bread, milk}, {butter}, {bread, butter}
    and {bread}, whose exact utilities are 6, 12, 13, 10, 8, 9 and 4; hence the HUIs of the window are
    {bread, butter, milk} (13) and {butter, milk} (12). The windows (1, 3), (2, 4) and (3, 5) give 7, 7 and 11
    candidates, so that :meth:`getNumberOfCandidates` returns 32 and 11 patterns are found in the four windows.

    References
    ----------
    .. [1] C. F. Ahmed, S. K. Tanbeer, B.-S. Jeong and H.-J. Choi, "Interactive mining of high utility patterns
       over data streams," *Expert Systems with Applications*, vol. 39, no. 15, pp. 11979-11991, 2012.
       https://doi.org/10.1016/j.eswa.2012.03.062

    Examples
    --------
    >>> rows = ["bread milk:5:3 2", "bread butter milk:13:1 8 4", "bread butter:6:2 4",
    ...         "bread milk jam:13:1 2 10", "bread butter milk:12:2 4 6"]
    >>> with open("utilityDatabase.txt", "w") as f:
    ...     _ = f.write("\n".join(rows) + "\n")
    >>> from PAMI.highUtilityPatternsInStreams.HUPMS import HUPMS
    >>> miner = HUPMS("utilityDatabase.txt", "patterns.txt", minUtil=12, windowSize=2, paneSize=1, sep=" ")
    >>> miner.mine()
    High Utility patterns were generated successfully using HUPMS algorithm
    >>> for window, patterns in miner.getPatterns().items():
    ...     print(window, sorted((" ".join(sorted(p)), u) for p, u in patterns))
    (0, 2) [('bread butter milk', 13.0), ('butter milk', 12.0)]
    (1, 3) [('bread butter', 15.0), ('bread butter milk', 13.0), ('butter', 12.0), ('butter milk', 12.0)]
    (2, 4) [('bread jam milk', 13.0), ('jam milk', 12.0)]
    (3, 5) [('bread butter milk', 12.0), ('bread jam milk', 13.0), ('jam milk', 12.0)]

    The patterns can also be written to ``outFile``, or returned as a data frame with one
    row per pattern and window:

    >>> miner.save(fileFormat="txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (11, 4)

    From a terminal, the program reads ``inputFile``, mines it with ``minUtil``, ``windowSize`` and
    ``paneSize`` and writes the patterns to ``outputFile`` and to ``result.csv``; the optional
    ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.highUtilityPatternsInStreams.HUPMS inputFile outputFile minUtil windowSize paneSize [sep]
    """

    __startTime = float()
    __endTime = float()
    _minUtil = str()
    _iFile = " "
    _oFile = " "
    _sep = " "
    __memoryUSS = float()
    __memoryRSS = float()
    __tree = None
    __windowSize = 0
    __paneSize = 0

    @_renamedParameters('oFile')
    def __init__(self, iFile, outFile, minUtil, windowSize, paneSize, sep = ","):
        self.__finalPatterns = {}
        self.__transactions = []
        self.__utilities = []
        self.__utilitySum = []
        super().__init__(iFile, minUtil, windowSize, paneSize, sep)
        self._oFile = outFile

    def _createItemsets(self):
        """
        Storing the complete transactions of the database/input file in a transaction variable
        """
        self._transactions, self._utilities, self._utilitySum = [], [], []
        if isinstance(self._iFile, _hus._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'HUPMS', 'utility')
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                # a copy of every transaction, since the tree sorts the lists of items in place
                self._transactions = [list(x) for x in self._iFile['Transactions'].tolist()]
            if 'Utilities' in i:
                self._utilities = self._iFile['Utilities'].tolist()
            if 'UtilitySum' in i:
                self._utilitySum = self._iFile['UtilitySum'].tolist()
        if isinstance(self._iFile, str):
            if _hus._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    if not line.strip():
                        continue
                    line = line.decode("utf-8")
                    line = line.split("\n")[0]
                    parts = line.split(":")
                    items = parts[0].split(self._sep)
                    self._transactions.append([x for x in items if x])
                    utilities = parts[2].split(self._sep)
                    utilities = [float(x) for x in utilities]
                    self._utilities.append(utilities)
                    self._utilitySum.append(float(parts[1]))
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            if not line.strip():
                                continue
                            line = line.split("\n")[0]
                            parts = line.split(":")
                            items = parts[0].split(self._sep)
                            self._transactions.append([x for x in items if x])
                            utilities = parts[2].split(self._sep)
                            utilities = [float(x) for x in utilities]
                            self._utilities.append(utilities)
                            self._utilitySum.append(float(parts[1]))
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def createPrefixBranch(self, root):
        """
        Creates the prefix branch of the node

        :param root: pointer to the root node of the sub-tree

        :type root: Node

        :return stack: list of the nodes in prefix branch

        :rtype: list

        :return curUtil: Utility of the prefix branch

        :rtype: int
        """
        stack = []

        while root is not None:
            stack.append(root)
            root = root.parent

        chosenItemset = stack[0]
        curUtil = sum(chosenItemset.utility)
        return stack, curUtil

    def fixUtility(self, root):
        """
        Fixes the utility of the nodes in the tree by merging the utility values

        :param root : pointer to the root node of the subtree

        :type root: Node
        """
        
        if root is None:
            return
        
        if len(root.utility) > 1:
            root.utility = [sum(root.utility)]

        for child in root.children:
            self.fixUtility(root.children[child])

    def createConditionalTree(self, root, transactions, minUtil):
        """
        Creates the conditional tree for the given prefix tree

        :param root: pointer to the root node of the prefix tree

        :type root: Node

        :param transactions: list of transactions in prefix tree

        :type transactions: list

        :param minUtil: minimum utility threshold

        :type minUtil: int


        :return tempTree: conditional tree for the given prefix tree

        :rtype: _HUSTree
        """
        
        for transaction in transactions:
            # a new list, since removing items from the list that is iterated over would skip the item after each
            transaction["transaction"] = [item for item in transaction["transaction"]
                                          if root.headerTable.table[item][0] >= minUtil]

        tempTree = _HUSTree(1, 1)
        for transaction in transactions:
            if len(transaction["transaction"]) != 0:
                tempTree.addTransaction(transaction["transaction"], transaction["utility"])

        self.fixUtility(tempTree.root)

        return tempTree
    
    def contains(self, superset, subset):
        """
        Checks if the superset contains the subset

        :param superset: list of items in the superset

        :type superset: list

        :param subset: list of items in the subset

        :type subset: list

        :return bool: True if the superset contains the subset, False otherwise

        :rtype: bool
        """
     
        return reduce(and_, [i in superset for i in subset])

    def treeGenerations(self, root, netUtil, candidatePattern, curItem = None):
        """
        Generates the tree of the high utility patterns

        :param root: pointer to the root of the tree

        :type root: _Node

        :param netUtil: Net utility of the transaction

        :type netUtil: int

        :param candidatePattern: Candidate patterns generated with utility

        :type candidatePattern: list

        :param curItem: list of items in the current itemsets

        :type curItem: list
        """

        if root is None:
            return


        for item in reversed(root.headerTable.orderedItems):
            if root.headerTable.table[item][0] >= netUtil:
                prefixBranches = []

                tempNode = root.headerTable.table[item][1]

                while tempNode is not None:
                    curPrefixBranch, curUtil = self.createPrefixBranch(tempNode)
                    prefixBranches.append([curPrefixBranch, curUtil])
                    tempNode = tempNode.next
                
                prefixTree = _HUSTree(1, 1)
                completeTransactions = []

                for branch in prefixBranches:
                    transaction = []
                    for node in reversed(branch[0][1:-1]):
                        transaction.append(node.itemName)

                    prefixTree.addTransaction(transaction, branch[1])

                    completeTransactions.append({"transaction" : transaction, "utility" : branch[1]})

                conditionalTree = self.createConditionalTree(prefixTree, completeTransactions, netUtil)

                newItemset = [] if curItem is None else curItem.copy()
                newItemset.append(item)
                self._recordCandidate(newItemset)

                if len(newItemset) not in candidatePattern:
                    candidatePattern[len(newItemset)] = [newItemset]

                else:
                    candidatePattern[len(newItemset)].append(newItemset)

                if len(conditionalTree.headerTable.table) != 0:
                    self.treeGenerations(conditionalTree, netUtil, candidatePattern, newItemset)

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of high utility patterns of every window.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of high utility patterns of every window from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`.


        Raises
        ------
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        #global _minUtil
        self._resetCandidatePatterns()
        # the patterns of an earlier run, of this object or of another one, are not kept
        self.__finalPatterns = {}
        self.__startTime = _hus._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._minUtil is None:
            raise Exception("Please enter the Minimum Support")
        if self._windowSize is None:
            raise Exception("Please enter the Window Size")
        if self._paneSize is None:
            raise Exception("Please enter the Pane Size")
        self.__windowSize = int(self._windowSize)
        self.__paneSize = int(self._paneSize)

        self._createItemsets()
        self._minUtil = float(self._minUtil)
        self.__tree = _HUSTree(self.__windowSize, self.__paneSize)

        transactionwiseUtility = []

        for i in range(len(self._transactions)):
            curTrans = {}
            for j in range(len(self._transactions[i])):
                curTrans[self._transactions[i][j]] = self._utilities[i][j]
            transactionwiseUtility.append(curTrans)

        # a stream shorter than one window has no complete window, and so no patterns
        numberOfWindowTransactions = self.__windowSize * self.__paneSize
        if len(self._transactions) < numberOfWindowTransactions:
            numberOfWindowTransactions = 0
        for i in range(0, self.__windowSize if numberOfWindowTransactions else 0):
            self.__tree.batchIndex = i
            for j in range(0, self.__paneSize):
                self.__tree.addTransaction(self._transactions[i * self.__paneSize + j],
                                           self._utilitySum[i * self.__paneSize + j])

        startIndex = 0
        endIndex = self.__windowSize * self.__paneSize

        while endIndex <= len(self._transactions):

            filteredItemsets = {}

            self.treeGenerations(self.__tree, self._minUtil, filteredItemsets)

            results = []

            for itemSetLen in filteredItemsets:
                for itemSet in filteredItemsets[itemSetLen]:
                    itemSetUtility = 0
                    for transId in range(startIndex, endIndex):
                        if self.contains(list(transactionwiseUtility[transId].keys()), itemSet):
                            for item in itemSet:
                                itemSetUtility += transactionwiseUtility[transId][item]

                    if itemSetUtility >= self._minUtil:
                        results.append([itemSet, itemSetUtility])

            self.__finalPatterns[(startIndex, endIndex)] = results

            if endIndex + self.__paneSize > len(self._transactions):
                break

            self.__tree.removeBatch()

            for i in range(0, self.__paneSize):
                self.__tree.addTransaction(self._transactions[endIndex + i], self._utilitySum[endIndex + i])

            startIndex += self.__paneSize
            endIndex += self.__paneSize

        self.__endTime = _hus._time.time()
        self.__memoryUSS = float()
        self.__memoryRSS = float()
        process = _hus._psutil.Process(_hus._os.getpid())
        self.__memoryUSS = process.memory_full_info().uss
        self.__memoryRSS = process.memory_info().rss
        print("High Utility patterns were generated successfully using HUPMS algorithm")

    def printTree(self, root, level = 0):
        """
        Prints the tree in a readable format.

        :param root: CPSTreeNode object for the root of the tree

        :type root: _Node

        :param level: Current level of the root node

        :type level: int
        """

        print('  ' * level, level, root.itemName, root.utility, root.parent.itemName if root.parent else None )
        
        for child in root.children.values():
            self.printTree(child, level + 1)

    def getMemoryRSS(self):
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """
        return self.__memoryRSS

    def getMemoryUSS(self):
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """
        return self.__memoryUSS

    def getPatterns(self):
        """Return the high utility patterns of every window found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each window, a tuple ``(start, end)`` of the index of its first transaction and the index after its last
            one, to a list of ``[pattern, utility]`` pairs, in which the pattern is a list of str and the utility a float
            (an int for a data frame with integer utilities).
        """
        return self.__finalPatterns

    def getPatternsAsDataFrame(self):
        """Return the high utility patterns as a data frame, one row per pattern and window.

        Returns
        -------
        pandas.DataFrame
            Columns ``Window Start Index`` and ``Window End Index`` (int, the window), ``Pattern`` (str, the items joined by
            a space) and ``Utility`` (float, the utility of the pattern in the window).
        """

        dataframe = {}
        data = []
        for x, y in self.__finalPatterns.items():
            for pattern in y:
                patternString = ' '.join(pattern[0])
                data.append([x[0], x[1], patternString, pattern[1]])
        dataframe = pd.DataFrame(data, columns=['Window Start Index', 'Window End Index', 'Pattern', 'Utility'])
        return dataframe

    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """

        return self.__endTime - self.__startTime

    def printResults(self):
        """Print the number of high utility patterns of every window, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Windows Processed:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


    def save(self, outFile=None, fileFormat="csv"):
        """Write the high utility patterns of every window to a file.

        Parameters
        ----------
        outFile : str, os.PathLike or None, default=None
            Name of the output file; None writes to the ``oFile`` given to the constructor.
        fileFormat : str, default='csv'
            Format of the output file: ``'csv'``, ``'tsv'``, ``'txt'``, ``'parquet'``, ``'feather'``, ``'json'``, ``'jsonl'`` or ``'xlsx'``.
        """
        if outFile is not None:
            self._oFile = outFile
        if not _dbIO.isTextFormat(fileFormat):
            # one row for every pattern of every window
            _dbIO.saveTable(self.getPatternsAsDataFrame(), self._oFile, fileFormat)
            return
        with open(self._oFile, 'w+') as writer:
            for x, y in self.__finalPatterns.items():
                writer.write("Window Start Index : %s , End Index : %s \n" % (x[0], x[1]))
                for pattern in y:
                    patternString = '\t'.join(pattern[0])
                    patternString += '\t' + ":" + '\t' + str(pattern[1])
                    writer.write("%s \n" % patternString)


if __name__ == "__main__":
    _ap = str()
    if len(_hus._sys.argv) == 6 or len(_hus._sys.argv) == 7:
        if len(_hus._sys.argv) == 7:
            _ap = HUPMS(_hus._sys.argv[1], _hus._sys.argv[2], _hus._sys.argv[3], _hus._sys.argv[4], _hus._sys.argv[5], _hus._sys.argv[6])
        if len(_hus._sys.argv) == 6:
            _ap = HUPMS(_hus._sys.argv[1], _hus._sys.argv[2], _hus._sys.argv[3], _hus._sys.argv[4], _hus._sys.argv[5])
        _ap.mine()
        print("Total number of Windows Processes:", len( _ap.getPatterns()))

        _ap.getPatternsAsDataFrame().to_csv("result.csv", index = False, sep='\t')
        _ap.save()
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.highUtilityPatternsInStreams.HUPMS inputFile outputFile minUtil windowSize paneSize [sep]")
        _hus._sys.exit(1)
