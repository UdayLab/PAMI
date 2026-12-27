"""RSFPGrowth: relative frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`RSFPGrowth`.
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

#from PAMI.relativeFrequentPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator
#import pandas as pd

from PAMI.relativeFrequentPattern.basic import abstract as _ab
import pandas as pd
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO


class _Node:
    """
    A class used to represent the node of frequent Pattern tree

    :Attributes:

        itemId: int
            storing item of a node
        counter: int
            To maintain the support of node
        parent: node
            To maintain the parent of every node
        child: list
            To maintain the children of node
        nodeLink : node
            Points to the node with same itemId

    :Methods:

        getChild(itemName)
            returns the node with same itemName from frequent Pattern tree
    """

    def __init__(self) -> None:
        self.itemId = -1
        self.counter = 1
        self.parent = None
        self.child = []
        self.nodeLink = None

    def getChild(self, itemName: int) -> Union[None, '_Node']:
        """
        Retrieving the child from the tree

        :param itemName: name of the child
        :type itemName: list
        :return: returns the node with same itemName from frequentPatternTree
        :rtype: None or Node

        """
        for i in self.child:
            if i.itemId == itemName:
                return i
        return None


class _Tree:
    """
    A class used to represent the frequentPatternGrowth tree structure

    :Attributes:

        headerList : list
            storing the list of items in tree sorted in ascending of their supports
        mapItemNodes : dictionary
            storing the nodes with same item name
        mapItemLastNodes : dictionary
            representing the map that indicates the last node for each item
        root : Node
            representing the root Node in a tree

    :Methods:

        createHeaderList(items,minSup)
            takes items only which are greater than minSup and sort the items in ascending order
        addTransaction(transaction)
            creating transaction as a branch in frequentPatternTree
        fixNodeLinks(item,newNode)
            To create the link for nodes with same item
        printTree(Node)
            gives the details of node in frequentPatternGrowth tree
        addPrefixPath(prefix,port,minSup)
           It takes the items in prefix pattern whose support is >=minSup and construct a subtree
    """

    def __init__(self) -> None:
        self.headerList = []
        self.mapItemNodes = {}
        self.mapItemLastNodes = {}
        self.root = _Node()

    def addTransaction(self, transaction: List[int]) -> None:
        """
        Adding transaction into tree

        :param transaction: it represents the one transaction in database
        :type transaction: list
        :return: None
        """

        # This method taken a transaction as input and returns the tree
        current = self.root
        for i in transaction:
            child = current.getChild(i)
            if not child:
                newNode = _Node()
                newNode.itemId = i
                newNode.parent = current
                current.child.append(newNode)
                self.fixNodeLinks(i, newNode)
                current = newNode
            else:
                child.counter += 1
                current = child

    def fixNodeLinks(self, item: int, newNode: '_Node') -> None:
        """
        Fixing node link for the newNode that inserted into frequentPatternTree

        :param item: it represents the item of newNode
        :type item: int
        :param newNode: it represents the newNode that inserted in frequentPatternTree
        :type newNode: Node
        :return: None

        """
        if item in self.mapItemLastNodes.keys():
            lastNode = self.mapItemLastNodes[item]
            lastNode.nodeLink = newNode
        self.mapItemLastNodes[item] = newNode
        if item not in self.mapItemNodes.keys():
            self.mapItemNodes[item] = newNode

    def printTree(self, root: '_Node') -> None:
        """
        Print the details of Node in frequentPatternTree

        :param root: it represents the Node in frequentPatternTree
        :type root: Node
        :return: None

        """

        # this method is used print the details of tree
        if not root.child:
            return
        else:
            for i in root.child:
                print(i.itemId, i.counter, i.parent.itemId)
                self.printTree(i)

    def createHeaderList(self, __mapSupport: Dict[int, int], minSup: float) -> None:
        """
        To create the headerList

        :param __mapSupport: it represents the items with their supports
        :type __mapSupport: dictionary
        :param minSup: it represents the minSup
        :param minSup: float
        :return: None
        """
        # the frequentPatternTree always maintains the header table to start the mining from leaf nodes
        t1 = []
        for x, y in __mapSupport.items():
            if y >= minSup:
                t1.append(x)
        __itemSetBuffer = [k for k, v in sorted(__mapSupport.items(), key=lambda _x: _x[1], reverse=True)]
        self.headerList = [i for i in t1 if i in __itemSetBuffer]

    def addPrefixPath(self, prefix: List['_Node'], __mapSupportBeta: Dict[int, int], minSup: float) -> None:
        """
        To construct the conditional tree with prefix paths of a node in frequentPatternTree

        :param prefix: it represents the prefix items of a Node
        :type prefix: list
        :param __mapSupportBeta: it represents the items with their supports
        :param __mapSupportBeta: dictionary
        :param minSup: to check the item meets with minSup
        :param minSup: float
        """
        # this method is used to add prefix paths in conditional trees of frequentPatternTree
        pathCount = prefix[0].counter
        current = self.root
        prefix.reverse()
        for i in range(0, len(prefix) - 1):
            pathItem = prefix[i]
            if __mapSupportBeta.get(pathItem.itemId) >= minSup:
                child = current.getChild(pathItem.itemId)
                if not child:
                    newNode = _Node()
                    newNode.itemId = pathItem.itemId
                    newNode.parent = current
                    newNode.counter = pathCount
                    current.child.append(newNode)
                    current = newNode
                    self.fixNodeLinks(pathItem.itemId, newNode)
                else:
                    child.counter += pathCount
                    current = child


from PAMI._candidatePatterns import CandidatePatternsMixin


class RSFPGrowth(CandidatePatternsMixin, _ab._frequentPatterns):
    r"""Relative frequent pattern mining with the RSFP-growth algorithm.

    RSFPGrowth discovers the frequent patterns with relative support [1]_ in a transactional database. The relative
    support of a pattern compares its support with the support of its least frequent item, so that a pattern of
    rare items whose items nearly always occur together is found without lowering minSup for all items. The
    algorithm grows the patterns from conditional frequent-pattern trees, as FP-growth does, and uses the minimum
    relative support to raise the support threshold of the items of each conditional tree.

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
    minRS : float or str
        Minimum relative support (minRS), a proportion in [0, 1]; it is converted with ``float``.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("RSFPGrowth", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``minRS``: a number in (0, 1].
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    CFPGrowth : Frequent patterns under multiple minimum item supports.
    CoMine : Correlated patterns by all-confidence.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`. The relative support of :math:`X` is

    .. math::

       RS(X) = \frac{sup(X)}{\min_{i \in X} sup(\{i\})},

    and :math:`X` is a relative frequent pattern if :math:`sup(X) \geq minSup` and :math:`RS(X) \geq minRS`. A single
    item has relative support 1.

    An FP-tree is a prefix tree whose root is empty and whose every other node stores an item and a count; the
    conditional pattern base of an item :math:`x` in the FP-tree of a suffix :math:`S` is the multiset of the prefix
    paths of the nodes of :math:`x`, and its FP-tree is the conditional FP-tree of :math:`\{x\} \cup S`.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example

       The running example of the transactional miners: five transactions over the items bread, butter, jam and milk.

    The complete program was written by B. Sai Chitra under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    RSFP-growth follows FP-growth, but tests the relative support of every pattern that it generates and raises the
    support threshold of the items of each conditional pattern base with minRS. The algorithm has the following
    steps.

    1. *Support of the items.* One scan of the database counts the support of every item (an item repeated in a
       transaction is counted once). The items whose support is below minSup are removed, since no superset of them
       is frequent, and the others are ranked in descending order of support (ties in order of first occurrence).
    2. *Construction of the FP-tree.* Every transaction, reduced to its frequent items and sorted by rank, is inserted
       as a path from the root; the nodes of every item are chained by node links from a header table, so that the
       ancestors of a node are always more frequent items than the item of the node.
    3. *Pattern growth.* The items of the FP-tree of a suffix :math:`S` (initially empty) are visited from the least
       to the most frequent. For an item :math:`x`, the pattern :math:`X = \{x\} \cup S` has the support
       :math:`sup(X)` stored in the support map of the tree, and it is output if
       :math:`RS(X) = sup(X) / \min_{i \in X} sup(\{i\}) \geq minRS`. Its conditional pattern base is collected
       through the node links, but an ancestor :math:`y` is kept only if
       :math:`sup(\{y\} \cup S) \geq CminSup = \max(minSup, minRS \cdot sup(X))`, and the items of the base whose
       local support is below minSup are not inserted into the conditional FP-tree of :math:`X`, which is mined
       recursively.
    4. *Single paths.* When an FP-tree is one path, every combination of its nodes, together with the suffix, is
       generated at once with the count of its deepest selected node as support, and is output if its relative
       support reaches minRS.
    5. *Termination.* A branch ends when the conditional FP-tree is empty. The items of a pattern key appear in the
       order of the growth, the suffix item first, each followed by ``sep``.

    *Pruning.* Every extension :math:`Z \supseteq X \cup \{y\}` of the branch adds only ancestors, which are
    more frequent than :math:`x`, so that :math:`\min_{i \in Z} sup(\{i\}) = \min_{i \in X} sup(\{i\}) \geq
    sup(X)`. Hence :math:`RS(Z) \geq minRS` implies :math:`sup(\{y\} \cup S) \geq sup(Z) \geq minRS \cdot
    sup(X)`, which shows that an ancestor below CminSup belongs to no relative frequent extension and that the
    pruning is safe. The code tests the support of :math:`\{y\} \cup S` rather than the tighter support of
    :math:`\{y\} \cup X`, and the measure :math:`sup(X)` rather than :math:`\min_{i \in X} sup(\{i\})`, so that
    the bound is looser than possible but complete. A candidate is a pattern whose support and relative support
    are computed and tested: every item of the first scan, every item of a conditional pattern base (with the
    suffix) and every combination of two or more nodes of a single-path conditional tree;
    :meth:`getNumberOfCandidates` counts them.

    *Running example* (the database of the Examples, minSup = 2, minRS = 0.5). The first scan gives the supports
    bread 5, milk 4, butter 3 and jam 1, so that jam is removed. The FP-tree has the path bread:5, milk:4, butter:2
    and the branch bread:5, butter:1. For butter, :math:`CminSup = \max(2, 0.5 \cdot 3) = 2`, and its conditional
    FP-tree is the single path bread:3, milk:2, which yields (butter, bread) with support 3 and relative support 1,
    and (butter, milk) and (butter, bread, milk), each with support 2 and relative support 2/3. For milk the
    conditional FP-tree is bread:4, which yields (milk, bread) with relative support 1. Together with the three
    items, seven patterns are found. The candidates are the four items, (butter, milk) and (butter, bread) of the
    conditional base of butter, the combination (butter, bread, milk) of its single path and (milk, bread), so
    :meth:`getNumberOfCandidates` returns 8.

    References
    ----------
    .. [1] R. U. Kiran and M. Kitsuregawa, "Towards efficient discovery of frequent patterns with relative support," in
       *Proc. International Conference on Management of Data (COMAD)*, 2012.
       http://comad.in/comad2012/pdf/kiran.pdf

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.relativeFrequentPattern.basic.RSFPGrowth import RSFPGrowth
    >>> miner = RSFPGrowth(db, minSup=2, minRS=0.5)
    >>> miner.mine()
    Relative support frequent patterns were generated successfully using RSFPGrowth algorithm
    >>> for pattern, value in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), repr(value))
    'bread\t' '5 : 1.0'
    'butter\t' '3 : 1.0'
    'butter\tbread\t' '3 : 1.0'
    'butter\tbread\tmilk\t' '2 : 0.6666666666666666'
    'butter\tmilk\t' '2 : 0.6666666666666666'
    'milk\t' '4 : 1.0'
    'milk\tbread\t' '4 : 1.0'

    Each value is the string ``'<support> : <relative support>'``. The
    patterns can also be written to a file, or returned as a data frame with the columns ``Patterns`` and ``Support``:

    >>> miner.save("relativeFrequentPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (7, 2)

    From a terminal, the arguments are read in the following order:

    .. code-block:: console

       $ python -m PAMI.relativeFrequentPattern.basic.RSFPGrowth inputFile outputFile minSup minRS [sep]
    """

    __startTime = float()
    __endTime = float()
    _minSup = str()
    _minRS = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    __memoryUSS = float()
    __memoryRSS = float()
    __lno = 0
    __itemSetBuffer = None
    __itemSetCount = 0
    __maxPatternLength = 1000
    __oFile = None

    def __init__(self, iFile: Union[str, pd.DataFrame], minSup: Union[int, float, str], minRS: float, sep: str='\t') -> None:
        self.__Database = []
        self.__mapSupport = {}
        self.__tree = _Tree()
        self.__fpNodeTempBuffer = []
        super().__init__(iFile, minSup, minRS, sep)
        # the abstract class keeps the threshold as _minRatio, while this class reads _minRS
        self._minRS = minRS
        # the user's threshold, converted to a count at every run of mine()
        self.__minSupInput = minSup
        self.__finalPatterns = {}

    def __creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the __Database/input file in a __Database variable
        :return: None
        """
        self.__Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            # a dataframe holds the transactions as lists of items or as strings joined by the separator
            self.__Database = _dbIO.readTransactionalDatabase(self._iFile, self._sep, type(self).__name__)
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self.__Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            self.__Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def __frequentOneItem(self) -> None:
        """
        Generating One frequent items sets
        :return: None
        """
        self.__mapSupport = {}
        for i in self.__Database:
            # an item repeated in a transaction is counted once
            for j in dict.fromkeys(i):
                if j not in self.__mapSupport:
                    self.__mapSupport[j] = 1
                else:
                    self.__mapSupport[j] += 1

    def __saveItemSet(self, prefix: List[int], prefixLength: int, support: int, ratio: float) -> None:
        """
        To save the frequent patterns mined form frequentPatternTree

        :param prefix: the frequent pattern
        :type prefix: list
        :param prefixLength: the length of a frequent pattern
        :type prefixLength: int
        :param support: the support of a pattern
        :type support:  int
        :return: None
        """

        sample = []
        for i in range(prefixLength):
            sample.append(prefix[i])
        self.__itemSetCount += 1
        self.__finalPatterns[tuple(sample)] = str(support) + " : " + str(ratio)

    def __saveAllCombinations(self, tempBuffer: List['_Node'], s: int, position: int, prefix: List[int], prefixLength: int) -> None:
        """
        Generating all the combinations for items in single branch in frequentPatternTree

        :param tempBuffer: items in a list.
        :type tempBuffer: list
        :param s: support at leaf node of a branch
        :param position: the length of a tempBuffer
        :type position: int
        :param prefix: it represents the list of leaf node
        :type prefix: list
        :param prefixLength: the length of prefix
        :type prefixLength: int

        """
        max1 = 1 << position
        # every combination of two or more nodes is a candidate whose support (the count of its deepest node) and
        # ratio are tested; a combination of one node is the candidate prefix + [y] counted in the conditional base
        store = self._candidatePatterns
        store.count += max1 - 1 - position
        keep = store.patterns
        for i in range(1, max1):
            newPrefixLength = prefixLength
            support = s
            for j in range(position):
                isSet = i & (1 << j)
                if isSet > 0:
                    prefix.insert(newPrefixLength, tempBuffer[j].itemId)
                    newPrefixLength += 1
                    # the counts decrease along the path, so the support of a combination is the count of its
                    # deepest selected node
                    support = tempBuffer[j].counter
            if keep is not None and newPrefixLength - prefixLength > 1:
                keep.setdefault(tuple(prefix[:newPrefixLength]), None)
            ratio = support / self.__mapSupport[self.__getMinItem(prefix, newPrefixLength)]
            if ratio >= self._minRS:
                self.__saveItemSet(prefix, newPrefixLength, support, ratio)

    def __frequentPatternGrowthGenerate(self, frequentPatternTree: '_Tree', prefix: List[int], prefixLength: int, __mapSupport: Dict[int, int], minConf: float) -> None:
        """
        Mining the fp tree

        :param frequentPatternTree: it represents the frequentPatternTree
        :type frequentPatternTree: class Tree
        :param prefix: it represents an empty list and store the patterns that are mined
        :type prefix: list
        :param prefixLength: the length of prefix
        :type prefixLength: int
        :param __mapSupport : it represents the support of item
        :type __mapSupport : dictionary
        """
        singlePath = True
        position = 0
        s = 0
        if len(frequentPatternTree.root.child) > 1:
            singlePath = False
        else:
            currentNode = frequentPatternTree.root.child[0]
            while True:
                if len(currentNode.child) > 1:
                    singlePath = False
                    break
                self.__fpNodeTempBuffer.insert(position, currentNode)
                s = currentNode.counter
                position += 1
                if len(currentNode.child) == 0:
                    break
                currentNode = currentNode.child[0]
        if singlePath is True:
            self.__saveAllCombinations(self.__fpNodeTempBuffer, s, position, prefix, prefixLength)
        else:
            for i in reversed(frequentPatternTree.headerList):
                item = i
                support = __mapSupport[i]
                CminSup = max(self._minSup, support * self._minRS)
                betaSupport = support
                prefix.insert(prefixLength, item)
                max1 = self.__getMinItem(prefix, prefixLength)
                if self.__mapSupport[max1] > self.__mapSupport[item]:
                    max1 = item
                ratio = support / self.__mapSupport[max1]
                if ratio >= self._minRS:
                    self.__saveItemSet(prefix, prefixLength + 1, betaSupport, ratio)
                if prefixLength + 1 < self.__maxPatternLength:
                    prefixPaths = []
                    path = frequentPatternTree.mapItemNodes.get(item)
                    __mapSupportBeta = {}
                    while path is not None:
                        if path.parent.itemId != -1:
                            prefixPath = [path]
                            pathCount = path.counter
                            parent1 = path.parent
                            # an ancestor whose support is below CminSup is skipped, not the rest of the path,
                            # since the supports of the ancestors are not monotone along a path of a conditional tree
                            while parent1.itemId != -1:
                                if __mapSupport.get(parent1.itemId) >= CminSup:
                                    prefixPath.append(parent1)
                                    if __mapSupportBeta.get(parent1.itemId) is None:
                                        __mapSupportBeta[parent1.itemId] = pathCount
                                    else:
                                        __mapSupportBeta[parent1.itemId] = __mapSupportBeta[
                                                                               parent1.itemId] + pathCount
                                parent1 = parent1.parent
                            prefixPaths.append(prefixPath)
                        path = path.nodeLink
                    # the support of every item of the conditional base is computed and tested: each is a candidate
                    store = self._candidatePatterns
                    store.count += len(__mapSupportBeta)
                    if store.patterns is not None:
                        base = tuple(prefix[:prefixLength + 1])
                        for y in __mapSupportBeta:
                            store.patterns.setdefault(base + (y,), None)
                    __treeBeta = _Tree()
                    for k in prefixPaths:
                        __treeBeta.addPrefixPath(k, __mapSupportBeta, self._minSup)
                    if len(__treeBeta.root.child) > 0:
                        __treeBeta.createHeaderList(__mapSupportBeta, self._minSup)
                        self.__frequentPatternGrowthGenerate(__treeBeta, prefix, prefixLength + 1, __mapSupportBeta,
                                                           minConf)

    def __convert(self, value: Union[int, float, str]) -> float:
        """
        to convert the type of user specified __minSup value

        :param value: user specified __minSup value
        :return: converted type
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (len(self.__Database) * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (len(self.__Database) * value)
            else:
                value = int(value)
        return value

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of relative frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """

        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
            """Mine the complete set of relative frequent patterns from the input database.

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
            self.__startTime = _ab._time.time()
            if self._iFile is None:
                raise Exception("Please enter the file path or file name:")
            if self._minSup is None:
                raise Exception("Please enter the Minimum Support")
            self.__creatingItemSets()
            self._minSup = self.__convert(self.__minSupInput)
            self._minRS = float(self._minRS)
            self.__frequentOneItem()
            self.__finalPatterns = {}
            # a new tree and buffers for every run, since a second run must not reuse the first one's
            self.__tree = _Tree()
            self.__fpNodeTempBuffer = []
            self.__itemSetCount = 0
            # the support of every item of the database is computed and tested in the first scan
            self._recordCandidates((k,) for k in self.__mapSupport)
            self.__mapSupport = {k: v for k, v in self.__mapSupport.items() if v >= self._minSup}
            __itemSetBuffer = [k for k, v in sorted(self.__mapSupport.items(), key=lambda x: x[1], reverse=True)]
            # one total order of the items (descending support, ties by first occurrence), the same for every
            # transaction, so that the items of equal support are not inserted in different orders
            rank = {item: index for index, item in enumerate(__itemSetBuffer)}
            for i in self.__Database:
                transaction = []
                for j in i:
                    if j in rank and j not in transaction:
                        transaction.append(j)
                transaction.sort(key=lambda val: rank[val])
                self.__tree.addTransaction(transaction)
            self.__tree.createHeaderList(self.__mapSupport, self._minSup)
            if len(self.__tree.headerList) > 0:
                self.__itemSetBuffer = []
                self.__frequentPatternGrowthGenerate(self.__tree, self.__itemSetBuffer, 0, self.__mapSupport,
                                                     self._minRS)
            print("Relative support frequent patterns were generated successfully using RSFPGrowth algorithm")
            self.__endTime = _ab._time.time()
            process = _ab._psutil.Process(_ab._os.getpid())
            self.__memoryRSS = float()
            self.__memoryUSS = float()
            self.__memoryUSS = process.memory_full_info().uss
            self.__memoryRSS = process.memory_info().rss

    def getMemoryUSS(self) -> float:
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """

        return self.__memoryUSS

    def getMemoryRSS(self) -> float:
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """

        return self.__memoryRSS

    def __getMinItem(self, prefix: List[str], prefixLength: int) -> str:
        """
        Returns the minItem from prefix
        """
        minItem = prefix[0]
        for i in range(prefixLength):
            if self.__mapSupport[minItem] > self.__mapSupport[prefix[i]]:
                minItem = prefix[i]
        return minItem

    def getRuntime(self) -> float:
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """

        return self.__endTime - self.__startTime

    def getPatternsAsDataFrame(self) -> pd.DataFrame:
        """Return the relative frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern, separated by a space) and ``Support``:

            * ``Support`` (str) -- the support and the relative support of the pattern, as ``'<support> : <relative support>'``
        """

        dataframe = {}
        data = []
        for a, b in self.__finalPatterns.items():
            pattern = str()
            for i in a:
                pattern = pattern + i + " "
            data.append([pattern.strip(), b])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataframe

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the relative frequent patterns to a file.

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
        self.__oFile = outFile
        with open(self.__oFile, 'w+') as writer:
            for x, y in self.__finalPatterns.items():
                pattern = str()
                for i in x:
                    pattern = pattern + i + "\t"
                s1 = pattern.strip() + ": " + str(y)
                writer.write("%s \n" % s1)

    def getPatterns(self) -> Dict[str, str]:
        """Return the relative frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern, each followed by a tab) to a string ``'<support> : <relative support>'`` (str).
        """
        res = dict()
        for x, y in self.__finalPatterns.items():
            pattern = str()
            for i in x:
                pattern = pattern + i + "\t"
            s1 = str(y)
            res[pattern] = s1
        return res

    def printResults(self) -> None:
        """Print the number of relative frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Relative Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = RSFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = RSFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.relativeFrequentPattern.basic.RSFPGrowth inputFile outputFile minSup minRS [sep]")
        _ab._sys.exit(1)
