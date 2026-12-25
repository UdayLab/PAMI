"""MaxFPGrowth: maximal frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`MaxFPGrowth`.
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


from PAMI.frequentPattern.maximal import abstract as _ab
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO


#global maximalTree


class _Node(object):
    """
    A class used to represent the node of frequentPatternTree

    :Attributes:
        item : int
            storing item of a node
        counter : list
            To maintain the support of the node
        parent : node
            To maintain the parent of every node
        children : list
            To maintain the children of node

    :Methods:
        addChild(itemName)
            storing the children to their respective parent nodes
    """

    __slots__ = ('item', 'children', 'counter', 'parent')

    def __init__(self, item, children):
        """
        Initializing the Node class
        :param item: Storing the item of a node
        :type item: int or None
        :param children: To maintain the children of a node
        :type children: dict
        """
        self.item = item
        self.children = children
        self.counter = 0
        self.parent = None

    def addChild(self, node):
        """
        Adding a child to the created nodes
        :param node: node object
        :type node: Node
        """
        self.children[node.item] = node
        node.parent = self


class _Tree(object):
    """
    A class used to represent the frequentPatternGrowth tree structure

    :Attributes:
        root : Node
               Represents the root node of the tree
        summaries : dictionary
                storing the nodes with same item name
        info : dictionary
                stores the support of items


    :Methods:

        addTransaction(transaction)
            creating transaction as a branch in frequentPatternTree
        addConditionalTransaction(prefixPaths, supportOfItems)
            construct the conditional tree for prefix paths
        condPatterns(Node)
            generates the conditional patterns from tree for specific node
        conditionalTransaction(prefixPaths,Support)
            takes the prefixPath of a node and support at child of the path and extract the frequent items from
            prefixPaths and generates prefixPaths with items which are frequent
        remove(Node)
            removes the node from tree once after generating all the patterns respective to the node
        generatePatterns(Node)
            starts from the root node of the tree and mines the frequent patterns
    """

    def __init__(self, minSup=0):
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}
        self.minSup = minSup
        #self.maximalTree = _MPTree()

    def addTransaction(self, transaction):
        """

        Adding transactions into tree

        :param transaction: represents the transaction in a database

        :type transaction: list

        :return: tree

        """
        self.addConditionalTransaction(transaction, 1)

    def addConditionalTransaction(self, transaction, count):
        """

        Loading the database into a tree

        :param transaction: conditional transaction of a node

        :type transaction: list

        :param count: the support of conditional transaction

        :type count: int

        :return: conditional tree

        """
        currentNode = self.root
        summaries = self.summaries
        for item in transaction:
            children = currentNode.children
            node = children.get(item)
            if node is None:
                node = _Node(item, {})
                node.counter = count
                node.parent = currentNode
                children[item] = node
                if item in summaries:
                    summaries[item].append(node)
                else:
                    summaries[item] = [node]
            else:
                node.counter += count
            currentNode = node

    def getConditionalPatterns(self, alpha):
        """
        Generates all the conditional patterns of respective node
        :param alpha: it represents the Node in tree
        :type alpha: int
        :return: conditional patterns of a node
        """
        finalPatterns = []
        finalSets = []
        for i in self.summaries[alpha]:
            set1 = i.counter
            set2 = []
            i = i.parent
            item = i.item
            while item is not None:
                set2.append(item)
                i = i.parent
                item = i.item
            if set2:
                set2.reverse()
                finalPatterns.append(set2)
                finalSets.append(set1)
        finalPatterns, finalSets, info = self.conditionalTransactions(finalPatterns, finalSets)
        return finalPatterns, finalSets, info

    def conditionalTransactions(self, condPatterns, condFreq):
        """
        sorting and removing the items from conditional transactions which don't satisfy minSup
        :param condPatterns: conditional patterns if a node
        :type condPatterns: list
        :param condFreq: frequency at leaf node of conditional transaction
        :type condFreq: int
        :return: conditional patterns and their frequency respectively
        """
        pat = []
        tids = []
        data1 = {}
        for p, freq in zip(condPatterns, condFreq):
            for j in p:
                if j in data1:
                    data1[j] += freq
                else:
                    data1[j] = freq
        updatedDict = {k: v for k, v in data1.items() if v >= self.minSup}
        if not updatedDict:
            return pat, tids, updatedDict
        order = {k: (v, -k) for k, v in updatedDict.items()}
        for p, freq in zip(condPatterns, condFreq):
            trans = [v for v in p if v in updatedDict]
            if trans:
                if len(trans) > 1:
                    trans.sort(key=order.__getitem__, reverse=True)
                pat.append(trans)
                tids.append(freq)
        return pat, tids, updatedDict

    def removeNode(self, nodeValue):
        """
        To remove the node from the original tree
        :param nodeValue: leaf node of tree
        :type nodeValue: int
        :return: tree after deleting node
        """
        for i in self.summaries[nodeValue]:
            del i.parent.children[nodeValue]
            #i = None

    def generatePatterns(self, prefix, patterns, maximalTree):
        """
        Generates the patterns
        :param prefix: forms the combination of items
        :type prefix: str
        :param patterns: the patterns we want to generate for this node
        :type patterns: list
        :param maximalTree: maximal frequent patterns
        :type maximalTree: _MPTree()
        :return: the maximal frequent patterns
        :rtype: list
        """
        for i in sorted(self.summaries, key=lambda x: (self.info.get(x), -x)):
            pattern = prefix[:]
            pattern.append(i)
            condPatterns, tids, info = self.getConditionalPatterns(i)
            conditional_tree = _Tree(self.minSup)
            conditional_tree.info = info.copy()
            head = pattern[:]
            tail = []
            for la in info:
                tail.append(la)
            sub = head + tail
            if maximalTree.checkerSub(sub) == 1:
                for pat in range(len(condPatterns)):
                    conditional_tree.addConditionalTransaction(condPatterns[pat], tids[pat])
                if len(condPatterns) >= 1:
                    conditional_tree.generatePatterns(pattern, patterns, maximalTree)
                else:
                    maximalTree.addTransaction(pattern)
                    patterns[tuple(pattern)] = self.info[i]
            self.removeNode(i)


class _MNode(object):
    """
    A class used to represent the node in maximal tree

    :Attributes:
        item : int
            storing item of a node
        children : list
            To maintain the children of node

    :Methods:
        addChild(itemName)
            storing the children to their respective parent nodes
    """

    def __init__(self, item, children):
        self.item = item
        self.children = children

    def addChild(self, node):
        """
        To add the children details to a parent node
        :param node: children node
        :type node: _MNode
        :return: adding children details to parent node
        """
        self.children[node.item] = node
        node.parent = self


class _MPTree(object):
    """
    A class used to represent the frequentPatternGrowth tree structure

    :Attributes:

        root : Node
            Represents the root node of the tree
        summaries : dictionary
            storing the nodes with same item name


    :Methods:

        addTransaction(transaction)
            creating transaction as a branch in frequentPatternTree
        addConditionalTransaction(prefixPaths, supportOfItems)
            construct the conditional tree for prefix paths
        checkerSub(items):
            Given a set of items to the subset of them is present or not
    """

    def __init__(self):
        self.root = _MNode(None, {})
        self.summaries = {}

    def addTransaction(self, transaction):
        """
        To construct the maximal frequent pattern into maximal tree
        :param transaction: the maximal frequent patterns extracted till now
        :type transaction: list
        :return: the maximal tree
        """
        currentNode = self.root
        transaction.sort()
        for i in range(len(transaction)):
            if transaction[i] not in currentNode.children:
                newNode = _MNode(transaction[i], {})
                currentNode.addChild(newNode)
                if transaction[i] in self.summaries:
                    self.summaries[transaction[i]].insert(0, newNode)
                else:
                    self.summaries[transaction[i]] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[i]]

    def checkerSub(self, items):
        """
        To check the subset of pattern present in tree
        :param items: the sub frequent pattern
        :type items: list
        :return: checks if subset present in the tree
        """
        items.sort(reverse=True)
        item = items[0]
        if item not in self.summaries:
            return 1
        else:
            if len(items) == 1:
                return 0
        for t in self.summaries[item]:
            cur = t.parent
            i = 1
            while cur.item is not None:
                if items[i] == cur.item:
                    i += 1
                    if i == len(items):
                        return 0
                cur = cur.parent
        return 1


# Initialising the  variable for maximal tree
#maximalTree = _MPTree()


from PAMI._candidatePatterns import CandidatePatternsMixin


class MaxFPGrowth(CandidatePatternsMixin, _ab._frequentPatterns):
    r"""Maximal frequent pattern mining with the FPMax (MaxFP-growth) algorithm.

    MaxFPGrowth [1]_ discovers the complete set of maximal frequent patterns in a transactional database, the
    frequent patterns that have no frequent proper superset. It grows the patterns from a frequent-pattern tree
    (FP-tree) as FP-growth does, and stores the maximal patterns found so far in a second prefix tree, the
    maximal-frequent-itemset tree (MFI-tree), against which every conditional pattern base is tested, so that a
    branch whose patterns are all subsets of a known maximal pattern is not mined.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame with a column ``Transactions``
        whose values are lists of items (or strings of items separated by ``sep``). A text file holds one
        transaction per line, its items separated by ``sep``. The format of a file (csv, tsv, txt, parquet, feather,
        json, jsonl or xlsx) is detected from its extension; any other extension is read as text.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1) is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of a text file. The items of a pattern in :meth:`getPatterns` are always
        separated by a tab, and by a space in :meth:`getPatternsAsDataFrame`.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    GenMax : Maximal patterns by backtracking search over tid-sets.
    MaxMiner : Maximal patterns with look-ahead superset-frequency pruning.
    FPGrowth : All frequent patterns from an FP-tree.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended. A frequent pattern :math:`X` is maximal if no proper superset of :math:`X` is
    frequent. Every frequent pattern is a subset of a maximal frequent pattern, but the supports of the subsets are not
    recoverable from the maximal patterns.

    The frequent items of each transaction are inserted into the FP-tree in descending order of support, and the
    items of a tree are processed in increasing order of support. For an item, the pattern :math:`P` (the prefix plus the
    item) and the frequent items :math:`E` of its conditional pattern base are formed; if :math:`P \cup E` is a subset of a
    pattern of the MFI-tree, the item is skipped. Otherwise, if the conditional pattern base is empty, :math:`P` is maximal
    and is inserted into the MFI-tree; if not, its conditional FP-tree is mined recursively. The nodes of a processed item
    are removed from the tree. The items of a reported pattern are in descending order of support, each followed by a
    tab.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] G. Grahne and J. Zhu, "High Performance Mining of Maximal Frequent itemSets," in *Proc. SIAM Workshop on
       High Performance Data Mining (HPDM)*, 2003.
       http://users.encs.concordia.ca/~grahne/papers/hpdm03.pdf

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.maximal.MaxFPGrowth import MaxFPGrowth
    >>> miner = MaxFPGrowth(db, minSup=3)
    >>> miner.mine()
    Maximal Frequent patterns were generated successfully using MaxFp-Growth algorithm
    >>> sorted(miner.getPatterns().items())
    [('bread\tbutter\t', 3), ('bread\tmilk\t', 4)]

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("patterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (2, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the
    maximal frequent patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.frequentPattern.maximal.MaxFPGrowth inputFile outputFile minSup [sep]
    """
    _startTime = float()
    _endTime = float()
    _minSup = str()
    _maxPer = float()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _Database = []
    _rank = {}
    _rankdup = {}
    _lno = 0
    _maximalTree = str()

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable.

        The input can be a dataframe, a URL or a file. The format of a file (csv, tsv, txt, parquet, feather, json,
        jsonl or xlsx) is detected from its extension. A file with any other extension is read as a text file.
        """
        self._Database = _dbIO.readTransactionalDatabase(self._iFile, self._sep)

    def _frequentOneItem(self):
        """
        To extract the one-length frequent itemSets

        :return: 1-length frequent items
        """
        _mapSupport = {}
        for tr in self._Database:
            for item in tr:
                if item in _mapSupport:
                    _mapSupport[item] += 1
                else:
                    _mapSupport[item] = 1
        _mapSupport = {k: v for k, v in _mapSupport.items() if v >= self._minSup}
        genList = sorted(_mapSupport, key=_mapSupport.__getitem__, reverse=True)
        self._rank = {item: index for index, item in enumerate(genList)}
        return _mapSupport, genList

    def _updateTransactions(self, oneLength):
        """
        To sort the transactions in their support descending order and allocating ranks respectively

        :param oneLength: 1-length frequent items in dictionary
        :type oneLength: dict
        :return: the transactions, holding the ranks of their frequent items in increasing order
        :rtype: list
        """
        rank = self._rank
        list1 = []
        for tr in self._Database:
            list2 = [rank[item] for item in tr if item in rank]
            if list2:
                list2.sort()
                list1.append(list2)
        return list1

    def _buildTree(self, data, info):
        """
        creating the root node as null in fp-tree and adding all transactions into tree.
        :param data: updated transactions
        :type data: dict
        :param info: rank of items in transactions
        :type info: dict
        :return: fp-tree
        """
        rootNode = _Tree(self._minSup)
        rootNode.info = info.copy()
        for i in range(len(data)):
            rootNode.addTransaction(data[i])
        return rootNode


    def _convert(self, value):
        """
        To convert the type of user specified minSup value
        :param value: user specified minSup value
        :type value: int or float or str
        :return: converted type
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (len(self._Database) * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = ((len(self._Database)) * value)
            else:
                value = int(value)
        return value

    def _convertItems(self, itemSet):
        """
        To convert the item ranks into their original item names
        :param itemSet: itemSet or a pattern
        :type itemSet: list
        :return: original pattern
        """
        t1 = []
        for i in itemSet:
            t1.append(self._rankdup[i])
        return t1

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
    def startMine(self):
        """Mine the complete set of maximal frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """

        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of maximal frequent patterns from the input database.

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
        if self._minSup is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()
        self._minSup = self._convert(self._minSupInput)
        generatedItems, pfList = self._frequentOneItem()
        updatedTransactions = self._updateTransactions(generatedItems)
        self._rankdup = {y: x for x, y in self._rank.items()}
        info = {self._rank[k]: v for k, v in generatedItems.items()}
        patterns = {}
        self._finalPatterns = {}
        self._maximalTree = _MPTree()
        Tree = self._buildTree(updatedTransactions, info)
        Tree.generatePatterns([], patterns, self._maximalTree)
        for x, y in patterns.items():
            pattern = str()
            x = self._convertItems(x)
            for i in x:
                pattern = pattern + i + "\t"
            self._finalPatterns[pattern] = y
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Maximal Frequent patterns were generated successfully using MaxFp-Growth algorithm ")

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
        """Return the maximal frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern separated by spaces) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern
        """

        # dataframe = {}
        # data = []
        # for a, b in self._finalPatterns.items():
        #     data.append([a.replace('\t', ' '), b])
        #     dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])

        dataframe = _ab._pd.DataFrame(list([[x.replace('\t', ' ').strip(), y] for x,y in self._finalPatterns.items()]), columns=['Patterns', 'Support'])

        return dataframe

    def save(self, outFile, fileFormat="csv"):
        """Write the maximal frequent patterns to a file.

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
                s1 = x.strip() + ":" + str(y)
                writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the maximal frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern in descending order of support, each followed by a tab) to the support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of maximal frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print('Total number of Maximal Frequent Patterns: ' + str(len(self.getPatterns())))
        print('Runtime: ' + str(self.getRuntime()))
        print('Memory (RSS): ' + str(self.getMemoryRSS()))
        print('Memory (USS): ' + str(self.getMemoryUSS()))


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = MaxFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = MaxFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        _ap.save(_ab._sys.argv[2])
        print("Total number of Maximal Frequent Patterns:", len(_ap.getPatterns()))
        print("Total Memory in USS:",  _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.frequentPattern.maximal.MaxFPGrowth inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)

