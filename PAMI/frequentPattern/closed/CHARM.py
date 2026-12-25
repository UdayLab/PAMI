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


from PAMI.frequentPattern.closed import abstract as _ab
from deprecated import deprecated


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI.frequentPattern import _tidsets


class CHARM(CandidatePatternsMixin, _ab._frequentPatterns):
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

    The database is scanned once to build the tid-set of every frequent item, stored as a set or as a bitset,
    whichever is expected to be faster for the database. The nodes of an equivalence class are kept in increasing order of
    support, and node :math:`X` is combined with each later node :math:`Y`:

    * if :math:`t(X) = t(Y)`, item :math:`Y` joins the pattern of :math:`X` and node :math:`Y` is removed;
    * if :math:`t(X) \subset t(Y)`, item :math:`Y` joins the pattern of :math:`X`;
    * otherwise, :math:`X \cup Y` becomes a node of the equivalence class of :math:`X` if it is frequent.

    After its class has been mined, the pattern of :math:`X` is saved unless a pattern saved earlier with the same support
    contains it; the patterns are hashed on the sum (or the hash) of their tid-sets so that this test compares only
    patterns with equal tid-sets.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by P. Likhitha and revised by Tarun Sreepada under the supervision of Professor
    Rage Uday Kiran.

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

    _startTime = float()
    _endTime = float()
    _minSup = float()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _Database = []
    _tidList = {}
    _lno = 0
    _mapSupport = {}
    _hashing = {}
    _itemSetCount = 0
    _maxItemId = 0
    _tableSize = 10000
    _writer = None
    _bitsets = False
    _size = len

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
            value = (self._lno * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (self._lno * value)
            else:
                value = int(value)
        return value

    def _creatingItemsets(self):
        """
        Storing the transactions of every frequent item of the database/input file.

        The input can be a dataframe, a URL or a file. The format of a file (csv, tsv, txt, parquet, feather, json,
        jsonl or xlsx) is detected from its extension. A file with any other extension is read as a text file.

        :return: the frequent items as (item, tidset, support), in increasing order of support
        :rtype: list
        """
        self._Database = _dbIO.readTransactionalDatabase(self._iFile, self._sep)
        self._lno = len(self._Database)
        self._minSup = self._convert(self._minSupInput)
        tidLists = _tidsets.tidLists(self._Database)
        self._Database = []
        self._recordCandidates((item,) for item in tidLists)
        frequent = {item: tids for item, tids in tidLists.items() if len(tids) >= self._minSup}
        del tidLists
        # the tidsets are stored as sets or as bitsets (see PAMI.frequentPattern._tidsets), whichever is
        # expected to be faster for this database
        self._bitsets = _tidsets.preferBitsets([len(tids) for tids in frequent.values()], self._lno)
        self._tidList, self._size = _tidsets.vertical(frequent, self._lno, self._bitsets)
        size = self._size
        nodes = [(item, tids, size(tids)) for item, tids in self._tidList.items()]
        nodes.sort(key=lambda node: node[2])
        return nodes

    def _calculate(self, tidSet):
        """

        To calculate the hashcode of pattern

        :param tidSet: the transactions of a pattern
        :type tidSet: set or int
        :rtype: int
        """

        return hash(tidSet) if self._bitsets else sum(tidSet)

    def _contains(self, itemSet, value, hashcode):
        """

        Check for the closed property: a pattern is not closed if a pattern found earlier holds all of its items
        and has the same support. Such a pattern occurs in the same transactions, therefore it has the same
        hashcode.

        :param itemSet: frequent pattern
        :type itemSet: list
        :param value: support of the pattern
        :type value: int
        :param hashcode: calculated from the transactions of the pattern
        :type hashcode: int
        :return: True if a superset with the same support was found earlier
        :rtype: bool
        """
        for other, support in self._hashing.get(hashcode, ()):
            if support == value and other.issuperset(itemSet):
                return True
        return False

    def _save(self, itemSet, tidSet, support):
        """

        Saves the pattern if it is closed, that is, if no superset with the same support was found earlier.

        :param itemSet: the items of the pattern
        :type itemSet: list
        :param tidSet: the transactions of the pattern
        :type tidSet: set or int
        :param support: the number of transactions of the pattern
        :type support: int
        """
        hashcode = self._calculate(tidSet)
        if self._contains(itemSet, support, hashcode):
            return
        self._hashing.setdefault(hashcode, []).append((frozenset(itemSet), support))
        self._itemSetCount += 1
        self._finalPatterns["".join([item + "\t" for item in sorted(itemSet)])] = support

    def _processEquivalenceClass(self, prefix, nodes):
        """

        The CHARM-EXTEND step. Every node of an equivalence class stands for the pattern made of the prefix and
        the item of the node. A node is combined with each of the nodes after it, and the transactions of the two
        decide what happens (the four properties of CHARM; the nodes are in increasing order of support, which
        leaves three of them):

        1. the same transactions: the other item joins the pattern, and its node is removed from the class,
           because each closed pattern that holds the other item holds this pattern as well.
        2. the transactions of the pattern are a part of the transactions of the other node: the other item joins
           the pattern, because it occurs wherever the pattern occurs.
        3. otherwise: the two make a new node in the equivalence class of the pattern, if it is frequent.

        The equivalence class of the pattern is mined first, and the pattern is then saved if it is closed.

        :param prefix: the items shared by the patterns of this equivalence class
        :type prefix: list
        :param nodes: the nodes of the class as (item, tidset, support), in increasing order of support
        :type nodes: list
        """
        size = self._size
        minSup = self._minSup
        record = self._recordCandidate
        removed = set()
        for i in range(len(nodes)):
            if i in removed:
                continue
            itemX, tidSetX, supportX = nodes[i]
            itemSetX = prefix + [itemX]
            classNodes = []
            for j in range(i + 1, len(nodes)):
                if j in removed:
                    continue
                itemY, tidSetY, supportY = nodes[j]
                record(tuple(itemSetX) + (itemY,))
                y = tidSetX & tidSetY
                supportXY = size(y)
                if supportXY < minSup:
                    continue
                if supportXY == supportX:
                    itemSetX.append(itemY)
                    if supportXY == supportY:
                        removed.add(j)
                else:
                    classNodes.append((itemY, y, supportXY))
            if classNodes:
                classNodes.sort(key=lambda node: node[2])
                self._processEquivalenceClass(itemSetX, classNodes)
            self._save(itemSetX, tidSetX, supportX)

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
    def startMine(self):
        """Mine the complete set of closed frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of closed frequent patterns from the input database.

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
        nodes = self._creatingItemsets()
        self._finalPatterns = {}
        self._hashing = {}
        self._itemSetCount = 0
        self._processEquivalenceClass([], nodes)
        self._tidList = {}
        self._hashing = {}
        print("Closed Frequent patterns were generated successfully using CHARM algorithm")
        self._endTime = _ab._time.time()
        _process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = _process.memory_full_info().uss
        self._memoryRSS = _process.memory_info().rss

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
        """Return the closed frequent patterns as a data frame, one row per pattern.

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
        """Write the closed frequent patterns to a file.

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
        writer = open(self._oFile, 'w+')
        for x, y in self._finalPatterns.items():
            s1 = x.strip() + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the closed frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern in lexicographic order, each followed by a tab) to the support of the pattern (int).
        """

        return self._finalPatterns

    def printResults(self):
        """Print the number of closed frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Closed Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = CHARM(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = CHARM(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Closed Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        _memRSS = _ap.getMemoryRSS()
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.frequentPattern.closed.CHARM inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
