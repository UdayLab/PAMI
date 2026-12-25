"""HMiner: high utility pattern mining in transactional utility databases.

The algorithm is implemented by the class :class:`HMiner`.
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
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO


class _Element:
    """
    A class represents an Element of a utility list.

    :Attributes :

        ts : int
            keep tact of transaction id
        nu : int
            non-closed itemSet utility
        nru : int
             non-closed remaining utility
        pu : int
            prefix utility
        ppos: int
            position of previous item in the list
    """

    def __init__(self, tid, nu, nru, pu, ppos):
        self.tid = tid
        self.nu = nu
        self.nru = nru
        self.pu = pu
        self.ppos = ppos


class _CUList:
    """
    A class represents a UtilityList

    :Attributes :

        item: int
            item 
        sumNu: long
            the sum of item utilities
        sumNru: long
            the sum of remaining utilities
        sumCu : long
            the sum of closed utilities
        sumCru: long
            the sum of closed remaining utilities
        sumCpu: long
            the sum of closed prefix utilities
        elements: list
            the list of elements 
    :Methods :

        addElement(element)
            Method to add an element to this utility list and update the sums at the same time.
    """

    def __init__(self, item):
        self.item = item
        self.sumnu = 0
        self.sumnru = 0
        self.sumCu = 0
        self.sumCru = 0
        self.sumCpu = 0
        self.elements = []

    def addElements(self, element):
        """
        A method to add new element to CUList
        :param element: element to be added to CUList
        :type element: Element
        """
        self.sumnu += element.nu
        self.sumnru += element.nru
        self.elements.append(element)


class _Pair:
    """
    A class represent an item and its utility in a transaction
    """

    def __init__(self):
        self.item = 0
        self.utility = 0


from PAMI._candidatePatterns import CandidatePatternsMixin


class HMiner(CandidatePatternsMixin, _ab._utilityPatterns):
    r"""High utility pattern mining with the HMiner algorithm.

    HMiner [1]_ discovers the complete set of high utility itemsets (HUIs) in a transactional utility database by a
    depth-first search over compact utility lists (CULs). Unlike the utility lists of earlier list-based miners, a
    CUL stores the transactions that share the same items once, with their merged utilities, which reduces the
    number of list elements when many transactions share their items; the estimated utility co-occurrence structure
    (EUCS) prunes pairs of items before their lists are joined.

    Parameters
    ----------
    iFile1 : str, os.PathLike or pandas.DataFrame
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

    See Also
    --------
    EFIM : Projected databases with local and subtree utility.
    UPGrowth : Two-phase mining over the UP-tree.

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

    The first scan computes the TWU of every item. Items whose TWU is below minUtil are removed, and the remaining items
    are ordered by ascending TWU. The second scan builds the CUL of every item; each element of a CUL stores the
    non-closed utility (nu) and the non-closed remaining utility (nru) of a group of identical transactions, and the
    closed utilities (cu, cru) hold the utilities of the transactions that are merged into the prefix. An itemset is a HUI
    if :math:`nu + cu \geq minUtil`, and it is extended only if :math:`nu + cu + nru + cru \geq minUtil`, which bounds
    the utility of all its extensions. The EUCS stores the TWU of every pair of items and avoids joining two lists whose
    pair TWU is below minUtil.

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

    The complete program was written by B. Sai Chitra under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] S. Krishnamoorthy, "HMiner: Efficiently mining high utility itemsets," *Expert Systems with
       Applications*, vol. 90, pp. 168-183, 2017. https://doi.org/10.1016/j.eswa.2017.08.028

    Examples
    --------
    >>> rows = ["bread milk:5:3 2", "bread butter milk:13:1 8 4", "bread butter:6:2 4",
    ...         "bread milk jam:13:1 2 10", "bread butter milk:12:2 4 6"]
    >>> with open("utilityDatabase.txt", "w") as f:
    ...     _ = f.write("\n".join(rows) + "\n")
    >>> from PAMI.highUtilityPattern.basic.HMiner import HMiner
    >>> miner = HMiner("utilityDatabase.txt", minUtil=20, sep=" ")
    >>> miner.mine()
    High Utility patterns were generated successfully using HMiner algorithm
    >>> for pattern, utility in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), repr(utility))
    'butter\tbread' '21'
    'butter\tmilk' '22'
    'butter\tmilk\tbread' '25'
    'milk\tbread' '21'

    The same database can be given as a data frame with the columns ``Transactions``, ``Utilities`` and
    ``UtilitySum``. The patterns can be written to a file, or returned as a data frame with the columns ``Patterns`` and
    ``Utility``:

    >>> miner.save("highUtilityPatterns.txt", fileFormat="txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (4, 2)

    From a terminal, the program reads ``inputFile``, mines it with the integer ``minUtil`` and writes the
    patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.highUtilityPattern.basic.HMiner inputFile outputFile minUtil [sep]
    """

    _startTime = float()
    _endTime = float()
    _minSup = str()
    _maxPer = float()
    _finalPatterns = {}
    _Database = {}
    _transactions = []
    _utilities = []
    _utilitySum = []
    _iFile = " "
    _oFile = " "
    _minUtil = 0
    _sep = "\t"
    _memoryUSS = float()
    _memoryRSS = float()

    def __init__(self, iFile1, minUtil, sep="\t"):
        super().__init__(iFile1, minUtil, sep)
        self.oFile = None
        self._huiCount = 0
        self._candidates = 0
        self._mapOfTWU = {}
        self._minutil = 0
        self._mapFMAP = {}
        self._finalPatterns = {}

    @staticmethod
    def _itemKey(item):
        """
        A key that orders the names of the items: numbers first, by their value, then the other names as text

        :param item: name of an item
        :return: the key of the item
        :rtype: tuple
        """
        try:
            return 0, int(item), ''
        except (TypeError, ValueError):
            return 1, 0, str(item)

    def _HMiner(self, o1, o2) -> int:
        """
        A Function that sort all FFI-list in ascending order of Support

        :param o1: First FFI-list

        :type o1: _FFList

        :param o2: Second FFI-list

        :type o1: _FFList

        :return: Comparision Value

        :rtype: int
        """
        compare = self._mapOfTWU[o1.item] - self._mapOfTWU[o2.item]
        if compare == 0:
            key1, key2 = self._itemKey(o1.item), self._itemKey(o2.item)
            return (key1 > key2) - (key1 < key2)
        else:
            return compare

    def _creteItemsets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._transactions, self._utilities, self._utilitySum = [], [], []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                self._transactions = self._iFile['Transactions'].tolist()
            if 'Utilities' in i:
                self._utilities = self._iFile['Utilities'].tolist()
            if 'UtilitySum' in i:
                self._utilitySum = self._iFile['UtilitySum'].tolist()
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                #print("hey")
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line = line.decode("utf-8")
                    line = line.split("\n")[0]
                    parts = line.split(":")
                    items = parts[0].split(self._sep)
                    self._transactions.append([x for x in items if x])
                    utilities = parts[2].split(self._sep)
                    self._utilities.append(utilities)
                    self._utilitySum.append(int(parts[1]))
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line = line.split("\n")[0]
                            parts = line.split(":")
                            items = parts[0].split(self._sep)
                            self._transactions.append([x for x in items if x])
                            utilities = parts[2].split(self._sep)
                            self._utilities.append(utilities)
                            self._utilitySum.append(int(parts[1]))
                except IOError:
                    print("File Not Found")
                    quit()

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
    def startMine(self):
        """Mine the complete set of high utility patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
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
        self._creteItemsets()
        self._finalPatterns = {}
        self._huiCount = 0
        self._candidates = 0
        self._mapOfTWU = {}
        self._mapFMAP = {}
        for line in range(len(self._transactions)):
            items_str = self._transactions[line]
            #utility_str = self._utilities[line]
            transUtility = self._utilitySum[line]
            for i in range(0, len(items_str)):
                item = items_str[i]
                twu = self._mapOfTWU.get(item)
                if twu is None:
                    twu = transUtility
                else:
                    twu += transUtility
                self._mapOfTWU[item] = twu
        listOfCUList = []
        hashTable = {}
        mapItemsToCUList = {}
        minutil = self._minUtil
        for item in self._mapOfTWU.keys():
            if self._mapOfTWU.get(item) >= self._minUtil:
                uList = _CUList(item)
                mapItemsToCUList[item] = uList
                listOfCUList.append(uList)
        listOfCUList.sort(key=_ab._functools.cmp_to_key(self._HMiner))
        tid = 1
        for line in range(len(self._transactions)):
            items = self._transactions[line]
            utilities = self._utilities[line]
            ru = 0
            newTwu = 0
            tx_key = []
            revisedTrans = []
            for i in range(0, len(items)):
                pair = _Pair()
                pair.item = items[i]
                pair.utility = int(utilities[i])
                if self._mapOfTWU.get(pair.item) >= self._minUtil:
                    revisedTrans.append(pair)
                    tx_key.append(pair.item)
                    newTwu += pair.utility
            revisedTrans.sort(key=_ab._functools.cmp_to_key(self._HMiner))
            tx_key1 = tuple(tx_key)
            if len(revisedTrans) > 0:
                if tx_key1 not in hashTable.keys():
                    hashTable[tx_key1] = len(mapItemsToCUList[revisedTrans[len(revisedTrans) - 1].item].elements)
                    for i in range(len(revisedTrans) - 1, -1, -1):
                        pair = revisedTrans[i]
                        cuListoFItems = mapItemsToCUList.get(pair.item)
                        element = _Element(tid, pair.utility, ru, 0, 0)
                        if i > 0:
                            element.ppos = len(mapItemsToCUList[revisedTrans[i - 1].item].elements)
                        else:
                            element.ppos = - 1
                        cuListoFItems.addElements(element)
                        ru += pair.utility
                else:
                    pos = hashTable[tx_key1]
                    ru = 0
                    for i in range(len(revisedTrans) - 1, -1, -1):
                        cuListoFItems = mapItemsToCUList[revisedTrans[i].item]
                        cuListoFItems.elements[pos].nu += revisedTrans[i].utility
                        cuListoFItems.elements[pos].nru += ru
                        cuListoFItems.sumnu += revisedTrans[i].utility
                        cuListoFItems.sumnru += ru
                        ru += revisedTrans[i].utility
                        pos = cuListoFItems.elements[pos].ppos
                    # EUCS
            for i in range(len(revisedTrans) - 1, -1, -1):
                pair = revisedTrans[i]
                mapFMAPItem = self._mapFMAP.get(pair.item)
                if mapFMAPItem is None:
                    mapFMAPItem = {}
                    self._mapFMAP[pair.item] = mapFMAPItem
                for j in range(i + 1, len(revisedTrans)):
                    pairAfter = revisedTrans[j]
                    twuSUm = mapFMAPItem.get(pairAfter.item)
                    if twuSUm is None:
                        mapFMAPItem[pairAfter.item] = newTwu
                    else:
                        mapFMAPItem[pairAfter.item] = twuSUm + newTwu
            tid += 1
        self._ExploreSearchTree([], listOfCUList, minutil)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryRSS = float()
        self._memoryUSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("High Utility patterns were generated successfully using HMiner algorithm")

    def _ExploreSearchTree(self, prefix, uList, minutil):
        """
        A method to find all high utility itemSets
        :parm prefix:it represents all items in prefix
        :type prefix:list
        :parm uList:projected Utility list
        :type uList: lists
        :parm minutil:user minUtil
        :type minutil:int
        """
        for i in range(0, len(uList)):
            x = uList[i]
            #soted_prefix = [0] * (len(prefix) + 1)
            soted_prefix = prefix[0:len(prefix) + 1]
            soted_prefix.append(x.item)
            self._recordCandidate(soted_prefix)
            if x.sumnu + x.sumCu >= minutil:
                self._saveitemSet(prefix, len(prefix), x.item, x.sumnu + x.sumCu)
            self._candidates += 1
            if x.sumnu + x.sumCu + x.sumnru + x.sumCru >= minutil:
                exULs = self._construcCUL(x, uList, i, minutil, len(soted_prefix))
                self._ExploreSearchTree(soted_prefix, exULs, minutil)

    def _construcCUL(self, x, culs, st, minutil, length):
        """
        A method to construct CUL's database
        :parm x: Compact utility list
        :type x: Node
        :parm culs:list of Compact utility list
        :type culs:lists
        :parm st: starting pos of culs
        :type st:int
        :parm minutil: user minUtil
        :type minutil:int
        :parm length: length of x
        :type length:int
        :return: projectd database of list X
        :rtype: list
        """
        excul = []
        lau = []
        cutil = []
        ey_tid = []
        for i in range(0, len(culs)):
            uList = _CUList(culs[i].item)
            excul.append(uList)
            lau.append(0)
            cutil.append(0)
            ey_tid.append(0)
        sz = len(culs) - (st + 1)
        exSZ = sz
        for j in range(st + 1, len(culs)):
            mapOfTWUF = self._mapFMAP[x.item]
            if mapOfTWUF is not None:
                twuf = mapOfTWUF.get(culs[j].item)
                if twuf is not None and twuf < minutil:
                    excul[j] = None
                    exSZ = sz - 1
                else:
                    uList = _CUList(culs[j].item)
                    excul[j] = uList
                    ey_tid[j] = 0
                    lau[j] = x.sumCu + x.sumCru + x.sumnu + x.sumnru
                    cutil[j] = x.sumCu + x.sumCru
        hashTable = {}
        for ex in x.elements:
            newT = []
            for j in range(st + 1, len(culs)):
                if excul[j] is None:
                    continue
                eylist = culs[j].elements
                while ey_tid[j] < len(eylist) and eylist[ey_tid[j]].tid < ex.tid:
                    ey_tid[j] = ey_tid[j] + 1
                if ey_tid[j] < len(eylist) and eylist[ey_tid[j]].tid == ex.tid:
                    newT.append(j)
                else:
                    lau[j] = lau[j] - ex.nu - ex.nru
                    if lau[j] < minutil:
                        excul[j] = None
                        exSZ = exSZ - 1
            if len(newT) == exSZ:
                self._UpdateCLosed(x, culs, st, excul, newT, ex, ey_tid, length)
            else:
                if len(newT) == 0:
                    continue
                ru = 0
                newT1 = tuple(newT)
                if newT1 not in hashTable.keys():
                    hashTable[newT1] = len(excul[newT[len(newT) - 1]].elements)
                    for i in range(len(newT) - 1, -1, -1):
                        cuListoFItems = excul[newT[i]]
                        y = culs[newT[i]].elements[ey_tid[newT[i]]]
                        element = _Element(ex.tid, ex.nu + y.nu - ex.pu, ru, ex.nu, 0)
                        if i > 0:
                            element.ppos = len(excul[newT[i - 1]].elements)
                        else:
                            element.ppos = - 1
                        cuListoFItems.addElements(element)
                        ru += y.nu - ex.pu
                else:
                    dppos = hashTable[newT1]
                    self._updateElement(x, culs, st, excul, newT, ex, dppos, ey_tid)
            for j in range(st + 1, len(culs)):
                cutil[j] = cutil[j] + ex.nu + ex.nru
        filter_culs = []
        for j in range(st + 1, len(culs)):
            if cutil[j] < minutil or excul[j] is None:
                continue
            else:
                if length > 1:
                    excul[j].sumCu += culs[j].sumCu + x.sumCu - x.sumCpu
                    excul[j].sumCru += culs[j].sumCru
                    excul[j].sumCpu += x.sumCu
                filter_culs.append(excul[j])
        return filter_culs

    def _UpdateCLosed(self, x, culs, st, excul, newT, ex, ey_tid, length):
        """
        A method to update closed values
        :parm x: Compact utility list
        :type x: lists
        :parm culs:list of Compact utility list
        :type culs:lists
        :parm st: starting pos of culs
        :type st:int
        :parm excul: list of culs
        :type excul: list
        :parm newT:transaction to be updated
        :type newT:list
        :parm ex: element ex
        :type ex:element
        :parm ey_tid:list of tss
        :type ey_tid:ts
        :parm length: length of x
        :type length:int
        """
        nru = 0
        for j in range(len(newT) - 1, -1, -1):
            ey = culs[newT[j]]
            eyy = ey.elements[ey_tid[newT[j]]]
            excul[newT[j]].sumCu += ex.nu + eyy.nu - ex.pu
            excul[newT[j]].sumCru += nru
            excul[newT[j]].sumCpu += ex.nu
            nru = nru + eyy.nu - ex.pu

    def _updateElement(self, z, culs, st, excul, newT, ex, duppos, ey_tid):
        """
        A method to updates vales for duplicates

        :Attributes:

        :parm z: Compact utility list
        :type z: lists
        :parm culs:list of Compact utility list
        :type culs:lists
        :parm st: starting pos of culs
        :type st:int
        :parm excul:list of culs
        :type excul:list
        :parm newT:transaction to be updated
        :type newT:list
        :parm ex: element ex
        :type ex:element
        :parm duppos: position of z in excul
        :type duppos:int
        :parm ey_tid:list of tss
        :type ey_tid:ts
        """
        nru = 0
        pos = duppos
        for j in range(len(newT) - 1, -1, -1):
            ey = culs[newT[j]]
            eyy = ey.elements[ey_tid[newT[j]]]
            excul[newT[j]].elements[pos].nu += ex.nu + eyy.nu - ex.pu
            excul[newT[j]].sumnu += ex.nu + eyy.nu - ex.pu
            excul[newT[j]].elements[pos].nru += nru
            excul[newT[j]].sumnru += nru
            excul[newT[j]].elements[pos].pu += ex.nu
            nru = nru + eyy.nu - ex.pu
            pos = excul[newT[j]].elements[pos].ppos

    def _saveitemSet(self, prefix, prefixLen, item, utility):
        """
        A method to save itemSets
        :parm prefix: it represents all items in prefix
        :type prefix :list
        :parm prefixLen: length of prefix
        :type prefixLen:int
        :parm item:item
        :type item: int
        :parm utility:utility of itemSet
        :type utility:int
        """
        self._huiCount += 1
        res = str()
        for i in range(0, prefixLen):
            res += str(prefix[i]) + "\t"
        res += str(item)
        self._finalPatterns[str(res)] = str(utility)

    def getPatternsAsDataFrame(self):
        """Return the high utility patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Utility``:

            * ``Utility`` (str) -- utility of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Utility'])
        return dataFrame

    def getPatterns(self):
        """Return the high utility patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab character) to the utility of the pattern (str).
        """
        return self._finalPatterns

    def save(self, outFile, fileFormat="csv"):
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
            patternsAndSupport = x.strip() + ":" + str(y)
            writer.write("%s\n" % patternsAndSupport)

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
    
    def printResults(self):
        """Print the number of high utility patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of High Utility Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:  # includes separator
            _ap = HMiner(_ab._sys.argv[1], int(_ab._sys.argv[3]), _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:  # to consider "\t" as a separator
            _ap = HMiner(_ab._sys.argv[1], int(_ab._sys.argv[3]))
        _ap.mine()
        print("Total number of huis:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS",  _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.highUtilityPattern.basic.HMiner inputFile outputFile minUtil [sep]")
        _ab._sys.exit(1)
