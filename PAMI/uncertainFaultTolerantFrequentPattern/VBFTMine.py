"""VBFTMine: fault-tolerant frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`VBFTMine`.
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

import pandas as pd
from deprecated import deprecated

import numpy as _np
from PAMI.faultTolerantFrequentPattern.basic import abstract as _ab

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class VBFTMine(CandidatePatternsMixin, _ab._faultTolerantFrequentPatterns):
    r"""Fault-tolerant frequent pattern mining with the VB-FT-Mine algorithm.

    VB-FT-Mine [1]_ discovers fault-tolerant frequent patterns, the patterns that are supported by transactions
    that contain most, but not necessarily all, of their items. It represents the occurrences of every item as a
    bit vector over the transactions and derives the fault-tolerant support of a pattern from bitwise
    operations on these vectors, in a depth-first search over equivalence classes. Although it belongs to the
    uncertain family of PAMI, the implementation reads ordinary transactions without probabilities.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame with a column ``Transactions``
        (lists of items). In a text file every line is one transaction, ``item<sep>item...``. The items are
        collected only from a file, so a data frame yields no pattern (see Notes).
    minSup : int, float or str
        Minimum fault-tolerant support of a pattern (minSup). An int is a number of transactions, and a float is
        multiplied by the number of transactions, so that a float in (0, 1) is a proportion. A str is read as a
        float if it contains a decimal point and as an int otherwise.
    itemSup : int, float or str
        Minimum support of an item (itemSup); only items that occur in at least itemSup transactions are extended.
        An int is a number of transactions, and a float is multiplied by the number of transactions, so that a float
        in (0, 1) is a proportion. A str is read as a float if it contains a decimal point and as an int otherwise.
    minLength : int
        Minimum length of a pattern. Stored, but not used by the current code.
    faultTolerance : int
        Number of items of a pattern that a supporting transaction may miss (delta). As implemented, only patterns
        with more than faultTolerance items are reported.
    sep : str, default='\t'
        Separator of the items in a line of a text file.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    PAMI.faultTolerantFrequentPattern.basic.FTApriori.FTApriori : Level-wise fault-tolerant frequent pattern mining.

    Notes
    -----
    Let :math:`TDB` be a list of transactions over the items :math:`I`, and let :math:`\delta` be the fault
    tolerance. A transaction :math:`t` FT-contains a pattern :math:`X` if :math:`|X \cap t| \geq |X| - \delta`. The
    fault-tolerant support of :math:`X` is the number of transactions that FT-contain it, and :math:`X` is a
    fault-tolerant frequent pattern if this number is at least minSup and every item of :math:`X` occurs in at least
    itemSup of these transactions.

    As implemented, an item is kept if it occurs in at least itemSup transactions. The vector of a pair of items is
    the bitwise OR of their vectors (a transaction contains at least one of the two items), and the vector of a longer
    pattern is the bitwise AND of the vectors of two patterns of its equivalence class; the support of a pattern is the
    number of set bits, and a pattern is extended if its support reaches minSup. This coincides with the definition
    for patterns of two items and :math:`\delta = 1` only: on the running example of six transactions ``abc``, ``ab``,
    ``abc``, ``ac``, ``bc``, ``ab``, every pattern, including ``abc``, has support 6. The patterns that the search generated before their exact count, including those that failed, are returned by :meth:`getCandidatePatterns`.

    The keys of :meth:`getPatterns` are tuples of the items of a pattern in sorted order; the values are int. The
    list of items is kept in a class attribute that accumulates the items of every file read in the process.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] J.-L. Koh and P.-W. Yo, "An efficient approach for mining fault-tolerant frequent patterns based on bit vector representations,"
       in *Proc. DASFAA*, LNCS 3453, 2005, pp. 568-575. https://doi.org/10.1007/11408079_51

    Examples
    --------
    >>> _ = open("transactions.txt", "w").write("a\tb\tc\na\tb\na\tb\tc\na\tc\nb\tc\na\tb\n")
    >>> from PAMI.uncertainFaultTolerantFrequentPattern.VBFTMine import VBFTMine
    >>> miner = VBFTMine("transactions.txt", minSup=4, itemSup=3, minLength=2, faultTolerance=1)
    >>> miner.mine()
    Fault-Tolerant Frequent patterns were generated successfully using VBFTMine algorithm 
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    ('a', 'b') 6
    ('a', 'b', 'c') 6
    ('a', 'c') 6
    ('b', 'c') 6
    >>> miner.getPatternsAsDataFrame().shape
    (4, 2)

    From a terminal, the program reads ``inputFile``, mines it and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.uncertainFaultTolerantFrequentPattern.VBFTMine inputFile outputFile minSup itemSup minLength faultTolerance [sep]
    """

    _minSup = float()
    _itemSup = float()
    _minLength = int()
    _faultTolerance = int()
    _startTime = float()
    _endTime = float()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _plist = []
    _memoryUSS = float()
    _memoryRSS = float()
    _Database = []
    _mapSupport = {}

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            temp = []
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                temp = self._iFile['Transactions'].tolist()

            for k in temp:
                self._Database.append(set(k))
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self._Database.append(set(temp))
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            for i in temp:
                                if i not in self._plist:
                                    self._plist.append(i)
                            self._Database.append(set(temp))
                except IOError:
                    print("File Not Found")
                    quit()

    def _convert(self, value):
        """
        To convert the user specified minSup value

        :param value: user specified minSup value
        :return: converted type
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

    def _Count(self, tids):
        """
        Count the occurrences of 1s in the given list of transaction IDs.

        :param tids: List of transaction IDs.
        :type tids: List[int]
        :return: Count of occurrences of 1s in the list.
        :rtype: int
        """
        count = 0
        for i in tids:
            if i == 1:
                count += 1
        return count

    def _save(self, prefix, suffix, tidsetx):
        """
        Save the pattern with its support count if it meets the fault tolerance criteria.

        :param prefix: Prefix part of the pattern.
        :type prefix: list
        :param suffix: Suffix part of the pattern.
        :type suffix: list
        :param tidsetx: Transaction IDs associated with the pattern.
        :type tidsetx: list
        :return: None
        """
        if prefix == None:
            prefix = suffix
        else:
            prefix = prefix + suffix
        prefix = list(set(prefix))
        prefix.sort()
        val = self._Count(tidsetx)
        if len(prefix) > self._faultTolerance:
            self._finalPatterns[tuple(prefix)] = val

    def _processEquivalenceClass(self, prefix, itemsets, tidsets):
        """
        Process the equivalence class to generate frequent patterns.

        :param prefix: Prefix part of the pattern.
        :type prefix: list.
        :param itemsets: List of itemsets in the equivalence class.
        :type itemsets: list.
        :param tidsets: List of transaction IDs associated with each itemset.
        :type tidsets: list
        :return: None
        """
        if len(itemsets) == 1:
            i = itemsets[0]
            tidi = tidsets[0]
            self._save(prefix, [i], tidi)
            return
        for i in range(len(itemsets)):
            itemx = itemsets[i]
            if itemx == None:
                continue
            tidsetx = tidsets[i]
            classItemsets = []
            classtidsets = []
            itemsetx = [itemx]
            for j in range(i + 1, len(itemsets)):
                itemj = itemsets[j]
                tidsetj = tidsets[j]
                self._recordCandidate(tuple(prefix) + (itemx, itemj))
                y = list(_np.array(tidsetx) & _np.array(tidsetj))
                total = self._Count(y)
                if total >= self._minSup:
                    classItemsets.append(itemj)
                    classtidsets.append(y)
            if len(classItemsets) > 0:
                newprefix = list(set(itemsetx)) + prefix
                self._processEquivalenceClass(newprefix, classItemsets, classtidsets)
            self._save(prefix, list(set(itemsetx)), tidsetx)

    def _oneLengthFrequentItems(self):
        """
        To calculate the one Length items
        """
        Vector = {}
        items = []
        for i in self._Database:
            for j in self._plist:
                count = 0
                if j in i:
                    count = 1
                if j in Vector:
                    Vector[j].append(count)
                else:
                    Vector[j] = [count]
        self._recordCandidates((item,) for item in Vector)
        for x, y in Vector.items():
            v = self._Count(y)
            if v >= self._itemSup:
                items.append(x)
        return Vector, items

    @deprecated(
        "It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
    def startMine(self):
        """Mine the complete set of fault-tolerant frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of fault-tolerant frequent patterns from the input database.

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
        self._Database = []
        self._startTime = _ab._time.time()
        self._creatingItemSets()
        self._minSup = self._convert(self._minSup)
        self._itemSup = self._convert(self._itemSup)
        self._minLength = int(self._minLength)
        self._faultTolerance = int(self._faultTolerance)
        Vector, plist = self._oneLengthFrequentItems()
        for i in range(len(plist)):
            itemx = plist[i]
            tidsetx = Vector[itemx]
            itemsetx = [itemx]
            itemsets = []
            tidsets = []
            for j in range(i + 1, len(plist)):
                itemj = plist[j]
                tidsetj = Vector[itemj]
                self._recordCandidate((itemx, itemj))
                y1 = list(_np.array(tidsetx) | _np.array(tidsetj))
                total = self._Count(y1)
                if total >= self._minSup:
                    itemsets.append(itemj)
                    tidsets.append(y1)
            if len(itemsets) > 0:
                self._processEquivalenceClass(itemsetx, itemsets, tidsets)
            self._save(None, itemsetx, tidsetx)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Fault-Tolerant Frequent patterns were generated successfully using VBFTMine algorithm ")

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
        """Return the fault-tolerant frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern, each followed by a space) and ``Support``:

            * ``Support`` (int) -- number of set bits of the vector of the pattern (see Notes)
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            s = str()
            for i in a:
                s = s + i + ' '
            data.append([s, b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        # dataFrame = dataFrame.replace(r'\r+|\n+|\t+',' ', regex=True)
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Write the fault-tolerant frequent patterns to a file.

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
            s = str()
            for i in x:
                s = s + i + '\t'
            s1 = s.strip() + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the fault-tolerant frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern) to the support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of fault-tolerant frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 7 or len(_ab._sys.argv) == 8:
        if len(_ab._sys.argv) == 8:
            _ap = VBFTMine(_ab._sys.argv[1], _ab._sys.argv[3],  _ab._sys.argv[4],
                            _ab._sys.argv[5], _ab._sys.argv[6], _ab._sys.argv[7],)
        if len(_ab._sys.argv) == 7:
            _ap = VBFTMine(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5], _ab._sys.argv[6])
        _ap.mine()
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        _ap = VBFTMine('/Users/Likhitha/Downloads/fault/sample4.txt', 5, 3, 2, 1, ' ')
        _ap.mine()
        _ap.printResults()
        print(_ap.getPatternsAsDataFrame())
        print("Error! The number of input parameters do not match the total number of parameters provided")
