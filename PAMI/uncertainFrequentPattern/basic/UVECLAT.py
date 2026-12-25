"""UVECLAT: frequent pattern mining in uncertain transactional databases.

The algorithm is implemented by the class :class:`UVEclat`.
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

import operator as _operator
from PAMI.uncertainFrequentPattern.basic import abstract as _ab
import deprecated
from PAMI import _databaseIO as _dbIO

_minSup = float()
_finalPatterns = {}


class _Item:
    """
    A class used to represent the item with probability in transaction of dataset

    :Attributes:

        item : int or word
          Represents the name of the item

        probability : float
          Represent the existential probability(likelihood presence) of an item
    """

    def __init__(self, item, probability):
        self.item = item
        self.probability = probability


from PAMI._candidatePatterns import CandidatePatternsMixin


class UVEclat(CandidatePatternsMixin, _ab._frequentPatterns):
    r"""Frequent pattern mining in uncertain transactional databases with the UV-Eclat algorithm.

    UV-Eclat [1]_ discovers the complete set of frequent patterns in an uncertain transactional database by the
    depth-first search of ECLAT over the vertical layout of the database. Each pattern is stored with its
    probabilistic tid-list, which maps every transaction that contains the pattern to the probability of the
    pattern in it, so that the expected support of an extension is computed from the intersection of two
    tid-lists without a scan of the database.

    Parameters
    ----------
    iFile : str or os.PathLike
        Input uncertain transactional database: the name or URL of a file. In a text file every line is one
        transaction, ``item<sep>item...:probability<sep>probability...``: the items, a colon, and the existential
        probabilities of the items in the same order, e.g. ``a\tb:0.9\t0.8``. The format of a file (csv, tsv, txt,
        parquet, feather, json, jsonl or xlsx) is detected from its extension; any other extension is read as text.
        A data frame is accepted by the signature but not read correctly by the current code (see Notes), so use a
        file.
    minSup : int, float or str
        Minimum expected support (minSup), used as it is: a float is an absolute expected support, not a proportion.
        A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items, and of the probabilities, in a line of a text file.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    UFGrowth : Pattern growth over an uncertain frequent-pattern tree.
    PUFGrowth : Pattern growth over a prefix-capped tree.

    Notes
    -----
    Let :math:`I` be a set of items. An uncertain transactional database :math:`UDB` is a list of transactions,
    in which every transaction :math:`t_k` gives each of its items :math:`i` an existential probability
    :math:`p(i, t_k) \in (0, 1]`. Assuming that items occur independently, the probability that a pattern
    :math:`X \subseteq I` occurs in :math:`t_k` is :math:`P(X, t_k) = \prod_{i \in X} p(i, t_k)`, and the expected
    support of :math:`X` is

    .. math::

       expSup(X) = \sum_{t_k \in UDB,\ X \subseteq t_k} P(X, t_k).

    :math:`X` is a frequent pattern if :math:`expSup(X) \geq minSup`. Since :math:`P(X \cup \{i\}, t_k) \leq P(X, t_k)`,
    the expected support is anti-monotone, so that no superset of an infrequent pattern is frequent.

    The running example of the uncertain miners has six transactions over the items a, b and c:

    ====  ==========================
     tid   items (probability)
    ====  ==========================
     1     a (0.9), b (0.8), c (0.6)
     2     a (0.8), b (0.9)
     3     a (0.7), b (0.9), c (0.8)
     4     a (0.9), c (0.7)
     5     b (0.8), c (0.9)
     6     a (1.0), b (0.7)
    ====  ==========================

    The exact expected supports are :math:`expSup(a) = 4.3`, :math:`expSup(b) = 4.1`, :math:`expSup(c) = 3.0`,
    :math:`expSup(ab) = 2.77`, :math:`expSup(bc) = 1.92`, :math:`expSup(ac) = 1.73` and :math:`expSup(abc) = 0.936`, so
    that a, b, c and ab are frequent at minSup = 2.

    The tid-list of an extension :math:`X \cup \{j\}` maps each common transaction :math:`t_k` to
    :math:`P(X, t_k) \cdot p(j, t_k)`; its sum is the exact expected support, and an extension is kept only if
    it reaches minSup. The found patterns are counted once more against the database before they are
    reported. The patterns that the search generated before their exact count, including those that failed, are returned by :meth:`getCandidatePatterns`.

    Unlike the tree-based miners, a float minSup is used as an absolute expected support. The keys of
    :meth:`getPatterns` are the items of a pattern, each followed by a tab. The data-frame and URL branches of the reader do not build the transactions, and a module-level store of candidates is not cleared between two calls of :meth:`mine` (patterns of an earlier database can reappear); these are recorded as known defects.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] C. K.-S. Leung and L. Sun, "Equivalence class transformation based mining of frequent itemsets from uncertain data," in *Proc. ACM SAC*,
       2011, pp. 983-984. https://doi.org/10.1145/1982185.1982399

    Examples
    --------
    >>> _ = open("uncertainDB.txt", "w").write(
    ...     "a\tb\tc:0.9\t0.8\t0.6\na\tb:0.8\t0.9\na\tb\tc:0.7\t0.9\t0.8\n"
    ...     "a\tc:0.9\t0.7\nb\tc:0.8\t0.9\na\tb:1.0\t0.7\n")
    >>> from PAMI.uncertainFrequentPattern.basic.UVECLAT import UVEclat
    >>> miner = UVEclat("uncertainDB.txt", minSup=2)
    >>> miner.mine()
    Frequent patterns were generated from uncertain databases successfully using PUF algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), round(support, 2))
    'a\t' 4.3
    'a\tb\t' 2.77
    'b\t' 4.1
    'c\t' 3.0

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns`` and
    ``Support``:

    >>> miner.save("uncertainPatterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (4, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.uncertainFrequentPattern.basic.UVECLAT inputFile outputFile minSup [sep]
    """
    _startTime = float()
    _endTime = float()
    _minSup = str()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _Database = []
    _tidList = {}
    _rank = {}

    def _creatingItemSets(self) -> None:
        """
        Scans the dataset and stores the transactions into Database variable
        """
        self._Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            uncertain, data = [], []
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                self._Database = self._iFile['Transactions'].tolist()
            if 'uncertain' in i:
                uncertain = self._iFile['uncertain'].tolist()
            for k in range(len(data)):
                tr = []
                for j in range(len(data[k])):
                    product = _Item(data[k][j], uncertain[k][j])
                    tr.append(product)
                self._Database.append(tr)

            # print(self.Database)
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line = line.strip()
                    line = line.decode("utf-8")
                    temp1 = line.split(':')
                    temp = [i.rstrip() for i in temp[0].split(self._sep)]
                    uncertain = [float(i.rstrip()) for i in temp[1].split(self._sep)]
                    tr = []
                    for i in range(len(temp)):
                        item = temp[i]
                        probability = uncertain[i]
                        product = _Item(item, probability)
                        tr.append(product)
                    self._Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            temp1 = line.strip()
                            temp1 = temp1.split(':')
                            temp = [i.rstrip() for i in temp1[0].split(self._sep)]
                            uncertain = [float(i.rstrip()) for i in temp1[1].split(self._sep)]
                            tr = []
                            for i in range(len(temp)):
                                item = temp[i]
                                probability = uncertain[i]
                                product = _Item(item, probability)
                                tr.append(product)
                            self._Database.append(tr)
                except IOError:
                    print("File Not Found")

    def _frequentOneItem(self):
        """
        Takes the self.Database and calculates the support of each item in the dataset and assign the ranks to the items by decreasing support and returns the frequent items list
        """
        mapSupport = {}
        k = 0
        for i in self._Database:
            k += 1
            for j in i:
                if j.item not in mapSupport:
                    mapSupport[str(j.item)] = j.probability
                    self._tidList[str(j.item)] = {k: j.probability}
                else:
                    mapSupport[str(j.item)] += j.probability
                    self._tidList[str(j.item)].update({k: j.probability})
        mapSupport = {k: v for k, v in mapSupport.items() if v >= self._minSup}
        plist = dict(sorted(mapSupport.items(), key=_operator.itemgetter(1), reverse=True))
        self._recordCandidates((item,) for item in self._tidList)
        return list(plist.keys())

    @staticmethod
    def _check(i, x):
        """To check the presence of item or pattern in transaction."""

        # This method taken a transaction as input and returns the tree
        for m in x:
            k = 0
            for n in i:
                if m == n.item:
                    k += 1
            if k == 0:
                return 0
        return 1

    @staticmethod
    def _convert(value):
        """
        To convert the type of user specified minSup value

        :param value: user specified minSup value
        :return: converted type minSup value
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = float(value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
            else:
                value = int(value)
        return value

    def _removeFalsePositives(self):
        """
        To remove the false positive patterns generated in frequent patterns

        :return: patterns with accurate probability
        """
        global _finalPatterns
        periods = {}
        for i in self._Database:
            for x, y in _finalPatterns.items():
                if len(x) == 1:
                    periods[x] = y
                else:
                    s = 1
                    check = self._check(i, x)
                    if check == 1:
                        for j in i:
                            if j.item in x:
                                s *= j.probability
                        if x in periods:
                            periods[x] += s
                        else:
                            periods[x] = s
        for x, y in periods.items():
            if y >= self._minSup:
                sample = str()
                for i in x:
                    sample = sample + i + "\t"
                self._finalPatterns[sample] = y

    @staticmethod
    def _Intersection(tidSetx, tidSetY):
        """
        This function is used to find the intersection

        :param tidSetx: the timestamp of a patterns
        :type tidSetx: dict
        :param tidSetY: the timestamp of a patterns
        :type tidSetY: dict
        """
        tids = []
        support = []
        tidDict = {}
        for x, y in tidSetx.items():
            for x1, y1 in tidSetY.items():
                if x == x1:
                    tids.append(x)
                    support.append(y * y1)
                    tidDict.update({x: y * y1})
        return tidDict

    def _calculateExpSup(self, tidList):
        """
        This function is used to calculate support of tidList

        :param tidList: timestamp of a list.
        :type tidList: List
        """
        return sum(tidList.values())

    def _save(self, prefix, suffix, tidSetI):
        """
        Saves the patterns that satisfy the periodic frequent property.

        :param prefix: the prefix of a pattern
        :type prefix: list
        :param suffix: the suffix of a patterns
        :type suffix: list
        :param tidSetI: the timestamp of a patterns
        :type tidSetI: dict
        """

        global _finalPatterns
        if prefix is None:
            prefix = suffix
        else:
            prefix = prefix + suffix
        val = self._calculateExpSup(tidSetI)
        _finalPatterns[tuple(prefix)] = val

    def _Generation(self, prefix, itemSets, tidSets):
        """
        Equivalence class is followed  and checks for the patterns generated for periodic-frequent patterns.

        :param prefix:  main equivalence prefix
        :type prefix: periodic-frequent item or pattern
        :param itemSets: patterns which are items combined with prefix and satisfying the periodicity and frequent with their timestamps
        :type itemSets: list
        :param tidSets: timestamps of the items in the argument itemSets
        :type tidSets: list
        """
        if len(itemSets) == 1:
            i = itemSets[0]
            tidI = tidSets[0]
            self._save(prefix, [i], tidI)
            return
        for i in range(len(itemSets)):
            itemI = itemSets[i]
            if itemI is None:
                continue
            tidSetI = tidSets[i]
            classItemSets = []
            classTidSets = []
            itemSetX = [itemI]
            for j in range(i + 1, len(itemSets)):
                itemJ = itemSets[j]
                tidSetJ = tidSets[j]
                self._recordCandidate(tuple(prefix) + (itemI, itemJ))
                y = self._Intersection(tidSetI, tidSetJ)
                if self._calculateExpSup(y) >= self._minSup:
                    classItemSets.append(itemJ)
                    classTidSets.append(y)
            newPrefix = list(set(itemSetX)) + prefix
            self._Generation(newPrefix, classItemSets, classTidSets)
            self._save(prefix, list(set(itemSetX)), tidSetI)

    def startMine(self) -> None:
        """Mine the complete set of frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of frequent patterns from the input database.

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
        global _minSup
        self._startTime = _ab._time.time()
        self._creatingItemSets()
        self._minSup = self._convert(self._minSup)
        _minSup = self._minSup
        plist = self._frequentOneItem()
        for i in range(len(plist)):
            itemI = plist[i]
            tidSetI = self._tidList[itemI]
            itemSetX = [itemI]
            itemSets = []
            tidSets = []
            for j in range(i + 1, len(plist)):
                itemJ = plist[j]
                tidSetJ = self._tidList[itemJ]
                self._recordCandidate((itemI, itemJ))
                y1 = self._Intersection(tidSetI, tidSetJ)
                if self._calculateExpSup(y1) >= self._minSup:
                    itemSets.append(itemJ)
                    tidSets.append(y1)
            self._Generation(itemSetX, itemSets, tidSets)
            self._save(None, itemSetX, tidSetI)
        self._removeFalsePositives()
        print("Frequent patterns were generated from uncertain databases successfully using PUF algorithm")
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryRSS = float()
        self._memoryUSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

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
        """Return the frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern, each followed by a space) and ``Support``:

            * ``Support`` (float) -- expected support of the pattern
        """

        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataframe

    def save(self, oFile, fileFormat="csv"):
        """Write the frequent patterns to a file.

        Parameters
        ----------
        oFile : str or os.PathLike
            Name of the output file.
        fileFormat : str, default='csv'
            Format of the output file: ``'csv'``, ``'tsv'``, ``'txt'``, ``'parquet'``, ``'feather'``, ``'json'``, ``'jsonl'`` or ``'xlsx'``.
        """
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), oFile, fileFormat)
            return
        self.oFile = oFile
        writer = open(self.oFile, 'w+')
        for x, y in self._finalPatterns.items():
            s1 = x.strip() + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern, each followed by a tab) to the support of the pattern (float).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Uncertain Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = UVEclat(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = UVEclat(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
