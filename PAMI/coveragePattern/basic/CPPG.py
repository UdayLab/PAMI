"""CPPG: coverage pattern mining in transactional databases.

The algorithm is implemented by the class :class:`CPPG`.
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

from PAMI.coveragePattern.basic import abstract as _ab
import pandas as pd
from typing import List, Dict, Tuple, Set, Union, Any, Generator
from deprecated import deprecated


_maxPer = float()
_minSup = float()
_lno = int()


import numbers as _numbers
from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class CPPG(CandidatePatternsMixin, _ab._coveragePatterns):
    r"""Coverage pattern mining with the coverage pattern projected growth (CPPG) algorithm.

    CPPG [1]_ discovers the complete set of coverage patterns in a transactional database by pattern growth. Instead of
    the level-wise search of CMine, it grows each pattern from its projected database, which holds the transactions
    that the pattern does not yet cover, restricted to the items ranked after its last item. The number of occurrences
    of an item in the projected database is the gain in coverage of the extension, so that both the coverage support
    and the overlap ratio of an extension are obtained without intersecting tid-sets.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame. The format of a file (csv, tsv,
        txt, parquet, feather, json, jsonl or xlsx) is detected from its extension; any other extension is read as
        text.
    minRF : int, float or str
        Minimum relative frequency (minRF) of an item: an item is a coverage item if it occurs in at least minRF of
        the transactions. An int is a number of transactions, and a float in [0, 1] is a proportion of the number of
        transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    minCS : int, float or str
        Minimum coverage support (minCS): a pattern is reported if at least minCS of the transactions contain at
        least one of its items. It is converted like minRF.
    maxOR : int, float or str
        Maximum overlap ratio (maxOR), a proportion in [0, 1]: a pattern is extended with an item only if at most
        maxOR of the transactions of the item are already covered by the pattern.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("CPPG", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minRF``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``minCS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxOR``: a number in (0, 1].
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    CMine : Level-wise search over bit-vector tid-sets.
    cuCMine : CMine on a CUDA GPU.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. Let :math:`T^{i}` be the set of transactions that contain an item :math:`i`. The relative
    frequency of :math:`i` is :math:`RF(i) = |T^{i}| / |TDB|`, and :math:`i` is a coverage item if
    :math:`RF(i) \geq minRF`. For a pattern :math:`X = \{i_1, \ldots, i_k\}` whose items are sorted by decreasing
    :math:`|T^{i}|`, the coverage set is :math:`CSet(X) = T^{i_1} \cup \cdots \cup T^{i_k}`, the coverage support is
    :math:`CS(X) = |CSet(X)| / |TDB|`, and the overlap ratio is

    .. math::

       OR(X) = \frac{|CSet(\{i_1, \ldots, i_{k-1}\}) \cap T^{i_k}|}{|T^{i_k}|}.

    :math:`X` is a coverage pattern if all its items are coverage items, :math:`CS(X) \geq minCS` and
    :math:`OR(X) \leq maxOR`. The overlap ratio satisfies the sorted closure property: if a sorted pattern violates
    maxOR, so does every sorted pattern that extends it, whereas the coverage support only grows with more items.
    Hence maxOR prunes the search and minCS decides only which visited patterns are reported.

    The projected database of a pattern :math:`X` is the multiset of the transactions that :math:`X` does not cover,
    each reduced to the coverage items ranked after the last item of :math:`X`. Unlike the other coverage miners, the
    keys of :meth:`getPatterns` join the items with a space. :meth:`mine` raises an exception if minRF, minCS or maxOR,
    as a proportion, lies outside [0, 1].

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    CPPG (coverage pattern projected growth) grows the coverage patterns depth-first from projected databases that hold
    only the transactions not yet covered, so that the coverage gained by an extension is counted without any union of
    tid-sets. The algorithm has the following steps.

    1. *Coverage items.* One scan of the database builds the tid-set of every item; every distinct item is counted as
       a candidate, the items with :math:`RF(i) < minRF` are removed, and the remaining coverage items are ranked by
       decreasing support. The coverage items with :math:`CS(\{i\}) \geq minCS` are reported.
    2. *Compressed database.* Every transaction is reduced to its coverage items in rank order, and identical reduced
       transactions are stored once with their number of occurrences.
    3. *Projection.* The projected database of :math:`X \cup \{i\}` is obtained from that of :math:`X` by removing the
       transactions that contain :math:`i` and the items ranked before or at :math:`i`; for a single item, the
       projected database is built from the compressed database of step 2.
    4. *Extension.* For a pattern :math:`X` and every later coverage item :math:`i`, the gain :math:`g` is the number of
       transactions of the projected database of :math:`X` that contain :math:`i`. Hence
       :math:`|CSet(X \cup \{i\})| = |CSet(X)| + g` and :math:`|CSet(X) \cap T^{i}| = |T^{i}| - g`. Every such
       extension is a candidate; it is discarded with its branch if :math:`|T^{i}| - g > maxOR \cdot |T^{i}|`, and
       otherwise it is reported if its coverage reaches :math:`minCS \cdot |TDB|` and is extended recursively with the
       items after :math:`i`.

    *Pruning.* An extension that violates maxOR is discarded together with its branch, as the sorted closure property
    of the overlap ratio [1]_ prescribes. Consequently, a reported pattern is one in which every sorted prefix of two
    or more items, and the pattern itself, satisfies maxOR; the search visits exactly these patterns. The coverage
    support, in contrast, does not decrease when items are added,
    so that a pattern with :math:`CS(X) < minCS` is not reported but is still extended.

    *Invariant.* The projected database of :math:`X` contains exactly the transactions of :math:`TDB \setminus CSet(X)`
    that hold an item ranked after the last item of :math:`X`, with their multiplicities.

    *Termination.* A branch ends when no later item remains or every extension violates maxOR.

    *Running example* (the database of the Examples, minRF = 0.2, minCS = 0.8, maxOR = 0.5). All four items are
    coverage items, in the order bread (5), milk (4), butter (3) and jam (1). Every extension of bread overlaps too much,
    since bread occurs in all transactions; for instance, (bread, jam) has the overlap 1 and :math:`OR = 1 > 0.5`.
    (milk, butter) has the overlap 2 > :math:`0.5 \cdot 3`, and (milk, jam) has the overlap 1 > :math:`0.5 \cdot 1`.
    butter and jam share no transaction, so that (butter, jam) has :math:`OR = 0` and covers the transactions 2 to 5,
    :math:`CS = 0.8`. In the projected database of milk, {(butter):1}, butter gains 1, whereas the projected
    database of butter is {(jam):1}, so that jam gains 1 and the overlap is 0. The candidates are the four items and
    the six pairs, so :meth:`getNumberOfCandidates` returns 10,
    and bread (CS = 1.0), milk (0.8) and (butter, jam) (0.8) are reported.

    References
    ----------
    .. [1] P. G. Srinivas, P. K. Reddy, A. V. Trinath, S. Bhargav and R. U. Kiran, "Mining coverage patterns from transactional
       databases," *Journal of Intelligent Information Systems*, vol. 45, no. 3, pp. 423-439, 2015.
       https://doi.org/10.1007/s10844-014-0318-3

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.coveragePattern.basic.CPPG import CPPG
    >>> miner = CPPG(db, minRF=0.2, minCS=0.8, maxOR=0.5)
    >>> miner.mine()
    Coverage patterns were generated successfully using CPPG algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern.split(" "), support)
    ['bread'] 5
    ['butter', 'jam'] 4
    ['milk'] 4

    On the running example, bread covers all five transactions; milk and butter overlap too much with each other and
    with bread, but butter and jam share no transaction, so that {butter, jam} covers four of the five transactions.

    >>> miner.getPatternsAsDataFrame().shape
    (3, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minRF``, ``minCS`` and ``maxOR`` and writes the
    patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.coveragePattern.basic.CPPG inputFile outputFile minRF minCS maxOR [sep]
    """
    _startTime = float()
    _endTime = float()
    _minRF = str()
    _maxOR = str()
    _minCS = str()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _lno = 0

    def __init__(self, iFile, minRF, minCS, maxOR, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._rank = {}
        self._rankedUp = {}
        super().__init__(iFile, minRF, minCS, maxOR, sep)

    def _creatingItemSets(self) -> None:
        """
            Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            # the shared reader accepts a column of item lists or of strings of items joined by sep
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


    def _proportion(self, value) -> float:
        """
        To convert a user-specified minRF or minCS to a proportion of the database: an int is a number of
        transactions, a float a proportion, and a str is parsed as an int or a float

        :param value: user specified value
        :return: the value as a proportion of the number of transactions
        :rtype: float
        """
        value = self._convert(value)
        if isinstance(value, _numbers.Integral) and len(self._Database) > 0:
            return value / len(self._Database)
        return value

    def _coverageOneItem(self) -> Tuple[Dict[str, List[int]], List[str]]:
        """ Calculates the support of each item in the database and assign ranks to the items
            by decreasing support and returns the frequent items list

            :returns: the coverage items with their transaction ids, and the coverage items sorted by decreasing support
            :rtype: tuple
        """
        data = {}
        count = 0
        for tr in self._Database:
            count += 1
            for i in range(len(tr)):
                if tr[i] not in data:
                    data[tr[i]] = [count]
                else:
                    data[tr[i]].append(count)
        self._recordCandidates((item,) for item in data)
        data = {k: v for k, v in data.items() if len(v)/len(self._Database) >= self._minRF}
        pfList = [i for i in sorted(data, key=lambda k: len(data[k]), reverse=True)]
        return data, pfList

    def _updateDatabases(self, dict1: List[str]) -> List[List[str]]:
        """ Remove the items which are not frequent from database and sort every transaction by the rank of its items

            :param dict1: frequent items sorted by decreasing support
            :type dict1: list
            :return: Sorted and updated transactions
            :rtype: list
            """
        self._rank = {item: index for index, item in enumerate(dict1)}
        list2 = []
        for tr in self._Database:
            list1 = [i for i in set(tr) if i in self._rank]
            list1.sort(key=self._rank.get)
            list2.append(list1)
        return list2

    def _buildProjectedDatabase(self, data: Dict[Tuple[str, ...], int], item: str) -> Dict[Tuple[str, ...], int]:
        """ To construct the projected database of a pattern extended with item: the transactions of data that
        do not contain item (i.e., not yet covered by the pattern), restricted to the items ranked after item.
        Identical projected transactions are stored once with their number of occurrences.

        :param data: projected database of the pattern before the extension
        :type data: dict
        :param item: item that extends the pattern
        :type item: str
        :return: projected data
        :rtype: dict
        """
        rank = self._rank[item]
        proData = {}
        for tr, count in data.items():
            if item not in tr:
                te = tuple(k for k in tr if self._rank[k] > rank)
                if len(te) > 0:
                    proData[te] = proData.get(te, 0) + count
        return proData

    def _generateFrequentPatterns(self, prefix: List[str], coverage: int, proData: Dict[Tuple[str, ...], int],
                                  uniqueItems: List[str]) -> None:
        """It will grow the prefix with every later item whose overlap ratio does not exceed maxOR. The projected
        database of the prefix holds the transactions that the prefix does not cover, so the number of
        transactions of an item in it is the gain in coverage, and the remaining transactions of that item overlap
        with the prefix. Coverage support only grows with more items, so it gates the output but never the growth.

        :param prefix: the coverage pattern to grow, its items sorted by decreasing support
        :type prefix: list
        :param coverage: number of transactions covered by the prefix
        :type coverage: int
        :param proData: projected database of the prefix
        :type proData: dict
        :param uniqueItems: candidate items ranked after the last item of the prefix
        :type uniqueItems: list
        :return: None
        """
        newCover = {}
        for tr, count in proData.items():
            for i in tr:
                newCover[i] = newCover.get(i, 0) + count
        for j in range(len(uniqueItems)):
            item = uniqueItems[j]
            self._recordCandidate(tuple(prefix + [item]))
            support = self._mapSupport[item]
            gain = newCover.get(item, 0)
            if support - gain <= self._maxOR * support:
                pattern = prefix + [item]
                if (coverage + gain) / len(self._Database) >= self._minCS:
                    self._finalPatterns[" ".join(pattern)] = coverage + gain
                self._generateFrequentPatterns(pattern, coverage + gain,
                                               self._buildProjectedDatabase(proData, item), uniqueItems[j + 1:])

    def _savePeriodic(self, itemSet: List[str]) -> str:
        """ To convert the ranks of items in to their original item names

            :param itemSet: frequent patterns

            :type itemSet: list

            :return: frequent pattern with original item names

            :rtype: string
        """
        t1 = str()
        for i in itemSet:
            t1 = t1 + self._rankedUp[i] + "\t"
        return t1

    @staticmethod
    def _convert(value: Union[int, float, str]) -> Union[int, float]:
        """
        To convert the given user specified value

        :param value: user specified value

        :type value: Union[int, float, str]

        :return: converted value

        :rtype: Union[int, float]
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = value
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = value
            else:
                value = int(value)
        return value

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of coverage patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of coverage patterns from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`.


        Raises
        ------
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """

        #global _minSup, _maxPer, _lno
        self._resetCandidatePatterns()
        self._startTime = _ab._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._minRF is None:
            raise Exception("Please enter the Relative Frequency")
        if self._maxOR is None:
            raise Exception("Please enter the Overlap Ratio")
        if self._minCS is None:
            raise Exception("Please enter the Coverage Ratio")
        self._creatingItemSets()
        self._minRF = self._proportion(self._minRF)
        self._maxOR = self._convert(self._maxOR)
        self._minCS = self._proportion(self._minCS)
        if not self._Database:
            # an empty database has no coverage patterns (and the ratios below would divide by zero)
            self._finalPatterns = {}
            self._endTime = _ab._time.time()
            process = _ab._psutil.Process(_ab._os.getpid())
            self._memoryUSS = process.memory_full_info().uss
            self._memoryRSS = process.memory_info().rss
            print("Coverage patterns were generated successfully using CPPG algorithm")
            return
        if not (0 <= self._minRF <= 1 and 0 <= self._minCS <= 1 and 0 <= self._maxOR <= 1):
            raise Exception("Please enter the constraints in range between 0 to 1")
        generatedItems, pfList = self._coverageOneItem()
        self._mapSupport = {k: len(v) for k, v in generatedItems.items()}
        self._finalPatterns = {k: v for k, v in self._mapSupport.items() if v / len(self._Database) >= self._minCS}
        updatedDatabases = {}
        for tr in self._updateDatabases(pfList):
            updatedDatabases[tuple(tr)] = updatedDatabases.get(tuple(tr), 0) + 1
        for i in range(len(pfList)):
            x = pfList[i]
            self._generateFrequentPatterns([x], self._mapSupport[x],
                                           self._buildProjectedDatabase(updatedDatabases, x), pfList[i + 1:])
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Coverage patterns were generated successfully using CPPG algorithm")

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

    def getPatternsAsDataFrame(self) -> pd.DataFrame:
        """Return the coverage patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain at least one item of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataFrame

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the coverage patterns to a file.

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

    def getPatterns(self) -> Dict[str, int]:
        """Return the coverage patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a space) to the number of transactions covered by the pattern, i.e., :math:`|CSet(X)|` (int).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of coverage patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Coverage Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 6 or len(_ab._sys.argv) == 7:
        if len(_ab._sys.argv) == 7:
            _ap = CPPG(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5], _ab._sys.argv[6])
        if len(_ab._sys.argv) == 6:
            _ap = CPPG(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        _ap.mine()
        print("Total number of Coverage Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:",  _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.coveragePattern.basic.CPPG inputFile outputFile minRF minCS maxOR [sep]")
        _ab._sys.exit(1)
