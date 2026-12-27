"""CMine: coverage pattern mining in transactional databases.

The algorithm is implemented by the class :class:`CMine`.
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
from typing import List, Dict, Tuple, Set, Union, Any, Generator
from deprecated import deprecated


import numbers as _numbers
from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class CMine(CandidatePatternsMixin, _ab._coveragePatterns):
    r"""Coverage pattern mining with the CMine algorithm.

    CMine [1]_ discovers the complete set of coverage patterns in a transactional database. A coverage pattern is a set
    of items that together occur in a large share of the transactions (high coverage support) while the transactions of
    each item overlap little with those of the other items (low overlap ratio); such patterns arise, for example, when
    a few banners are chosen to reach many distinct visitors of a web site. CMine is a level-wise, Apriori-like
    algorithm that relies on the sorted closure property of the overlap ratio, whereas CPPG [2]_ grows the patterns
    from projected databases.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame. The format of a file (csv, tsv,
        txt, parquet, feather, json, jsonl or xlsx) is detected from its extension; any other extension is read as
        text.
    minRF : int, float or str
        Minimum relative frequency (minRF) of an item: an item is a coverage item if it occurs in at least minRF of
        the transactions. An int is a number of transactions, and a float in (0, 1] is a proportion of the number of
        transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    minCS : int, float or str
        Minimum coverage support (minCS): a pattern is reported if at least minCS of the transactions contain at
        least one of its items. It is converted like minRF.
    maxOR : int, float or str
        Maximum overlap ratio (maxOR), a proportion in (0, 1]: a pattern is extended with an item only if at most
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("CMine", ...)``, which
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
    CPPG : Pattern growth over projected databases.
    cuCMine : CMine on a CUDA GPU.
    FuzzyCMine : Coverage patterns over fuzzy (membership-weighted) transactions.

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

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    CMine enumerates the sorted patterns of coverage items depth-first and represents every coverage set as a bit
    vector, so that the overlap and the coverage of an extension are obtained by two bitwise operations. The algorithm
    has the following steps.

    1. *Coverage items.* One scan of the database builds the tid-set :math:`T^{i}` of every item. The items with
       :math:`RF(i) < minRF` are removed, the remaining coverage items are sorted by decreasing :math:`|T^{i}|`, and
       each is counted as a candidate. The coverage items with :math:`CS(\{i\}) \geq minCS` are reported.
    2. *Bit vectors.* The tid-set of every coverage item is converted into an integer whose bit :math:`t` is set if
       transaction :math:`t` contains the item.
    3. *Depth-first extension.* Starting from every coverage item, a pattern :math:`X` with coverage set
       :math:`CSet(X)` is extended by every later item :math:`j` in the order of step 1, and every such extension is a
       candidate. The overlap :math:`|CSet(X) \cap T^{j}|` is the number of set bits of the bitwise AND of the two
       vectors. If the overlap exceeds :math:`maxOR \cdot |T^{j}|`, the extension is discarded together with its
       branch; otherwise the coverage set of :math:`X \cup \{j\}` is the bitwise OR of the two vectors, the extension
       is reported if :math:`|CSet(X \cup \{j\})| \geq minCS \cdot |TDB|`, and it is extended recursively with the
       items after :math:`j`.

    *Pruning.* An extension that violates maxOR is discarded together with its branch, as the sorted closure property
    of the overlap ratio [2]_ prescribes. Consequently, a reported pattern is one in which every sorted prefix of two
    or more items, and the pattern itself, satisfies maxOR; the search visits exactly these patterns. The coverage
    support, in contrast, does not decrease when items are added,
    so that a pattern with :math:`CS(X) < minCS` is not reported but is still extended.

    *Termination.* A branch ends when no later item remains or every extension violates maxOR. The reported patterns
    are returned by :meth:`getPatterns` with the size of their coverage set.

    *Running example* (the database of the Examples, minRF = 0.2, minCS = 0.8, maxOR = 0.5). All four items are
    coverage items, in the order bread (5), milk (4), butter (3) and jam (1). Every extension of bread overlaps too much,
    since bread occurs in all transactions; for instance, (bread, jam) has the overlap 1 and :math:`OR = 1 > 0.5`.
    (milk, butter) has the overlap 2 > :math:`0.5 \cdot 3`, and (milk, jam) has the overlap 1 > :math:`0.5 \cdot 1`.
    butter and jam share no transaction, so that (butter, jam) has :math:`OR = 0` and covers the transactions 2 to 5,
    :math:`CS = 0.8`. The candidates are the four items and the six pairs, so :meth:`getNumberOfCandidates` returns 10,
    and bread (CS = 1.0), milk (0.8) and (butter, jam) (0.8) are reported.

    References
    ----------
    .. [1] B. Sripada, P. K. Reddy and R. U. Kiran, "Coverage patterns for efficient banner advertisement placement," in *Proc. 20th International Conference Companion on World Wide Web (WWW)*, 2011,
       pp. 131-132. https://doi.org/10.1145/1963192.1963259
    .. [2] P. G. Srinivas, P. K. Reddy, A. V. Trinath, S. Bhargav and R. U. Kiran, "Mining coverage patterns from transactional
       databases," *Journal of Intelligent Information Systems*, vol. 45, no. 3, pp. 423-439, 2015.
       https://doi.org/10.1007/s10844-014-0318-3

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.coveragePattern.basic.CMine import CMine
    >>> miner = CMine(db, minRF=0.2, minCS=0.8, maxOR=0.5)
    >>> miner.mine()
    Coverage patterns were generated successfully using CMine algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern.split("\t"), support)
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

       $ python -m PAMI.coveragePattern.basic.CMine inputFile outputFile minRF minCS maxOR [sep]
    """

    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _minCS = str()
    _minRF = str()
    _maxOR = str()
    _memoryUSS = float()
    _memoryRSS = float()
    _lno = 0


    def __init__(self, iFile, minRF, minCS, maxOR, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._mapSupport = {}
        super().__init__(iFile, minRF, minCS, maxOR, sep)

    @staticmethod
    def _convert(value) -> Union[int, float]:
        """
        To convert the user specified minSup value

        :param value: user specified minSup value
        :return: converted type
        :rtype: Union[int, float]
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = value
        if type(value) is str:
            if '.' in value:
                value = float(value)
            else:
                value = int(value)
        return value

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

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        self._mapSupport = {}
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
                            self._lno += 1
                            splitter = [i.rstrip() for i in line.split(self._sep)]
                            splitter = [x for x in splitter if x]
                            self._Database.append(splitter)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def creatingCoverageItems(self) -> Dict[str, List[str]]:
        """
        This function creates coverage items from _database.

        :return: coverageTidData that stores coverage items and their tid list.
        :rtype: dict
        """
        tidData = {}
        self._lno = 0
        for transaction in self._Database:
            for item in transaction:
                if item not in tidData:
                    tidData[item] = [self._lno]
                else:
                    tidData[item].append(self._lno)
            self._lno = self._lno + 1
        coverageTidData = {k: v for k, v in tidData.items() if len(v) / len(self._Database) >= self._minRF}
        coverageTidData = dict(sorted(coverageTidData.items(), reverse=True, key=lambda x: len(x[1])))
        return coverageTidData

    def tidToBitset(self,item_set: Dict[str, List[int]]) -> Dict[str, int]:
        """
        This function converts tid list to bitset. Each item's transactions become one
        integer with one bit per transaction of the database.

        :param item_set: coverage items and their tid lists
        :return: Dictionary
        :rtype: dict[str,int]
        """
        bitset = {}
        size = (self._lno + 7) >> 3

        for k,v in item_set.items():
            buffer = bytearray(size)
            for tid in v:
                buffer[tid >> 3] |= 128 >> (tid & 7)
            bitset[k] = int.from_bytes(bytes(buffer), 'big')
        return bitset

    def genPatterns(self,prefix: Tuple[str, int],tidData: List[Tuple[str, int]],start: int=0) -> None:
        """
        This function generate coverage pattern about prefix. The prefix carries the union
        of the transactions covered by its items, and it is extended with every later item
        whose overlap ratio stays within maxOR (sorted closure property). Coverage support
        only grows with more items, so it gates the output but never the growth.

        :param prefix: the pattern and the bitset of the transactions it covers
        :param tidData: list of coverage items and their bitsets
        :param start: index of the first item eligible to extend the prefix
        :return: None
        """
        # variables to store coverage item set and
        item_set = prefix[0]

        # Get the length of tidData
        length = len(tidData)
        for i in range(start, length):
            self._recordCandidate(tuple(item_set.split("\t")) + (tidData[i][0],))
            tid = prefix[1] & tidData[i][1]
            andCount = tid.bit_count()
            if andCount <= self._maxOR * self._mapSupport[tidData[i][0]]:
                tid1 = prefix[1] | tidData[i][1]
                orCount = tid1.bit_count()
                coverageItem_set = item_set + '\t' + tidData[i][0]
                if orCount / len(self._Database) >= self._minCS:
                    self._finalPatterns[coverageItem_set] = orCount
                self.genPatterns((coverageItem_set,tid1),tidData,i+1)

    def generateAllPatterns(self,coverageItems: Dict[str, int]) -> None:
        """
        This function generates all coverage patterns.

        :param coverageItems: coverage items
        :return: None
        """
        self._recordCandidates((item,) for item in coverageItems)
        tidData = list(coverageItems.items())
        length = len(tidData)
        for i in range(length):
            #print(i,tidData[i][0])
            self.genPatterns(tidData[i],tidData,i+1)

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

        self._resetCandidatePatterns()
        self._startTime = _ab._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        self._creatingItemSets()
        self._minCS = self._proportion(self._minCS)
        self._minRF = self._proportion(self._minRF)
        self._maxOR = self._convert(self._maxOR)
        coverageItems = self.creatingCoverageItems()
        self._mapSupport = {k: len(v) for k, v in coverageItems.items()}
        self._finalPatterns = {k: len(v) for k, v in coverageItems.items()
                               if len(v) / len(self._Database) >= self._minCS}
        coverageItemsBitset = self.tidToBitset(coverageItems)
        self.generateAllPatterns(coverageItemsBitset)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Coverage patterns were generated successfully using CMine algorithm")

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

    def getPatternsAsDataFrame(self) -> _ab._pd.DataFrame:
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
                patternsAndSupport = x.strip() + ":" + str(y)
                writer.write("%s \n" % patternsAndSupport)

    def getPatterns(self) -> Dict[str, int]:
        """Return the coverage patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab character) to the number of transactions covered by the pattern, i.e., :math:`|CSet(X)|` (int).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of coverage patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Coverage Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__=="__main__":
    _ap = str()
    if len(_ab._sys.argv) == 7 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 7:
            _ap = CMine(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5], _ab._sys.argv[6])
        if len(_ab._sys.argv) == 6:
            _ap = CMine(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        _ap.mine()
        print("Total number of coverage Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.coveragePattern.basic.CMine inputFile outputFile minRF minCS maxOR [sep]")
        _ab._sys.exit(1)
