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

import math as _math

import pandas as pd
from deprecated import deprecated

from PAMI.faultTolerantFrequentPattern.basic import abstract as _ab

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI import _fuzzySupport as _fs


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
        (lists of items, or a str of items separated by ``sep``). In a text file every line is one transaction,
        ``item<sep>item...``.
    minSup : int, float or str
        Minimum fault-tolerant support of a pattern (minSup). An int is a number of transactions, and a float is
        multiplied by the number of transactions, so that a float in (0, 1] is a proportion. A str is read as a
        float if it contains a decimal point and as an int otherwise.
    itemSup : int, float or str
        Minimum support of an item (itemSup); only items that occur in at least itemSup transactions are extended.
        An int is a number of transactions, and a float is multiplied by the number of transactions, so that a float
        in (0, 1) is a proportion. A str is read as a float if it contains a decimal point and as an int otherwise.
    minLength : int
        Minimum number of items of a reported pattern.
    faultTolerance : int
        Number of items of a pattern that a supporting transaction may miss (delta).
    sep : str, default='\t'
        Separator of the items in a line of a text file.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("VBFTMine", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``itemSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``minLength``: an int of at least 1 (items).
       - ``faultTolerance``: an int of at least 0 (items that a transaction may miss).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    PAMI.faultTolerantFrequentPattern.basic.FTApriori.FTApriori : Level-wise fault-tolerant frequent pattern mining.

    Notes
    -----
    Let :math:`TDB` be a list of transactions over the items :math:`I`, and let :math:`\delta` be the fault
    tolerance. A transaction :math:`t` FT-contains a pattern :math:`X` if :math:`|X \cap t| \geq |X| - \delta`. The
    fault-tolerant support of :math:`X` is the number of transactions that FT-contain it, and :math:`X` is a
    fault-tolerant frequent pattern if this number is at least minSup, every item of :math:`X` occurs in at least
    itemSup of these transactions, and :math:`|X| \geq minLength`. Removing an item from :math:`X` cannot remove a
    transaction that fault-tolerantly contains it, so that both conditions are anti-monotone. A pattern with at most
    :math:`\delta` items is fault-tolerantly contained by every transaction.

    The occurrence vector :math:`B_i` of an item :math:`i` is the bit vector over the transactions whose bit
    :math:`t` is set if transaction :math:`t` contains :math:`i`. A pattern :math:`X` is represented by the vectors
    :math:`V_0(X), \ldots, V_{\delta}(X)`, where :math:`V_k(X)` marks the transactions that miss exactly :math:`k`
    items of :math:`X`. A candidate is a pattern whose fault-tolerant support the algorithm computes and compares with
    minSup.

    The keys of :meth:`getPatterns` are tuples of the items of a pattern in sorted order; the values are int.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    VB-FT-Mine computes the fault-tolerant support of every candidate from the bit vectors of its prefix by bitwise
    operations, so that the database is scanned only once. The algorithm has the following steps.

    1. *Bit vectors.* One scan builds the occurrence vector :math:`B_i` of every item, stored as a Python integer.
       Only the items with :math:`|B_i| \geq itemSup` are used, since an item that occurs in fewer transactions
       cannot satisfy the item-support condition in any pattern; they are sorted by name.
    2. *Depth-first search.* The empty pattern has :math:`V_0 = 1 \ldots 1` (all transactions) and
       :math:`V_k = 0` for :math:`k \geq 1`. The extension of :math:`X` by a later item :math:`i` (a candidate) has
       :math:`V_0 = V_0(X) \wedge B_i` and :math:`V_k = (V_k(X) \wedge B_i) \vee (V_{k-1}(X) \wedge \neg B_i)`.
       The transactions that fault-tolerantly contain the extension are :math:`C = V_0 \vee \ldots \vee
       V_{\delta}`, its fault-tolerant support is :math:`|C|`, and the item support of an item :math:`j` of the
       extension is :math:`|B_j \wedge C|`.
    3. *Test and recursion.* An extension whose fault-tolerant support is below minSup, or one of whose items has an
       item support below itemSup, is neither reported nor extended. Otherwise it is saved if it has at least
       minLength items, and it is extended recursively by the items that follow :math:`i`.
    4. *Termination.* A branch ends when no item follows its last item or no extension passes the test; the
       patterns are returned by :meth:`getPatterns` with their fault-tolerant support.

    *Pruning.* A transaction that fault-tolerantly contains :math:`X \cup \{i\}` misses at most :math:`\delta`
    of its items and therefore at most :math:`\delta` items of :math:`X`, which implies
    :math:`C(X \cup \{i\}) \subseteq C(X)`. Both the fault-tolerant support and the item supports are thus
    anti-monotone, and no fault-tolerant frequent pattern has a subset that fails either test. Since minLength is
    not anti-monotone, it only filters the output.

    *Invariant.* At every call, :math:`V_k(X)` marks exactly the transactions that miss :math:`k` items of the
    prefix :math:`X`, and the items of :math:`X` are in sorted order, so that every pattern is generated once.

    *Running example* (the first example: minSup = 4, itemSup = 3, minLength = 2, :math:`\delta = 1`). The item
    supports are a 5, b 5 and c 4, so all three items are used. Every single item is fault-tolerantly contained by
    all six transactions, but it is not saved since minLength = 2. For (a, b, c), :math:`V_0` marks the two
    transactions abc and :math:`V_1` the four others, so its fault-tolerant support is 6, and its item supports 5, 5
    and 4 reach itemSup. The candidates are a, (a, b), (a, b, c), (a, c), b, (b, c) and c, so
    :meth:`getNumberOfCandidates` returns 7, and four patterns are found.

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

    Every transaction holds at least two of the three items, so that it fault-tolerantly contains each of these
    patterns with :math:`\delta = 1`. Without fault tolerance the supports are the ordinary ones, and ``abc``, which
    occurs in two transactions only, is not reported:

    >>> miner = VBFTMine("transactions.txt", minSup=3, itemSup=3, minLength=1, faultTolerance=0)
    >>> miner.mine()
    Fault-Tolerant Frequent patterns were generated successfully using VBFTMine algorithm 
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    ('a',) 5
    ('a', 'b') 4
    ('a', 'c') 3
    ('b',) 5
    ('b', 'c') 3
    ('c',) 4
    >>> miner.getPatternsAsDataFrame().shape
    (6, 2)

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
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()

    def __init__(self, iFile, minSup, itemSup, minLength, faultTolerance, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._mapSupport = {}
        super().__init__(iFile, minSup, itemSup, minLength, faultTolerance, sep)

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'VBFTMine', 'transactional')
            if 'Transactions' in self._iFile.columns.values.tolist():
                for k in self._iFile['Transactions'].tolist():
                    if isinstance(k, str):
                        k = [x.strip() for x in k.split(self._sep)]
                    self._Database.append({str(x) for x in k if str(x)})
            return
        if isinstance(self._iFile, str) and _ab._validators.url(self._iFile):
            lines = [line.decode("utf-8") for line in _dbIO.openUrl(self._iFile, self._sep)]
        else:
            try:
                with _dbIO.openDatabase(self._iFile, self._sep) as f:
                    lines = list(f)
            except FileNotFoundError as error:
                raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
        for line in lines:
            temp = [i.strip() for i in line.split(self._sep)]
            temp = [x for x in temp if x]
            if temp:
                self._Database.append(set(temp))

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

    @staticmethod
    def _Count(tids):
        """
        Count the transactions of a bit vector.

        :param tids: bit vector of the transactions (bit k is transaction k)
        :type tids: int
        :return: number of set bits
        :rtype: int
        """
        return bin(tids).count("1")

    def _save(self, pattern, support):
        """
        Save a fault-tolerant frequent pattern with its fault-tolerant support if it has at least minLength items.

        :param pattern: the items of the pattern, in sorted order
        :type pattern: list
        :param support: fault-tolerant support of the pattern
        :type support: int
        """
        if len(pattern) >= self._minLength:
            self._finalPatterns[tuple(pattern)] = support

    def _extend(self, prefix, vectors, items):
        """
        Extend a fault-tolerant frequent pattern depth-first by the items that follow its last item.

        vectors[k] is the bit vector of the transactions that miss exactly k items of the prefix, for k = 0 ... delta,
        so that the transactions that fault-tolerantly contain the prefix are the union of the vectors.

        :param prefix: the items of the pattern
        :type prefix: list
        :param vectors: the vectors of the pattern
        :type vectors: list
        :param items: the items that may extend the pattern
        :type items: list
        """
        delta = self._faultTolerance
        for index, item in enumerate(items):
            bits = self._vector[item]
            missing = self._all & ~bits
            new = [vectors[0] & bits]
            for k in range(1, delta + 1):
                new.append((vectors[k] & bits) | (vectors[k - 1] & missing))
            contained = 0
            for vector in new:
                contained |= vector
            pattern = prefix + [item]
            self._recordCandidate(tuple(pattern))
            support = self._Count(contained)
            # both conditions are anti-monotone, so that a pattern that fails one of them is not extended
            if support < self._leastSup:
                continue
            if any(self._Count(self._vector[i] & contained) < self._leastItemSup for i in pattern):
                continue
            self._save(pattern, support)
            self._extend(pattern, new, items[index + 1:])

    @deprecated(
        "'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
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
        self._finalPatterns = {}
        self._startTime = _ab._time.time()
        self._creatingItemSets()
        self._minSup = self._convert(self._minSupInput)
        self._itemSup = self._convert(self._itemSupInput)
        # the least numbers of transactions that reach the thresholds; 0.07 of 100 transactions is 7 transactions,
        # although 0.07 * 100 is 7.000000000000001 in double precision
        self._leastSup, self._leastItemSup = (
            _math.ceil(_fs.exactThreshold(given, converted, len(self._Database)))
            for given, converted in ((self._minSupInput, self._minSup), (self._itemSupInput, self._itemSup)))
        self._minLength = int(self._minLength)
        self._faultTolerance = int(self._faultTolerance)
        self._vector = {}
        for tid, transaction in enumerate(self._Database):
            for item in transaction:
                self._vector[item] = self._vector.get(item, 0) | (1 << tid)
        self._all = (1 << len(self._Database)) - 1
        # an item that occurs in fewer than itemSup transactions belongs to no pattern
        plist = sorted(item for item, bits in self._vector.items() if self._Count(bits) >= self._leastItemSup)
        self._extend([], [self._all] + [0] * self._faultTolerance, plist)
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
            Columns ``Patterns`` (the items of the pattern separated by a space) and ``Support``:

            * ``Support`` (int) -- fault-tolerant support of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([' '.join(a), b])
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
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python VBFTMine.py inputFile outputFile minSup itemSup minLength faultTolerance [sep]")
        _ab._sys.exit(1)
