"""cuFCPGrowth: correlated fuzzy frequent pattern mining in quantitative transactional databases on a GPU.

The algorithm is implemented by the class :class:`cuFCPGrowth`.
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

from deprecated import deprecated
from PAMI.fuzzyCorrelatedPattern.cuda import abstract as _ab
from PAMI import _databaseIO as _dbIO
from PAMI import _fuzzySupport as _fs
from PAMI._aprioriJoin import aprioriJoin as _aprioriJoin
# import abstract as _ab


class _Regions:
    """
    A helper class to fuzzify a raw quantity into its Low/Middle/High region membership values.

    :Attributes:

        low : float
            low region membership value
        middle : float
            middle region membership value
        high : float
            high region membership value
    """

    def __init__(self, quantity):
        self.low = 0.0
        self.middle = 0.0
        self.high = 0.0
        if 1 < quantity <= 11 and quantity != int(quantity):
            quantity = _fs.decimal(quantity)
        if 0 < quantity <= 1:
            self.low = 1.0
        elif 1 <= quantity < 6:
            # a division by 5 is correctly rounded, so that a degree is the double nearest to its exact value
            self.low = float((6 - quantity) / 5)
            self.middle = float((quantity - 1) / 5)
        elif 6 <= quantity <= 11:
            self.middle = float((11 - quantity) / 5)
            self.high = float((quantity - 6) / 5)
        elif quantity > 11:
            self.high = 1.0


from PAMI._candidatePatterns import CandidatePatternsMixin


class cuFCPGrowth(CandidatePatternsMixin, _ab._corelatedFuzzyFrequentPatterns):
    r"""Correlated fuzzy frequent pattern mining on a GPU with the cuFCPGrowth algorithm.

    cuFCPGrowth discovers correlated fuzzy frequent patterns [1]_ in a quantitative transactional database with a
    level-wise search on a GPU. As :class:`~PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth.FCPGrowth`, it fuzzifies every
    quantity into the regions L, M and H itself, but it keeps exactly one region per item (the region with the largest
    fuzzy support) and computes the fuzzy supports of the candidates with a CUDA kernel.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input quantitative transactional database: the name or URL of a file, or a data frame. Each line of a file
        is ``items:quantities``, the items and their quantities in the same order, separated by ``sep``. A data
        frame has the columns ``Transactions`` (lists of items) and ``fuzzyValues`` (lists of quantities).
    minSup : int, float or str
        Minimum fuzzy support (minSup), a sum of membership degrees. An int is used as it is, and a float is
        multiplied by the number of transactions. A str is read as a float (and multiplied) if it contains a decimal
        point and as an int otherwise.
    minAllConf : float or str
        Minimum all-confidence ratio (minAllConf), in [0, 1].
    sep : str, default='\t'
        Separator of the items and of the quantities in a line.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("cuFCPGrowth", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries a membership in [0, 1].
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``minAllConf``: a number in (0, 1].
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    FCPGrowth : Depth-first CPU version.
    cuFFIMiner : GPU fuzzy frequent patterns.

    Notes
    -----
    The quantity :math:`q` of an item is fuzzified into the regions L, M and H by the fixed membership functions of the
    code:

    .. list-table::
       :header-rows: 1

       * - quantity
         - :math:`\mu_L(q)`
         - :math:`\mu_M(q)`
         - :math:`\mu_H(q)`
       * - :math:`0 < q \leq 1`
         - 1
         - 0
         - 0
       * - :math:`1 < q < 6`
         - :math:`1.2 - 0.2q`
         - :math:`0.2q - 0.2`
         - 0
       * - :math:`6 \leq q \leq 11`
         - 0
         - :math:`2.2 - 0.2q`
         - :math:`0.2q - 1.2`
       * - :math:`q > 11`
         - 0
         - 0
         - 1
       * - :math:`q \leq 0`
         - 0
         - 0
         - 0

    Let :math:`I` be a set of items, each of which is described by a set of fuzzy regions (linguistic terms, such as L,
    M and H for low, middle and high). A fuzzy item :math:`i.R` is an item together with one of its regions. In a fuzzy
    database :math:`FDB` every transaction :math:`T` assigns a membership degree :math:`\mu_{i.R}(T) \in (0, 1]` to each
    of its fuzzy items. A pattern :math:`X` is a set of fuzzy items; it occurs in :math:`T` if all its fuzzy items occur
    in :math:`T`, and its degree in :math:`T` is the minimum of their degrees (the minimum t-norm), :math:`\mu_X(T) =
    \min_{i.R \in X} \mu_{i.R}(T)`. The fuzzy support of :math:`X` is the sum of its degrees over the transactions in
    which it occurs,

    .. math:: fsup(X) = \sum_{T \in FDB,\; X \subseteq T} \mu_X(T).

    Since :math:`\mu_{X \cup Y}(T) \leq \mu_X(T)`, the fuzzy support is anti-monotone: no superset of a pattern whose
    fuzzy support is below minSup can reach minSup.

    For every item only the region with the largest fuzzy support is kept (ties favour L, then M). Let :math:`n(i.R)` be
    the number of transactions in which the degree of :math:`i.R` is positive. The ratio of a pattern is

    .. math:: ratio(X) = \frac{fsup(X)}{\max_{i.R \in X} n(i.R)},

    and a pattern is reported if :math:`fsup(X) \geq minSup` and :math:`ratio(X) \geq minAllConf`. The keys of
    :meth:`getPatterns` are those of FCPGrowth: the fuzzy items ``item.region`` of a pattern joined by a tab, in
    ascending order of their fuzzy supports and, for equal supports, in the order of their first occurrence. A candidate is a pattern whose fuzzy support
    the algorithm computes and compares with minSup.

    The class needs an NVIDIA GPU and the package ``cupy``; it uses device 0. Without ``cupy`` the module cannot be
    imported, so that the example below is not run by the tests. Its output was obtained by compiling the CUDA C
    source of the kernels with g++ and running it on the CPU, one call per thread of the launch grid.

    The degree vectors and the fuzzy supports are in double precision (float64). Since the GPU adds the degrees in
    another order than a sequential sum, and minSup is rounded when a proportion is multiplied by the number of
    transactions, a fuzzy support within the bound of these rounding errors of minSup (a few units in the last place
    per transaction) is recomputed on the CPU with exact rational arithmetic, from the decimal values of the
    degrees, and compared with the exact minSup; a support equal to minSup by definition, such as
    :math:`1.4` at minSup = 0.2 with seven transactions, therefore reaches minSup (see
    :mod:`PAMI._fuzzySupport`). The vectors take :math:`8 |FDB|` bytes of device memory per fuzzy item, twice as
    much as in single precision.
    The degrees of the regions are the correctly rounded quotients :math:`(6 - q) / 5` and so on, and the dominant
    region of an item and the comparison of the ratio with minAllConf are decided exactly as well when the values
    are within their rounding error of each other.

    The program was written by Mithun Thangaraj under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    cuFCPGrowth replaces the depth-first search of FCPGrowth by a breadth-first (level-wise) search in which every
    pattern is a dense vector of its degrees in the transactions, stored on the GPU. The algorithm has the following
    steps.

    1. *Fuzzification and selection.* One scan fuzzifies every quantity, accumulates the fuzzy support of every
       region of every item and counts :math:`n(i.R)`; for every item only the region with the largest fuzzy
       support is kept.
    2. *Degree vectors.* A second scan builds, for every kept fuzzy item, the vector of its degrees in the
       :math:`|FDB|` transactions (zero where it does not occur). Every fuzzy item is a candidate; those whose fuzzy
       support (the sum of the vector) reaches minSup form the first level, and they are output if their ratio
       reaches minAllConf.
    3. *Candidate generation (the join and prune steps of Apriori).* Two patterns of a level, sorted tuples of
       (item, region) pairs, that share all pairs but the last are joined, unless their last pairs are regions of one
       item. A union is discarded before its fuzzy support is computed unless every subset with one pair less is a
       pattern of the level, that is, reaches minSup; the all-confidence ratio is not used in this test.
    4. *Support counting on the GPU.* For all candidates of a level, one launch of a CUDA kernel computes
       :math:`fsup(X \cup Y) = \sum_T \min(\mu_X(T), \mu_Y(T))` with a block of 256 threads per candidate and a
       reduction in shared memory, in double precision; a support within its rounding error of minSup is recomputed
       exactly on the CPU. The candidates that reach minSup form the next level, and their degree vectors
       are the element-wise minimum of the vectors of the two joined patterns.
    5. *Output and termination.* The ratio of a surviving candidate uses as denominator the larger of the
       denominators of the two joined patterns, which equals :math:`\max_{i.R \in X} n(i.R)`; the candidate is
       output if the ratio reaches minAllConf, but it is extended in either case. The search stops at the first empty
       level.

    *Pruning.* Since the fuzzy support is anti-monotone, a candidate below minSup cannot be a subset of a desired
    pattern, which is why only the candidates that reach minSup are joined at the next level. The ratio is
    anti-monotone as well, since its numerator cannot increase and its denominator cannot decrease when a fuzzy item
    is added, but the code uses it only as a filter of the output, so that a candidate below minAllConf is still
    extended; this costs extra candidates but loses no pattern. The prune step of step 3 is sound for the same
    reason as the minSup test, and every pattern with :math:`k + 1` pairs that reaches minSup is the join of its two
    subsets that omit one of its last two pairs, so that the search is complete.

    *Running example* (the database of the Examples, minSup = 1, minAllConf = 0.4). The dominant regions are a.L
    (2.6), b.M (2.2) and c.L (3.8), with :math:`n` equal to 4, 4 and 5. The second level has the three candidates
    (a.L, b.M), (a.L, c.L) and (b.M, c.L), of fuzzy support 1.2, 2.2 and 2.0; all reach minSup, but (a.L, b.M), of
    ratio 0.3, is not output. The third level has the single candidate (a.L, b.M, c.L), of fuzzy support 1.2 and ratio
    0.24, and the fourth level is empty. Thus :meth:`getNumberOfCandidates` returns 3 + 3 + 1 = 7, and five patterns
    are output. These numbers were obtained by running the CUDA C source of the kernel on the CPU, since no GPU is
    available to the tests.

    References
    ----------
    .. [1] Lin, N.P., & Chueh, H. (2007). Fuzzy correlation rules mining.
       https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.416.6053&rep=rep1&type=pdf

    Examples
    --------
    >>> _ = open("quantitativeDB.txt", "w").write(
    ...     "a\tb\tc:2\t8\t1\n" "a\tb\tc:3\t10\t4\n" "a\tc:2\t3\n" "b\tc:9\t1\n" "a\tb\tc:4\t6\t2\n")
    >>> from PAMI.fuzzyCorrelatedPattern.cuda.cuFCPGrowth import cuFCPGrowth  # doctest: +SKIP
    >>> miner = cuFCPGrowth("quantitativeDB.txt", minSup=1, minAllConf=0.4)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Correlated fuzzy frequent patterns were generated successfully using cuFCPGrowth algorithm
    >>> for pattern, (support, ratio) in sorted(miner.getPatterns().items()):  # doctest: +SKIP
    ...     print(pattern.split("\t"), round(support, 2), round(ratio, 2))
    ['a.L'] 2.6 0.65
    ['a.L', 'c.L'] 2.2 0.44
    ['b.M'] 2.2 0.55
    ['b.M', 'c.L'] 2.0 0.4
    ['c.L'] 3.8 0.76

    From a terminal, the program reads ``inputFile``, mines it and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.fuzzyCorrelatedPattern.cuda.cuFCPGrowth inputFile outputFile minSup minAllConf [sep]
    """

    _minSup = float()
    _minAllConf = float()
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _sep = "\t"
    _memoryUSS = float()
    _memoryRSS = float()
    _dbLen = 0

    # double-precision fuzzy supports; see PAMI._fuzzySupport
    _supportKernel = _ab._cp.RawKernel(_fs.SUPPORT_KERNEL, 'supportKernel')

    def __init__(self, iFile, minSup, minAllConf, sep='\t'):
        self._finalPatterns = {}
        self._transactions = []
        self._fuzzyValues = []
        super().__init__(iFile, minSup, minAllConf, sep)

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._transactions, self._fuzzyValues = [], []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'cuFCPGrowth', 'fuzzy')
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                self._transactions = self._iFile['Transactions'].tolist()
            if 'fuzzyValues' in i:
                self._fuzzyValues = self._iFile['fuzzyValues'].tolist()
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    if not line.strip():
                        continue
                    line = line.decode("utf-8")
                    line = line.split("\n")[0]
                    parts = line.split(":")
                    parts[0] = parts[0].strip()
                    parts[1] = parts[1].strip()
                    items = parts[0].split(self._sep)
                    quantities = parts[1].split(self._sep)
                    self._transactions.append([x for x in items if x])
                    self._fuzzyValues.append([float(x) for x in quantities if x])
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            if not line.strip():
                                continue
                            line = line.split("\n")[0]
                            parts = line.split(":")
                            parts[0] = parts[0].strip()
                            parts[1] = parts[1].strip()
                            items = parts[0].split(self._sep)
                            quantities = parts[1].split(self._sep)
                            self._transactions.append([x for x in items if x])
                            self._fuzzyValues.append([float(x) for x in quantities if x])
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _convert(self, value):
        """

        To convert the user specified minSup value

        :param value: user specified minSup value

        :type value: int or float or str

        :return: converted type

        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (self._dbLen * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (self._dbLen * value)
            else:
                value = int(value)
        return value

    def arraysAndItems(self, minSup=None):
        """Fuzzify the quantities, keep the dominant region of every item and return the degree vectors of the fuzzy items that reach minSup."""
        if minSup is None:
            minSup = self._convert(self._minSup)
        # the exact minSup, for the supports that are too close to minSup for a comparison of doubles
        self._minSupExact = _fs.exactThreshold(self._minSup, minSup, self._dbLen)
        regionSums = {}
        regionCounts = {}
        for i in range(self._dbLen):
            for item, quantity in zip(self._transactions[i], self._fuzzyValues[i]):
                regions = _Regions(quantity)
                values = {'L': regions.low, 'M': regions.middle, 'H': regions.high}
                if item not in regionSums:
                    regionSums[item] = {'L': [], 'M': [], 'H': []}
                    regionCounts[item] = {'L': 0, 'M': 0, 'H': 0}
                for r, v in values.items():
                    if v > 0:
                        regionSums[item][r].append(v)
                        regionCounts[item][r] += 1

        # keep only the dominant region per item (ties favour L, then M, then H); the sums of the regions are
        # compared exactly when they are within their rounding error of each other
        dominantRegion = {}
        for item, sums in regionSums.items():
            dominantRegion[item] = _fs.dominant(sums)[0]

        ratioDenom = {}
        for item, region in dominantRegion.items():
            ratioDenom[((item, region),)] = regionCounts[item][region]

        ArraysAndItems = {}
        for i in range(self._dbLen):
            for item, quantity in zip(self._transactions[i], self._fuzzyValues[i]):
                region = dominantRegion[item]
                regions = _Regions(quantity)
                value = {'L': regions.low, 'M': regions.middle, 'H': regions.high}[region]
                key = ((item, region),)
                if key not in ArraysAndItems:
                    ArraysAndItems[key] = _ab._np.zeros(self._dbLen, dtype=_ab._np.float64)
                ArraysAndItems[key][i] = value

        self._ratioDenom = {}
        # the degree vectors on the CPU, for the exact supports of candidates close to minSup
        self._hostVectors = ArraysAndItems
        newArraysAndItems = {}
        self._recordCandidates(ArraysAndItems)
        for k, v in ArraysAndItems.items():
            # minSup is compared exactly when the support is within its rounding error of minSup
            supports, reached = _fs.decide(float(v.sum()), self._dbLen, minSup, self._minSupExact, lambda p: v)
            support = float(supports[0])
            if reached[0]:
                denom = ratioDenom[k]
                ratio, reachedRatio = _fs.reachesRatio(support, denom, self._minAllConf, self._dbLen,
                                                       lambda: v) if denom > 0 else (0.0, False)
                if reachedRatio:
                    self._finalPatterns[k] = [support, ratio]
                self._ratioDenom[k] = denom
                newArraysAndItems[k] = _ab._cp.array(v)

        return newArraysAndItems

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of correlated fuzzy frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of correlated fuzzy frequent patterns from the input database.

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
        _ab._cp.cuda.Device(0).use()
        self._startTime = _ab._time.time()
        self._creatingItemSets()
        self._dbLen = len(self._transactions)
        self._finalPatterns = {}
        minSup = self._convert(self._minSup)
        # the threshold as given, for an exact comparison of the ratios that are too close to it
        self._minAllConfInput = self._minAllConf
        self._minAllConf = float(self._minAllConf)

        ArraysAndItems = self.arraysAndItems(minSup)

        while len(ArraysAndItems) > 0:
            newArraysAndItems = {}
            keys = list(ArraysAndItems.keys())

            pairsA, pairsB, unions = [], [], []
            # the join and prune steps of Apriori: two patterns of a level that share all (item, region) pairs but
            # the last are joined, and a union with a subset that is not fuzzy frequent is discarded before its fuzzy
            # support is computed (the fuzzy support is anti-monotone; the all-confidence is not used for pruning)
            for i, j, union in _aprioriJoin(keys):
                if union[-1][0] == union[-2][0]:
                    # a pattern holds at most one region of an item
                    continue
                pairsA.append(i)
                pairsB.append(j)
                unions.append(union)
                self._recordCandidate(union)

            if len(pairsA) > 0:
                numPairs = len(pairsA)
                matrix = _ab._cp.stack(list(ArraysAndItems.values()))
                pairsA = _ab._np.asarray(pairsA, dtype=_ab._np.uint32)
                pairsB = _ab._np.asarray(pairsB, dtype=_ab._np.uint32)
                supports = _ab._cp.zeros(numPairs, dtype=_ab._cp.float64)
                self._supportKernel((numPairs,), (256,),
                                    (matrix, _ab._cp.array(pairsA), _ab._cp.array(pairsB), supports,
                                     _ab._np.uint32(self._dbLen), _ab._np.uint32(numPairs)))
                # a support within its rounding error of minSup is recomputed exactly on the CPU
                supports, reached = _fs.decide(supports.get(), self._dbLen, minSup, self._minSupExact,
                                               lambda p: _fs.degreesOf(
                                                   self._hostVectors[(label,)] for label in unions[p]))

                survivors = _ab._np.flatnonzero(reached)
                if len(survivors) > 0:
                    survA = _ab._cp.array(pairsA[survivors])
                    survB = _ab._cp.array(pairsB[survivors])
                    newMatrix = _ab._cp.minimum(matrix[survA], matrix[survB])
                    for row, idx in enumerate(survivors):
                        union = unions[idx]
                        keyA, keyB = keys[pairsA[idx]], keys[pairsB[idx]]
                        denom = max(self._ratioDenom[keyA], self._ratioDenom[keyB])
                        self._ratioDenom[union] = denom
                        support = float(supports[idx])
                        ratio, reachedRatio = _fs.reachesRatio(
                            support, denom, self._minAllConfInput, self._dbLen,
                            lambda: _fs.degreesOf(self._hostVectors[(pair,)] for pair in union)) \
                            if denom > 0 else (0.0, False)
                        if reachedRatio:
                            self._finalPatterns[union] = [support, ratio]
                        newArraysAndItems[union] = newMatrix[row]

            ArraysAndItems = newArraysAndItems

        self._finalPatterns = self._asFCPGrowthKeys(self._finalPatterns)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Correlated fuzzy frequent patterns were generated successfully using cuFCPGrowth algorithm ")

    def _asFCPGrowthKeys(self, patterns):
        """The patterns under the keys of FCPGrowth: the fuzzy items ``item.region`` of a pattern joined by a tab, in
        ascending order of their fuzzy supports, summed in the order of the transactions as FCPGrowth sums them, and
        in the order of their first occurrence when two supports are equal."""
        rank = {}
        for position, key in enumerate(self._hostVectors):
            total = 0.0
            for value in self._hostVectors[key].tolist():
                total += value
            rank[key[0]] = (total, position)
        return {"\t".join(".".join(pair) for pair in sorted(pattern, key=rank.__getitem__)): value
                for pattern, value in patterns.items()}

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
        """Return the correlated fuzzy frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the fuzzy items of the pattern, written ``item.region`` and joined by a tab) and ``Support``, ``Confidence``:

            * ``Support`` (float) -- fuzzy support of the pattern
            * ``Confidence`` (float) -- all-confidence ratio of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a, b[0], b[1]])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Confidence'])
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Write the correlated fuzzy frequent patterns to a file.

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
            s1 = x + ":" + str(y[0]) + ":" + str(y[1])
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the correlated fuzzy frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, its fuzzy items ``item.region`` joined by a tab, as FCPGrowth writes them) to the
            list [fuzzy support, all-confidence ratio] of the pattern (list of float).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of correlated fuzzy frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Correlated Fuzzy Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in s:", self.getRuntime())

if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = cuFCPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = cuFCPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Correlated Fuzzy Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in s:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.fuzzyCorrelatedPattern.cuda.cuFCPGrowth inputFile outputFile minSup minAllConf [sep]")
        _ab._sys.exit(1)
