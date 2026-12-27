"""cuFFIMiner: fuzzy frequent pattern mining in fuzzy transactional databases on a GPU.

The algorithm is implemented by the class :class:`cuFFIMiner`.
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
from PAMI.fuzzyFrequentPattern.cuda import abstract as _ab
# import abstract as _ab

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI import _fuzzySupport as _fs
from PAMI._aprioriJoin import aprioriJoin as _aprioriJoin


class cuFFIMiner(CandidatePatternsMixin, _ab._fuzzyFrequentPatterns):
    r"""Fuzzy frequent pattern mining on a GPU with the cuFFIMiner algorithm.

    cuFFIMiner discovers the fuzzy frequent patterns of a fuzzy transactional database, as defined by FFI-Miner [1]_,
    with a breadth-first (level-wise) search whose support computations run on a GPU. Every fuzzy item is stored as a
    dense vector of its degrees in all transactions, and the fuzzy support of a candidate is computed by a CUDA kernel
    as the sum of the element-wise minimum of two such vectors.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input fuzzy transactional database, whose membership degrees are given: the name or URL of a file, or a data
        frame. Each line of a text file is one transaction, written as ``labels:degrees``: the fuzzy items (labels
        ``item.region``, such as ``milk.L``) separated by ``sep``, a colon, and their membership degrees in the same
        order, separated by ``sep``. A data frame has the columns ``Transactions`` (lists of labels) and
        ``fuzzyValues`` (lists of degrees).
    minSup : int, float or str
        Minimum fuzzy support (minSup), a sum of membership degrees. An int is used as it is, and a float is
        multiplied by the number of transactions. A str is read as a float (and multiplied) if it contains a decimal
        point and as an int otherwise.
    sep : str, default='\t'
        Separator of the labels and of the degrees in a line of a text file.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("cuFFIMiner", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries a membership in [0, 1].
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    FFIMiner : Depth-first CPU version with region selection.
    cuMFFIMiner : GPU version that joins the fuzzy items depth-first per prefix.

    Notes
    -----
    Let :math:`I` be a set of items, each of which is described by a set of fuzzy regions (linguistic terms, such as L,
    M and H for low, middle and high). A fuzzy item :math:`i.R` is an item together with one of its regions. In a fuzzy
    database :math:`FDB` every transaction :math:`T` assigns a membership degree :math:`\mu_{i.R}(T) \in (0, 1]` to each
    of its fuzzy items. A pattern :math:`X` is a set of fuzzy items; it occurs in :math:`T` if all its fuzzy items occur
    in :math:`T`, and its degree in :math:`T` is the minimum of their degrees (the minimum t-norm), :math:`\mu_X(T) =
    \min_{i.R \in X} \mu_{i.R}(T)`. The fuzzy support of :math:`X` is the sum of its degrees over the transactions in
    which it occurs,

    .. math:: fsup(X) = \sum_{T \in FDB,\; X \subseteq T} \mu_X(T).

    Since :math:`\mu_{X \cup Y}(T) \leq \mu_X(T)`, the fuzzy support is anti-monotone: no superset of a pattern whose
    fuzzy support is below minSup can reach minSup. Every label is a fuzzy item of its own and no region is removed,
    but, as in FFI-Miner, a pattern never contains two regions of one item.

    The class needs an NVIDIA GPU and the package ``cupy``; it uses device 0. Without ``cupy`` the module cannot be
    imported, so that the example below is not run by the tests. Its output was obtained by compiling the CUDA C
    source of the kernels with g++ and running it on the CPU, one call per thread of the launch grid.

    The degree vectors and the fuzzy supports are in double precision (float64). Since the GPU adds the degrees in
    another order than a sequential sum, and minSup is rounded when a proportion is multiplied by the number of
    transactions, a fuzzy support within the bound of these rounding errors of minSup (a few units in the last place
    per transaction) is recomputed on the CPU with exact rational arithmetic, from the decimal values of the
    degrees, and compared with the exact minSup; a support equal to minSup by definition, such as
    :math:`0.1 + 0.2 + 0.3` at minSup = 0.2 with three transactions, therefore reaches minSup (see
    :mod:`PAMI._fuzzySupport`). The vectors take :math:`8 |FDB|` bytes of device memory per fuzzy item, twice as
    much as in single precision.

    The program was written by Mithun Thangaraj under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    cuFFIMiner is a level-wise search in which every pattern is represented by the dense vector of its degrees in
    all the transactions (0 where it does not occur), so that the degree vector of a union of two patterns is the
    element-wise minimum of their vectors and its fuzzy support is the sum of that minimum. The algorithm has the
    following steps.

    1. *Degree vectors of the fuzzy items.* One scan builds a float64 vector of length :math:`|FDB|` for every
       fuzzy item; every fuzzy item is a candidate. Every label is a fuzzy item of its own and no region is
       removed, unlike :class:`FFIMiner` with ``k=1``. The fuzzy items with :math:`fsup \geq minSup` are output,
       their vectors are copied to the GPU, and they form the first level in their order of first occurrence.
    2. *Candidate generation (the join and prune steps of Apriori).* Two patterns of a level, sorted tuples of
       labels, that share all fuzzy items but the last are joined into a candidate with one fuzzy item more, unless
       the two last fuzzy items are regions of one item. A union is discarded before its fuzzy support is computed
       unless every subset with one fuzzy item less is a pattern of the level.
    3. *Evaluation on the GPU.* One kernel launch computes the fuzzy supports of all the candidates of the level,
       one block of 256 threads per candidate, each thread summing the minima of the two vectors over a stride of
       transactions and the block reducing the partial sums in shared memory, in double precision; a support
       within its rounding error of minSup is recomputed exactly on the CPU.
    4. *Pruning.* A candidate with :math:`fsup \geq minSup` is output and joins the next level with the
       element-wise minimum of the two vectors as its vector; the others are discarded, which is safe since the
       fuzzy support is anti-monotone, so that no superset of a discarded candidate can reach minSup. For the same
       reason the prune step of step 2 loses no pattern, and since every fuzzy frequent pattern with :math:`k + 1`
       fuzzy items is the join of its two subsets that omit one of its last two fuzzy items, which are fuzzy
       frequent, the search is complete.
    5. *Termination.* The search stops when a level is empty. The patterns are returned by :meth:`getPatterns` as
       sorted tuples of labels.

    *Invariant.* The vector of every pattern of a level holds :math:`\mu_X(T)` for every transaction :math:`T`, and
    every pattern of a level is fuzzy frequent and contains at most one region of each item.

    *Running example* (the database of the Examples, minSup = 2; the numbers were obtained by running the CUDA C source
    of the kernel on the CPU). The six fuzzy items are candidates, and a.L (2.6), b.M (2.2) and c.L (3.8) reach minSup,
    whereas a.M (1.4), b.H (1.8) and c.M (1.2) do not. The second level has the candidates (a.L, b.M) with :math:`fsup =
    1.2`, which is discarded, (a.L, c.L) with 2.2 and (b.M, c.L) with 2.0. The last two do not share their first fuzzy
    item, so that the third level has no candidate (the union (a.L, b.M, c.L) would also fail the prune step, since its
    subset (a.L, b.M) is not fuzzy frequent), and the search stops; :meth:`getNumberOfCandidates` returns 9, and five
    patterns are found.

    References
    ----------
    .. [1] J. C.-W. Lin, T. Li, P. Fournier-Viger and T.-P. Hong, "A fast algorithm for mining fuzzy frequent itemsets,"
       *Journal of Intelligent & Fuzzy Systems*, vol. 29, no. 6, pp. 2373-2379, 2015. https://doi.org/10.3233/IFS-151936

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({
    ...     "Transactions": [["a.L", "a.M", "b.M", "b.H", "c.L"],
    ...                      ["a.L", "a.M", "b.M", "b.H", "c.L", "c.M"],
    ...                      ["a.L", "a.M", "c.L", "c.M"],
    ...                      ["b.M", "b.H", "c.L"],
    ...                      ["a.L", "a.M", "b.M", "c.L", "c.M"]],
    ...     "fuzzyValues": [[0.8, 0.2, 0.6, 0.4, 1.0],
    ...                     [0.6, 0.4, 0.2, 0.8, 0.4, 0.6],
    ...                     [0.8, 0.2, 0.6, 0.4],
    ...                     [0.4, 0.6, 1.0],
    ...                     [0.4, 0.6, 1.0, 0.8, 0.2]]})
    >>> from PAMI.fuzzyFrequentPattern.cuda.cuFFIMiner import cuFFIMiner  # doctest: +SKIP
    >>> miner = cuFFIMiner(db, minSup=2)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Fuzzy frequent patterns were generated successfully using cuFFIMiner algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):  # doctest: +SKIP
    ...     print(pattern, round(support, 2))
    ('a.L',) 2.6
    ('a.L', 'c.L') 2.2
    ('b.M',) 2.2
    ('b.M', 'c.L') 2.0
    ('c.L',) 3.8

    From a terminal, the program reads ``inputFile``, mines it and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.fuzzyFrequentPattern.cuda.cuFFIMiner inputFile outputFile minSup [sep]
    """

    _minSup = float()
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

    def __init__(self, iFile, minSup, sep='\t'):
        self._finalPatterns = {}
        self._transactions = []
        self._fuzzyValues = []
        super().__init__(iFile, minSup, sep)

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._transactions, self._fuzzyValues = [], []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'cuFFIMiner', 'fuzzy')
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

    @staticmethod
    def _baseItem(label):
        """Return the item of a fuzzy item label, the part before its last ``.``."""
        return label.rsplit('.', 1)[0] if '.' in label else label

    def arraysAndItems(self, minSup=None):
        """Build the degree vector of every fuzzy item and return those of the items that reach minSup."""
        if minSup is None:
            minSup = self._convert(self._minSup)
        # the exact minSup, for the supports that are too close to minSup for a comparison of doubles
        self._minSupExact = _fs.exactThreshold(self._minSup, minSup, self._dbLen)
        ArraysAndItems = {}

        for i in range(self._dbLen):
            for item, fuzzyValue in zip(self._transactions[i], self._fuzzyValues[i]):
                j = tuple([item])
                if j not in ArraysAndItems:
                    ArraysAndItems[j] = _ab._np.zeros(self._dbLen, dtype=_ab._np.float64)
                ArraysAndItems[j][i] = fuzzyValue

        # the degree vectors on the CPU, for the exact supports of candidates close to minSup
        self._hostVectors = ArraysAndItems
        newArraysAndItems = {}

        self._recordCandidates(ArraysAndItems)
        for k, v in ArraysAndItems.items():
            # minSup is compared exactly when the support is within its rounding error of minSup
            supports, reached = _fs.decide(float(v.sum()), self._dbLen, minSup, self._minSupExact, lambda p: v)
            support = float(supports[0])
            if reached[0]:
                self._finalPatterns[k] = support
                newArraysAndItems[k] = _ab._cp.array(v)

        return newArraysAndItems

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of fuzzy frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of fuzzy frequent patterns from the input database.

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

        ArraysAndItems = self.arraysAndItems(minSup)

        while len(ArraysAndItems) > 0:
            # print("Total number of ArraysAndItems:", len(ArraysAndItems))
            newArraysAndItems = {}
            keys = list(ArraysAndItems.keys())

            pairsA, pairsB, unions = [], [], []
            # the join and prune steps of Apriori: two patterns of a level that share all fuzzy items but the last
            # are joined, and a union with a subset that is not fuzzy frequent is discarded before its fuzzy support
            # is computed (the fuzzy support is anti-monotone)
            for i, j, union in _aprioriJoin(keys):
                if self._baseItem(union[-1]) == self._baseItem(union[-2]):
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
                        self._finalPatterns[union] = float(supports[idx])
                        newArraysAndItems[union] = newMatrix[row]

            ArraysAndItems = newArraysAndItems
            # print()

        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Fuzzy frequent patterns were generated successfully using cuFFIMiner algorithm ")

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
        """Return the fuzzy frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Support``:

            * ``Support`` (float) -- fuzzy support of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([" ".join(a), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        # dataFrame = dataFrame.replace(r'\r+|\n+|\t+',' ', regex=True)
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Write the fuzzy frequent patterns to a file.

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
            s1 = "\t".join(x) + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the fuzzy frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the labels of the fuzzy items of the pattern) to the support of the pattern (float).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of fuzzy frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Fuzzy Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in s:", self.getRuntime())

if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = cuFFIMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = cuFFIMiner(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Fuzzy Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in s:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.fuzzyFrequentPattern.cuda.cuFFIMiner inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
