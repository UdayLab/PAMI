"""cuEclatBit: frequent pattern mining in transactional databases on a CUDA GPU.

The algorithm is implemented by the class :class:`cuEclatBit`.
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


from PAMI.frequentPattern.cuda import abstract as _ab
from deprecated import deprecated


def _makeBatchedSupportKernel():
    """
    Build the batched support RawKernel used by cuEclatBit.

    One thread computes the support (popcount of the bit-wise AND) of one candidate
    pair, so a whole candidate level is evaluated in a single kernel launch instead
    of one launch per pair.
    """
    return _ab._cp.RawKernel(r'''

    #define uint32_t unsigned int

    extern "C" __global__

    void batchedSupport(const uint32_t* M, const int* left, const int* right,
                        uint32_t* supports, int numPairs, int numWords)
    {
        int p = blockDim.x * blockIdx.x + threadIdx.x;
        if (p < numPairs)
        {
            const uint32_t* a = M + (size_t)left[p]  * numWords;
            const uint32_t* b = M + (size_t)right[p] * numWords;
            uint32_t s = 0;
            for (int w = 0; w < numWords; ++w)
            {
                s += __popc(a[w] & b[w]);
            }
            supports[p] = s;
        }
        return;
    }

    ''', 'batchedSupport')

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class cuEclatBit(CandidatePatternsMixin, _ab._frequentPatterns):
    r"""Frequent pattern mining with ECLAT over bit vectors on a CUDA GPU (cuEclatBit).

    cuEclatBit discovers the complete set of frequent patterns in a transactional database by the prefix-based
    joins of ECLAT [1]_, with the tid-set of every pattern stored as a bit vector on the GPU. One kernel launch
    computes the supports of all candidates of a level as the population counts of the bitwise AND of two bit
    vectors, and the bit vectors of the frequent candidates are built with one vectorised AND. It combines the
    candidate generation of :class:`cuEclat` with the bit vectors of :class:`cuAprioriBit`.

    Parameters
    ----------
    iFile : str or pandas.DataFrame
        Input transactional database: the name or URL of a text file with one transaction per line and the items
        separated by ``sep``, or a data frame with a column ``Transactions`` whose rows are lists of items. A data
        frame without that column gives an empty database.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float is a proportion of the number of
        transactions (the float is multiplied by the number of transactions and not rounded). A str is read as a
        float if it contains a decimal point and as an int otherwise.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("cuEclatBit", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    cuEclat : GPU ECLAT over tid-lists.
    cuAprioriBit : GPU Apriori over bit vectors.
    PAMI.frequentPattern.basic.ECLATbitset.ECLATbitset : The same idea on the CPU.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    The bit vector of a pattern :math:`X` has one bit per transaction, set if the transaction contains :math:`X`;
    it is stored in 32-bit words, and transaction :math:`t` (counted from 0) is bit :math:`31 - (t \bmod 32)` of
    word :math:`\lfloor t / 32 \rfloor`. Hence :math:`sup(X)` is the number of set bits of the vector, and the
    vector of :math:`X \cup Y` is the bitwise AND of the vectors of :math:`X` and :math:`Y`. A candidate is a
    pattern whose support the algorithm computes and compares with minSup.

    An equivalence class is the set of the patterns of a level that share all items but the last, in the order of
    the items; ECLAT (Equivalence CLAss Transformation) joins only two patterns of the same class. The keys of
    :meth:`getPatterns` are tuples of the items of the pattern in ascending order.

    The class requires an NVIDIA GPU with CUDA and the packages ``cupy`` and ``pycuda``: the module
    ``PAMI.frequentPattern.cuda.abstract`` imports both and initialises CUDA through ``pycuda.autoinit``, so that
    the module cannot be imported without a GPU.

    The program was written by Tarun Sreepada under the supervision of Professor Rage Uday Kiran.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    How it works
    ------------
    cuEclatBit joins the patterns of the same equivalence class, as :class:`cuEclat` does, but stores bit vectors
    instead of tid-lists; the search proceeds level by level over all classes at once, which deviates from the
    depth-first search of ECLAT [1]_.
    Since the joins of a class depend only on the patterns of that class, the level-wise order tests the same
    candidates and finds the same patterns as the depth-first order, at the cost of keeping a whole level in
    memory, which is what allows one kernel launch per level. The algorithm has the following steps.

    1. *Tid-lists and bit vectors of the items.* One scan of the database builds the tid-list of every item. Every
       item is a candidate; the infrequent items are removed, and the tid-lists of the frequent items, in
       ascending order of the items, are converted into bit vectors and copied to the GPU.
    2. *Candidate generation.* Every pair :math:`(P_i, P_j)`, :math:`i < j`, of patterns of a level that share all
       items but the last yields the candidate :math:`P_i \cup \{last(P_j)\}`; all pairs of the level are
       examined.
    3. *Support counting on the GPU.* The bit vectors of the level are stacked into one matrix, and the kernel
       ``batchedSupport``, one thread per candidate, sums the population counts of the words of the AND of the
       two rows; the supports are copied to the host in one transfer.
    4. *Selection.* The candidates with support at least minSup are kept, and their bit vectors are computed by one
       vectorised AND of the selected rows.
    5. *Termination.* The search stops when a level has at most one pattern or generates no candidate, and the
       frequent patterns are returned by :meth:`getPatterns`.

    *Pruning and completeness.* Since :math:`sup(X \cup Y) \leq \min(sup(X), sup(Y))`, an infrequent pattern has no
    frequent superset and is not extended. A frequent pattern :math:`p_1 \ldots p_{k+1}`, with its items in
    ascending order, is the join of its two frequent subsets :math:`p_1 \ldots p_{k-1} p_k` and
    :math:`p_1 \ldots p_{k-1} p_{k+1}`, which share all items but the last; it is therefore generated, and since no
    other pair of patterns of the level has this union, it is generated exactly once.

    *Invariant.* Every pattern of a level is frequent, and its row of the matrix is its exact bit vector.

    *Running example* (the database of the Examples, minSup = 3; the numbers were obtained by
    executing the steps of this code on the CPU, since the example cannot be run without a GPU).
    With the transactions counted from 0, the vectors of bread, butter and milk are 11111, 01101 and 11011 in the
    five most significant bits of one word, and jam, with support 1, is removed. The first level gives
    (bread, butter) 3, (bread, milk) 4 and (butter, milk) 2, since the AND of the vectors of butter and milk is
    01001. At the second level, (bread, butter) and (bread, milk) share the prefix (bread), and their join has
    support 2, so that no pattern remains. :meth:`getNumberOfCandidates` returns 8 (the four items and four
    joins), and five frequent patterns are found.

    References
    ----------
    .. [1] M. J. Zaki, "Scalable algorithms for association mining," *IEEE Transactions on Knowledge and Data
       Engineering*, vol. 12, no. 3, pp. 372-390, 2000. https://doi.org/10.1109/69.846291

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.cuda.cuEclatBit import cuEclatBit  # doctest: +SKIP
    >>> miner = cuEclatBit(db, minSup=3)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Frequent patterns were generated successfully using cuEclatBit algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):  # doctest: +SKIP
    ...     print(pattern, support)
    ('bread',) 5
    ('bread', 'butter') 3
    ('bread', 'milk') 4
    ('butter',) 3
    ('milk',) 4

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to ``outputFile``;
    the optional ``sep`` is the separator of the items.

    .. code-block:: console

       $ python -m PAMI.frequentPattern.cuda.cuEclatBit inputFile outputFile minSup [sep]
    """


    _minSup = float()
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()

    _batchedSupportKernel = _makeBatchedSupportKernel()

    def __init__(self, iFile, minSup, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        super().__init__(iFile, minSup, sep)

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'cuEclatBit', 'transactional')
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
                            self._Database.append(set(temp))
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
            value = (len(self._Database) * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (len(self._Database) * value)
            else:
                value = int(value)
        return value
    
    def arraysAndItems(self):
        """Build the tid-list of every item and record the frequent items."""
        ArraysAndItems = {}

        for i in range(len(self._Database)):
            for j in self._Database[i]:
                j = tuple([j])
                if j not in ArraysAndItems:
                    ArraysAndItems[j] = [i]
                else:
                    ArraysAndItems[j].append(i)

        newArraysAndItems = {}

        self._recordCandidates(ArraysAndItems)
        for k in sorted(ArraysAndItems):
            v = ArraysAndItems[k]
            ArraysAndItems[k] = _ab._np.array(v, dtype=_ab._np.uint32)
            if len(v) >= self._minSup:
                self._finalPatterns[k] = len(v)
                newArraysAndItems[k] = ArraysAndItems[k]

        return newArraysAndItems
    
    def createBitRepresentation(self, ArraysAndItems):
        """Convert the tid-lists of the frequent items into bit vectors on the GPU."""
        bitRep = {}
        arraySize = len(self._Database) // 32 + 1 if len(self._Database) % 32 != 0 else len(self._Database) // 32


        for k, v in ArraysAndItems.items():
            bitRep[k] = _ab._np.zeros(arraySize, dtype=_ab._np.uint32)
            for i in v:
                bitRep[k][i // 32] |= 1 << 31 - (i % 32)

        for k, v in bitRep.items():
            bitRep[k] = _ab._cp.array(v)

        return bitRep

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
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
        self._Database = []
        self._finalPatterns = {}
        self._startTime = _ab._time.time()
        self._creatingItemSets()
        #itemsList = sorted(list(set.union(*self._Database)))  # because Database is list
        self._minSup = self._convert(self._minSupInput)

        ArraysAndItems = self.arraysAndItems()

        ArraysAndItems = self.createBitRepresentation(ArraysAndItems)

        while len(ArraysAndItems) > 1:
            keys = list(ArraysAndItems.keys())
            leftIdx, rightIdx, unions = [], [], []
            for i in range(len(keys)):
                iList = list(keys[i])
                for j in range(i + 1, len(keys)):
                    jList = list(keys[j])
                    if iList[:-1] == jList[:-1] and iList[-1] != jList[-1]:
                        leftIdx.append(i)
                        rightIdx.append(j)
                        unions.append(tuple(iList + [jList[-1]]))
            self._recordCandidates(unions)
            if not leftIdx:
                break

            M = _ab._cp.stack([ArraysAndItems[k] for k in keys])
            numWords = int(M.shape[1])
            left = _ab._cp.asarray(_ab._np.asarray(leftIdx, dtype=_ab._np.int32))
            right = _ab._cp.asarray(_ab._np.asarray(rightIdx, dtype=_ab._np.int32))

            numPairs = len(leftIdx)
            supports = _ab._cp.zeros(numPairs, dtype=_ab._np.uint32)
            threads = 256
            blocks = (numPairs + threads - 1) // threads
            self._batchedSupportKernel(
                (blocks,), (threads,),
                (M.ravel(), left, right, supports,
                 _ab._np.int32(numPairs), _ab._np.int32(numWords)))

            supportsHost = _ab._cp.asnumpy(supports)

            newArraysAndItems = {}
            keepLeft, keepRight = [], []
            for p in range(numPairs):
                if supportsHost[p] >= self._minSup:
                    union = unions[p]
                    if union in newArraysAndItems:
                        continue
                    newArraysAndItems[union] = None
                    keepLeft.append(leftIdx[p])
                    keepRight.append(rightIdx[p])
                    self._finalPatterns[union] = int(supportsHost[p])

            if keepLeft:
                kl = _ab._cp.asarray(_ab._np.asarray(keepLeft, dtype=_ab._np.int32))
                kr = _ab._cp.asarray(_ab._np.asarray(keepRight, dtype=_ab._np.int32))
                newM = _ab._cp.bitwise_and(M[kl], M[kr])
                for idx, union in enumerate(newArraysAndItems.keys()):
                    newArraysAndItems[union] = newM[idx]

            ArraysAndItems = newArraysAndItems

        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using cuEclatBit algorithm ")
            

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
            Columns ``Patterns`` (the items of the pattern separated by spaces) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern

        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([' '.join(map(str, a)) if isinstance(a, tuple) else a.replace('\t', ' ').strip(), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        # dataFrame = dataFrame.replace(r'\r+|\n+|\t+',' ', regex=True)
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Write the frequent patterns to a file.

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
                s1 = ("\t".join(map(str, x)) if isinstance(x, tuple) else x.strip()) + ":" + str(y)
                writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern in ascending order) to the support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = cuEclatBit(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = cuEclatBit(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.frequentPattern.cuda.cuEclatBit inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
