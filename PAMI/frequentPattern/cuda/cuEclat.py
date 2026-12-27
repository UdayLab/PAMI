"""cuEclat: frequent pattern mining in transactional databases on a CUDA GPU.

The algorithm is implemented by the class :class:`cuEclat`.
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


def _makeBatchedIntersectKernel():
    """
    Build the batched support RawKernel used by cuEclat.

    One thread computes the support of one candidate pair by a two-pointer
    merge-intersection over the two candidates' sorted tid-lists. The tid-lists are
    CSR-packed into ``flat`` with ``offsets`` marking each list's bounds, so a whole
    candidate level is scored in a single kernel launch instead of one
    ``cupy.intersect1d`` call per pair.
    """
    return _ab._cp.RawKernel(r'''

    #define uint32_t unsigned int

    extern "C" __global__

    void batchedIntersectCount(const uint32_t* flat, const int* offsets,
                               const int* left, const int* right,
                               uint32_t* supports, int numPairs)
    {
        int p = blockDim.x * blockIdx.x + threadIdx.x;
        if (p < numPairs)
        {
            int a  = offsets[left[p]];
            int aE = offsets[left[p] + 1];
            int b  = offsets[right[p]];
            int bE = offsets[right[p] + 1];
            uint32_t c = 0;
            while (a < aE && b < bE)
            {
                uint32_t va = flat[a];
                uint32_t vb = flat[b];
                if (va == vb) { c++; a++; b++; }
                else if (va < vb) { a++; }
                else { b++; }
            }
            supports[p] = c;
        }
        return;
    }

    ''', 'batchedIntersectCount')

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class cuEclat(CandidatePatternsMixin, _ab._frequentPatterns):
    r"""Frequent pattern mining with ECLAT over tid-lists on a CUDA GPU (cuEclat).

    cuEclat discovers the complete set of frequent patterns in a transactional database with the vertical
    layout of ECLAT (Equivalence CLAss Transformation) [1]_: every pattern is stored with its tid-list, and two
    patterns are joined only if they share all items but the last (an equivalence class). The supports of the
    candidates of a level are computed in one kernel launch by merge-intersecting their tid-lists on the GPU.
    Unlike :class:`cuApriori`, which joins every pair, the prefix condition generates every candidate once.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("cuEclat", ...)``, which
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
    cuEclatBit : GPU ECLAT over bit vectors.
    cuApriori : GPU Apriori over tid-lists.
    PAMI.frequentPattern.basic.ECLAT.ECLAT : ECLAT on the CPU.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    The tid-list of a pattern :math:`X`, :math:`tid(X)`, is the increasing list of the identifiers of the
    transactions that contain :math:`X`, so that :math:`sup(X) = |tid(X)|` and
    :math:`tid(X \cup Y) = tid(X) \cap tid(Y)`. A candidate is a pattern whose support the algorithm computes and
    compares with minSup.

    An equivalence class is the set of the patterns of a level that share all items but the last, in the order of
    the items; ECLAT (Equivalence CLAss Transformation) joins only two patterns of the same class.

    The class requires an NVIDIA GPU with CUDA and the packages ``cupy`` and ``pycuda``: the module
    ``PAMI.frequentPattern.cuda.abstract`` imports both, and the class selects GPU 0 when it is defined, so
    that the module cannot be imported without a GPU.

    The program was written by Tarun Sreepada under the supervision of Professor Rage Uday Kiran.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    How it works
    ------------
    cuEclat joins the patterns of the same equivalence class and computes the supports of all joins of a level by a
    single kernel launch; the search proceeds level by level over all classes at once, which deviates from the
    depth-first search of one class after another in ECLAT [1]_.
    Since the joins of a class depend only on the patterns of that class, the level-wise order tests the same
    candidates and finds the same patterns as the depth-first order, at the cost of keeping a whole level in
    memory, which is what allows one kernel launch per level. The algorithm has the following steps.

    1. *Tid-lists of the items.* One scan of the database builds the tid-list of every item, with the transactions
       counted from 0. Every item is a candidate; the infrequent items are removed, and the tid-lists of the
       frequent items, in ascending order of the items, are copied to the GPU as arrays of 32-bit unsigned
       integers.
    2. *Candidate generation.* The patterns of a level are kept in lexicographic order, so that every equivalence
       class is a contiguous run. For every pattern :math:`P_i`, the following patterns :math:`P_j` of the same
       class yield the candidate :math:`P_i \cup \{last(P_j)\}`, and the scan of :math:`P_j` stops at the first
       pattern of another class.
    3. *Support counting on the GPU.* The tid-lists of the level are concatenated with an array of offsets, and
       the kernel ``batchedIntersectCount``, one thread per candidate, counts the common entries of the two sorted
       tid-lists by a two-pointer merge; the supports are copied to the host in one transfer.
    4. *Selection.* The candidates with support at least minSup are kept, in the order of generation, which
       preserves the lexicographic order; their tid-lists are computed with ``cupy.intersect1d``.
    5. *Termination.* The search stops when a level has at most one pattern or generates no candidate. The
       frequent patterns are returned by :meth:`getPatterns`, keyed by tuples of their items in ascending order.

    *Pruning and completeness.* Since :math:`sup(X \cup Y) \leq \min(sup(X), sup(Y))`, an infrequent pattern has no
    frequent superset and is not extended. A frequent pattern :math:`p_1 \ldots p_{k+1}`, with its items in
    ascending order, is the join of its two frequent subsets :math:`p_1 \ldots p_{k-1} p_k` and
    :math:`p_1 \ldots p_{k-1} p_{k+1}`, which share all items but the last; it is therefore generated, and since no
    other pair of patterns of the level has this union, it is generated exactly once.

    *Invariant.* Every pattern of a level is frequent, is stored with its exact tid-list, and the patterns of the
    level are in lexicographic order.

    *Running example* (the database of the Examples, minSup = 3; the numbers were obtained by
    executing the steps of this code on the CPU, since the example cannot be run without a GPU).
    The tid-lists (transactions counted from 0) are bread {0, 1, 2, 3, 4}, butter {1, 2, 4}, jam {3} and
    milk {0, 1, 3, 4}; jam is removed. The first level is one class, (bread), (butter), (milk), whose joins are
    (bread, butter) with support 3, (bread, milk) with support 4 and (butter, milk) with support 2; the last is
    infrequent. At the second level, (bread, butter) and (bread, milk) form the class of prefix (bread), and their
    join (bread, butter, milk) has support 2, so that no pattern remains. :meth:`getNumberOfCandidates` returns 8
    (the four items and four joins), and five frequent patterns are found.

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
    >>> from PAMI.frequentPattern.cuda.cuEclat import cuEclat  # doctest: +SKIP
    >>> miner = cuEclat(db, minSup=3)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Frequent patterns were generated successfully using cuEclat algorithm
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

       $ python -m PAMI.frequentPattern.cuda.cuEclat inputFile outputFile minSup [sep]
    """

    _ab._cp.cuda.Device(0).use()



    _minSup = float()
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()

    _batchedIntersectKernel = _makeBatchedIntersectKernel()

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
            _dbIO.checkColumns(self._iFile, 'cuEclat', 'transactional')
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
    
    def _arraysAndItems(self):
        """ 
        Convert the items into arrays for cupy and store them in a dictionary variable
        :return: dictionary variable
        """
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
            ArraysAndItems[k] = _ab._cp.array(v, dtype=_ab._np.uint32)
            if len(v) >= self._minSup:
                self._finalPatterns[k] = len(v)
                newArraysAndItems[k] = ArraysAndItems[k]

        return newArraysAndItems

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
        self._minSup = self._convert(self._minSupInput)

        ArraysAndItems = self._arraysAndItems()

        while len(ArraysAndItems) > 1:
            keys = list(ArraysAndItems.keys())
            tidArrays = [ArraysAndItems[k] for k in keys]
            leftIdx, rightIdx, unions = [], [], []
            for i in range(len(keys)):
                iList = list(keys[i])
                for j in range(i + 1, len(keys)):
                    jList = list(keys[j])
                    if iList[:-1] == jList[:-1] and iList[-1] != jList[-1]:
                        leftIdx.append(i)
                        rightIdx.append(j)
                        unions.append(tuple(iList + [jList[-1]]))
                    else:
                        break
            self._recordCandidates(unions)
            if not leftIdx:
                break

            lengths = [int(a.size) for a in tidArrays]
            flat = _ab._cp.concatenate(tidArrays)
            offsets = _ab._cp.asarray(
                _ab._np.concatenate(([0], _ab._np.cumsum(lengths))).astype(_ab._np.int32))
            left = _ab._cp.asarray(_ab._np.asarray(leftIdx, dtype=_ab._np.int32))
            right = _ab._cp.asarray(_ab._np.asarray(rightIdx, dtype=_ab._np.int32))

            numPairs = len(leftIdx)
            supports = _ab._cp.zeros(numPairs, dtype=_ab._np.uint32)
            threads = 256
            blocks = (numPairs + threads - 1) // threads
            self._batchedIntersectKernel(
                (blocks,), (threads,),
                (flat, offsets, left, right, supports, _ab._np.int32(numPairs)))

            supportsHost = _ab._cp.asnumpy(supports)

            newArraysAndItems = {}
            for p in range(numPairs):
                if supportsHost[p] >= self._minSup:
                    union = unions[p]
                    self._finalPatterns[union] = int(supportsHost[p])
                    newArraysAndItems[union] = _ab._cp.intersect1d(
                        tidArrays[leftIdx[p]], tidArrays[rightIdx[p]], assume_unique=True)

            ArraysAndItems = newArraysAndItems

        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using cuEclat algorithm ")
            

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
            _ap = cuEclat(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = cuEclat(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.frequentPattern.cuda.cuEclat inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)




