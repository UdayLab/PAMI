"""cuMFFIMiner: multiple fuzzy frequent pattern mining in fuzzy transactional databases on a GPU.

The algorithm is implemented by the class :class:`cuMFFIMiner`.
"""

__copyright__ = """
Copyright (C) 2026 Rage Uday Kiran

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.
"""

from itertools import groupby, islice
from deprecated import deprecated
from PAMI.fuzzyFrequentPattern.cuda import abstract as _ab


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI import _fuzzySupport as _fs


class cuMFFIMiner(CandidatePatternsMixin, _ab._fuzzyFrequentPatterns):
    r"""Multiple fuzzy frequent pattern mining on a GPU with the cuMFFIMiner algorithm.

    cuMFFIMiner discovers the multiple fuzzy frequent patterns of MFFI-Miner [1]_ (every fuzzy region kept, at most one
    region of each item per pattern) with a level-wise search on a GPU instead of the depth-first search over fuzzy
    lists of the paper. The patterns of a level are joined on their common prefix, and the fuzzy supports and the degree
    vectors of the candidates are computed by CUDA kernels in batches.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input fuzzy transactional database, whose membership degrees are given: the name or URL of a file, or a data
        frame. Each line of a text file is one transaction, written as ``labels:degrees``: the fuzzy items (labels
        ``item.region``, such as ``milk.L``) separated by ``sep``, a colon, and their membership degrees in the same
        order, separated by ``sep``. A data frame has the columns ``Transactions`` (lists of labels) and
        ``fuzzyValues`` (lists of degrees). A degree outside [0, 1], two equal labels in a transaction, or a line
        without exactly one colon raise ValueError.
    minSup : int, float or str
        Minimum fuzzy support (minSup). An int is a sum of membership degrees, and a float in (0, 1] is a proportion
        of the number of transactions. A str is read as a float if it contains ``.`` or ``e`` and as an int
        otherwise.
    sep : str, default='\t'
        Separator of the labels and of the degrees in a line, and of the items of a pattern in the output.
    batchSize : int, default=4096
        Largest number of candidate patterns evaluated by one kernel launch.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("cuMFFIMiner", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries a membership in [0, 1].
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``batchSize``: an int of at least 1 (candidate patterns per kernel launch).
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    MFFIMiner : Depth-first CPU version.
    cuFFIMiner : GPU version that joins any two patterns of a level.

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
    fuzzy support is below minSup can reach minSup. The label of a fuzzy item is split at its last ``.`` into the item
    and the region, and a pattern never contains two regions of one item.

    The class needs an NVIDIA GPU and the package ``cupy``; it uses device 0. Without ``cupy`` the module cannot be
    imported, so that the example below is not run by the tests. Its output was obtained by compiling the CUDA C
    source of the kernels with g++ and running it on the CPU, one call per thread of the launch grid.

    The degree vectors and the fuzzy supports are in double precision (float64). Since the GPU adds the degrees in
    another order than a sequential sum, and minSup is rounded when a proportion is multiplied by the number of
    transactions, a fuzzy support within the bound of these rounding errors of minSup (a few units in the last place
    per transaction) is recomputed on the CPU with exact rational arithmetic, from the decimal values of the
    degrees, and compared with the exact minSup; a support equal to minSup by definition, such as
    :math:`0.1 + 0.2 + 0.3` at minSup = 0.2 with three transactions, therefore reaches minSup (see
    :mod:`PAMI._fuzzySupport`).

    How it works
    ------------
    cuMFFIMiner is an Apriori-like level-wise search in which every pattern is represented by the dense vector of
    its degrees in all the transactions (0 where it does not occur), so that the degree vector of a join of two
    patterns is the element-wise minimum of their vectors. The algorithm has the following steps.

    1. *Degree vectors of the fuzzy items.* One scan builds a float64 vector of length :math:`|FDB|` for every
       fuzzy item; every fuzzy item is a candidate. The fuzzy items with :math:`fsup \geq minSup` are output, and,
       in lexicographic order of their labels, they form the first level, whose vectors are copied to the GPU as
       the rows of one matrix.
    2. *Candidate generation.* The patterns of a level that share all but their last fuzzy item are joined in
       pairs, unless the two last fuzzy items are regions of one item or the appended fuzzy item is a region of an
       item of the prefix. A join is discarded before its fuzzy support is computed unless every subset obtained by
       removing one fuzzy item of the prefix is a pattern of the level (the prune step of Apriori; its two parents
       are patterns of the level already), and every remaining join is a candidate.
    3. *Evaluation on the GPU.* The candidates are evaluated in batches of at most ``batchSize``: one kernel
       computes the fuzzy support of every candidate of a batch (one block of 256 threads per candidate, with a
       reduction in shared memory, in double precision; a support within its rounding error of minSup is recomputed
       exactly on the CPU), and a second kernel writes the element-wise minimum of the two parent vectors
       for every candidate that reaches minSup.
    4. *Pruning.* Both tests are safe since the fuzzy support is anti-monotone: a candidate with a subset below
       minSup, or with :math:`fsup < minSup`, has no superset that reaches minSup. The survivors are output and
       form the next level, whose rows are the new vectors.
    5. *Termination.* The search stops when a level has fewer than two patterns. The patterns are returned by
       :meth:`getPatterns` as sorted tuples of labels.

    *Invariant.* The patterns of a level are sorted tuples of labels, listed so that the patterns with a common
    prefix are contiguous; the vector of each holds :math:`\mu_X(T)` for every transaction :math:`T`, and each
    contains at most one region of each item.

    *Running example* (the database of the Examples, minSup = 1; the numbers were obtained by running the CUDA C source
    of the kernels on the CPU). All six fuzzy items reach minSup, and the first level is a.L, a.M, b.H, b.M, c.L, c.M.
    Of the 15 pairs, the three that join two regions of one item are not formed, and of the remaining 12 candidates
    eight reach minSup, for example (a.L, c.L) with :math:`fsup = 2.2`, whereas (a.M, b.H) with 0.6 and (b.M, c.M) with
    0.4 are discarded. At the third level, (a.L, b.H, c.M) and (a.L, b.M, c.M) fail the Apriori test, since (b.H, c.M)
    and (b.M, c.M) are not patterns, and are discarded without being counted; (a.L, b.H, c.L) is a candidate and is
    discarded (0.8), whereas (a.L, b.M, c.L) (1.2) and (a.M, b.M, c.L) (1.0) are output. No two patterns of the third
    level share a prefix, so that the search stops; :meth:`getNumberOfCandidates` returns :math:`6 + 12 + 3 = 21`, and
    16 patterns are found, the same as with :class:`MFFIMiner`.

    References
    ----------
    .. [1] J. C.-W. Lin, T. Li, P. Fournier-Viger, T.-P. Hong, J. M.-T. Wu and J. Zhan, "Efficient mining of multiple
       fuzzy frequent itemsets," *International Journal of Fuzzy Systems*, vol. 19, no. 4, pp. 1032-1040, 2017.
       https://doi.org/10.1007/s40815-016-0246-1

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
    >>> from PAMI.fuzzyFrequentPattern.cuda.cuMFFIMiner import cuMFFIMiner  # doctest: +SKIP
    >>> miner = cuMFFIMiner(db, minSup=1)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Multiple fuzzy frequent patterns were generated successfully using cuMFFIMiner algorithm
    >>> len(miner.getPatterns())  # doctest: +SKIP
    16

    From a terminal, the program reads ``inputFile``, mines it and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.fuzzyFrequentPattern.cuda.cuMFFIMiner inputFile outputFile minSup [sep]
    """

    _supportKernel = _ab._cp.RawKernel(r'''
    extern "C" __global__
    void supportKernel(const double *matrix, const unsigned int *pairsA,
                       const unsigned int *pairsB, double *supports,
                       unsigned long long numElements)
    {
        __shared__ double partial[256];
        unsigned int p = blockIdx.x;
        const double *a = matrix + (unsigned long long)pairsA[p] * numElements;
        const double *b = matrix + (unsigned long long)pairsB[p] * numElements;
        double support = 0.0;
        for (unsigned long long t = threadIdx.x; t < numElements; t += blockDim.x)
            support += fmin(a[t], b[t]);
        partial[threadIdx.x] = support;
        __syncthreads();
        for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1)
        {
            if (threadIdx.x < stride)
                partial[threadIdx.x] += partial[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0)
            supports[p] = partial[0];
    }
    ''', 'supportKernel')

    _intersectionKernel = _ab._cp.RawKernel(r'''
    extern "C" __global__
    void intersectionKernel(const double *matrix, const unsigned int *pairsA,
                            const unsigned int *pairsB, double *output,
                            unsigned long long numElements)
    {
        unsigned int p = blockIdx.x;
        const double *a = matrix + (unsigned long long)pairsA[p] * numElements;
        const double *b = matrix + (unsigned long long)pairsB[p] * numElements;
        double *row = output + (unsigned long long)p * numElements;
        for (unsigned long long t = threadIdx.x; t < numElements; t += blockDim.x)
            row[t] = fmin(a[t], b[t]);
    }
    ''', 'intersectionKernel')

    def __init__(self, iFile, minSup, sep='\t', batchSize=4096):
        super().__init__(iFile, minSup, sep)
        if not isinstance(batchSize, int) or isinstance(batchSize, bool) or batchSize < 1:
            raise ValueError('batchSize must be a positive integer')
        if not isinstance(sep, str) or not sep:
            raise ValueError('sep must be a non-empty string')
        self._batchSize = batchSize
        self._transactions = []
        self._fuzzyValues = []
        self._dbLen = 0

    def _creatingItemSets(self):
        self._transactions = []
        self._fuzzyValues = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            if not {'Transactions', 'fuzzyValues'}.issubset(self._iFile.columns):
                raise ValueError('DataFrame must contain Transactions and fuzzyValues')
            rows = zip(self._iFile['Transactions'], self._iFile['fuzzyValues'])
            for row, (items, values) in enumerate(rows, 1):
                if isinstance(items, str):
                    items = items.split(self._sep) if items.strip() else []
                if isinstance(values, str):
                    values = values.split(self._sep) if values.strip() else []
                self._addTransaction(items, values, row)
        else:
            source = (_dbIO.openUrl(self._iFile, self._sep) if _ab._validators.url(self._iFile)
                      else _dbIO.openDatabase(self._iFile, self._sep))
            with source:
                for row, line in enumerate(source, 1):
                    if isinstance(line, bytes):
                        line = line.decode('utf-8')
                    if not line.strip():
                        continue
                    parts = line.strip().split(':')
                    if len(parts) != 2:
                        raise ValueError(f'Row {row}: expected items:memberships')
                    items = parts[0].strip().split(self._sep) if parts[0].strip() else []
                    values = parts[1].strip().split(self._sep) if parts[1].strip() else []
                    self._addTransaction(items, values, row)

    def _addTransaction(self, items, values, row):
        items = list(items)
        values = list(values)
        if len(items) != len(values):
            raise ValueError(f'Row {row}: items and memberships must have the same length')
        if any(not isinstance(item, str) or not item.strip() for item in items):
            raise ValueError(f'Row {row}: item labels must be non-empty strings')
        items = [item.strip() for item in items]
        if len(set(items)) != len(items):
            raise ValueError(f'Row {row}: duplicate fuzzy item labels')
        values = [float(value) for value in values]
        if any(not _ab._math.isfinite(value) or not 0 <= value <= 1 for value in values):
            raise ValueError(f'Row {row}: memberships must be finite values between 0 and 1')
        self._transactions.append(items)
        self._fuzzyValues.append(values)

    def _convert(self, value):
        if isinstance(value, str):
            value = float(value) if any(c in value.lower() for c in '.e') else int(value)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError('minSup must be an integer count or float proportion')
        if not _ab._math.isfinite(value) or value <= 0:
            raise ValueError('minSup must be positive and finite')
        if isinstance(value, float):
            if value > 1:
                raise ValueError('A float minSup must be a proportion no greater than 1')
            return value * self._dbLen
        return value

    def _baseItem(self, label):
        return label.rsplit('.', 1)[0] if '.' in label else label

    def _singletons(self, minSup):
        items = {}
        for tid, (transaction, values) in enumerate(zip(self._transactions, self._fuzzyValues)):
            for item, value in zip(transaction, values):
                if item not in items:
                    items[item] = _ab._np.zeros(self._dbLen, dtype=_ab._np.float64)
                items[item][tid] = value
        self._recordCandidates((item,) for item in items)
        # the degree vectors on the CPU, for the exact supports of candidates close to minSup
        self._hostVectors = items
        names = list(items)
        sums, reached = _fs.decide([float(items[item].sum()) for item in names], self._dbLen, minSup,
                                   self._minSupExact, lambda p: items[names[p]])
        supports = dict(zip(names, sums.tolist()))
        labels = sorted(item for item, ok in zip(names, reached) if ok)
        keys = [(item,) for item in labels]
        self._finalPatterns = {(item,): supports[item] for item in labels}
        if not keys:
            return keys, None
        matrix = _ab._cp.asarray(_ab._np.stack([items[item] for item in labels]))
        return keys, matrix

    def _candidatePairs(self, keys):
        frequent = set(keys)
        for prefix, group in groupby(enumerate(keys), key=lambda pair: pair[1][:-1]):
            group = list(group)
            used = {self._baseItem(item) for item in prefix}
            for pos, (i, left) in enumerate(group):
                leftBase = self._baseItem(left[-1])
                for nextPos in range(pos + 1, len(group)):
                    j, right = group[nextPos]
                    rightBase = self._baseItem(right[-1])
                    if rightBase == leftBase or rightBase in used:
                        continue
                    candidate = left + (right[-1],)
                    # the prune step of Apriori: a join with a subset that is not a pattern of the level
                    # cannot reach minSup, so that it is discarded before its fuzzy support is computed
                    if all(candidate[:k] + candidate[k + 1:] in frequent
                           for k in range(len(prefix))):
                        self._recordCandidate(candidate)
                        yield i, j, candidate

    def _nextLevel(self, keys, matrix, minSup):
        candidates = self._candidatePairs(keys)
        newKeys = []
        matrices = []
        while True:
            batch = list(islice(candidates, self._batchSize))
            if not batch:
                break
            pairsA = _ab._np.asarray([pair[0] for pair in batch], dtype=_ab._np.uint32)
            pairsB = _ab._np.asarray([pair[1] for pair in batch], dtype=_ab._np.uint32)
            supports = _ab._cp.empty(len(batch), dtype=_ab._cp.float64)
            self._supportKernel((len(batch),), (256,),
                                (matrix, _ab._cp.asarray(pairsA), _ab._cp.asarray(pairsB),
                                 supports, _ab._np.uint64(self._dbLen)))
            # a support within its rounding error of minSup is recomputed exactly on the CPU
            supports, reached = _fs.decide(supports.get(), self._dbLen, minSup, self._minSupExact,
                                           lambda p: _fs.degreesOf(self._hostVectors[label] for label in batch[p][2]))
            survivors = _ab._np.flatnonzero(reached)
            if not len(survivors):
                continue
            output = _ab._cp.empty((len(survivors), self._dbLen), dtype=_ab._cp.float64)
            self._intersectionKernel((len(survivors),), (256,),
                                     (matrix, _ab._cp.asarray(pairsA[survivors]),
                                      _ab._cp.asarray(pairsB[survivors]), output,
                                      _ab._np.uint64(self._dbLen)))
            matrices.append(output)
            for index in survivors:
                candidate = batch[index][2]
                newKeys.append(candidate)
                self._finalPatterns[candidate] = float(supports[index])
        if not newKeys:
            return newKeys, None
        return newKeys, matrices[0] if len(matrices) == 1 else _ab._cp.concatenate(matrices)

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()'.")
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
        self._startTime = _ab._time.time()
        self._finalPatterns = {}
        self._creatingItemSets()
        self._dbLen = len(self._transactions)
        minSup = self._convert(self._minSup)
        # the exact minSup, for the supports that are too close to minSup for a comparison of doubles
        self._minSupExact = _fs.exactThreshold(self._minSup, minSup, self._dbLen)
        _ab._cp.cuda.Device(0).use()
        keys, matrix = self._singletons(minSup)
        while len(keys) > 1:
            keys, matrix = self._nextLevel(keys, matrix, minSup)
        _ab._cp.cuda.get_current_stream().synchronize()
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print('Multiple fuzzy frequent patterns were generated successfully using cuMFFIMiner algorithm')

    def getPatterns(self):
        """Return the fuzzy frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the labels of the fuzzy items of the pattern) to the support of the pattern (float).
        """
        return self._finalPatterns

    def getPatternsAsDataFrame(self):
        """Return the fuzzy frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by ``sep``) and ``Support``:

            * ``Support`` (float) -- fuzzy support of the pattern
        """
        return _ab._pd.DataFrame([(self._sep.join(pattern), support)
                                 for pattern, support in self._finalPatterns.items()],
                                columns=['Patterns', 'Support'])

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
        with open(outFile, 'w', encoding='utf-8') as writer:
            for pattern, support in self._finalPatterns.items():
                writer.write(f'{self._sep.join(pattern)}:{support}\n')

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
        """Print the number of fuzzy frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print('Total number of Multiple Fuzzy Frequent Patterns:', len(self.getPatterns()))
        print('Total Memory in USS:', self.getMemoryUSS())
        print('Total Memory in RSS:', self.getMemoryRSS())
        print('Total ExecutionTime in s:', self.getRuntime())


if __name__ == '__main__':
    if len(_ab._sys.argv) in (4, 5):
        sep = _ab._sys.argv[4] if len(_ab._sys.argv) == 5 else '\t'
        obj = cuMFFIMiner(_ab._sys.argv[1], _ab._sys.argv[3], sep)
        obj.mine()
        obj.save(_ab._sys.argv[2])
        obj.printResults()
    else:
        print('Usage: python -m PAMI.fuzzyFrequentPattern.cuda.cuMFFIMiner inputFile outputFile minSup [sep]')
        _ab._sys.exit(1)
