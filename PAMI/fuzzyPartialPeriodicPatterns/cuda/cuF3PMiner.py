"""cuF3PMiner: fuzzy partial periodic pattern mining in quantitative irregular multiple time series on a GPU.

The algorithm is implemented by the class :class:`cuF3PMiner`.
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
from PAMI.fuzzyPartialPeriodicPatterns.cuda import abstract as _ab
# import abstract as _ab

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class cuF3PMiner(CandidatePatternsMixin, _ab._fuzzyPartialPeriodicPatterns):
    r"""Fuzzy partial periodic pattern mining on a GPU with the cuF3PMiner algorithm.

    cuF3PMiner discovers the fuzzy partial periodic patterns of F3P-Miner [1]_ with a breadth-first (level-wise) search
    on a GPU. Every timed fuzzy event is stored as a dense vector of its degrees in all periods, and a CUDA kernel
    computes the fuzzy support of every candidate as the sum of the element-wise minimum of two vectors. Unlike
    :class:`~PAMI.fuzzyPartialPeriodicPatterns.basic.F3PMiner.F3PMiner`, it keeps every region.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input database: the name or URL of a file, or a data frame. Each line of a text file is one transaction (a
        period of the series), written ``times:labels:degrees``: the time of every event, the fuzzy item of every
        event (``item.region``) and its membership degree, each list separated by ``sep`` and in the same order.
        Every event becomes the label ``(time,item.region)``. If an event occurs twice in a line, the larger of its
        degrees is used. A data frame has the columns ``Transactions`` (lists of labels, used as they are) and ``fuzzyValues``
        (lists of degrees).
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
    keepCandidates : bool, default=False
        Keep the candidates tested by :meth:`mine`, so that :meth:`getCandidatePatterns` can return them; their
        number, :meth:`getNumberOfCandidates`, is counted in either case.

    Attributes
    ----------
    timeout : float or None
        Time limit of one call of :meth:`mine`, in seconds; None means no limit.
    memoryLimitMB : float or None
        Limit of the resident memory of the process during :meth:`mine`, in mebibytes; None means no limit.
    keepCandidates : bool
        Whether :meth:`getCandidatePatterns` keeps the candidates tested by :meth:`mine` (see
        :meth:`getNumberOfCandidates`).

    See Also
    --------
    F3PMiner : Depth-first CPU version.
    cuFFIMiner : GPU fuzzy frequent patterns.

    Notes
    -----
    Every line of the input is one transaction, and every event of a line is the fuzzy item ``(t,i.R)``, the fuzzy item
    :math:`i.R` at the time :math:`t`; two events match only if they have the same time and the same fuzzy item. When
    each line holds one period of an irregular multiple time series and :math:`t` is the position within the period, a
    pattern is a set of events that recurs in the periods, and its fuzzy support is the sum over the periods of its
    degree, that is, its fuzzy periodic-support. The code computes

    .. math:: fsup(X) = \sum_{T,\; X \subseteq T} \min_{e \in X} \mu_e(T),

    and reports :math:`X` if :math:`fsup(X) \geq minSup`; no other periodicity measure (such as a maximum period) is
    computed.

    The degree vector of a pattern :math:`X` has one entry per transaction :math:`T`, the degree
    :math:`\min_{e \in X} \mu_e(T)`, or 0 if :math:`T` does not contain :math:`X`; the vector of a union is the
    element-wise minimum of the vectors of its parts, and :math:`fsup(X)` is the sum of its entries. A pattern
    never contains two regions of one timed item (the part of a label before its last ``.``). The keys of
    :meth:`getPatterns` are sorted tuples.

    The class needs an NVIDIA GPU and the package ``cupy``; it uses device 0. Without ``cupy`` the module cannot be
    imported, so that the example below is not run by the tests. Its output was produced with a CPU stand-in for the
    CUDA kernels.

    How it works
    ------------
    cuF3PMiner replaces the depth-first search over fuzzy lists of F3P-Miner by a level-wise search over dense
    degree vectors, so that the fuzzy supports of all candidates of a level are computed in one kernel launch.
    The algorithm has the following steps.

    1. *Degree vectors of the events.* One scan builds the degree vector of every event (the larger degree if an
       event occurs twice in a transaction); every event is a candidate. The events whose fuzzy support reaches
       minSup are output and copied to the GPU; in contrast to F3P-Miner, every region is kept.
    2. *Candidates of a level.* Every pair of patterns of the level is joined into the sorted union of their
       events; a union that has already been output or generated at this level, or that contains two regions of
       one timed item, is skipped, so that every candidate is evaluated once.
    3. *Fuzzy supports on the GPU.* One thread block per candidate sums, over the transactions, the minimum of the
       two vectors and reduces the partial sums in shared memory.
    4. *Next level.* The unions whose fuzzy support reaches minSup are output and, with their vectors, form the
       next level. Since the fuzzy support is anti-monotone (the minimum of the degrees cannot increase when an
       event is added), a union below minSup has no superset that reaches it and is discarded. The search stops
       at an empty level.

    *Running example* (the file of the Examples, minSup = 1). The four events (1,a.L), (2,b.M), (2,c.L) and
    (3,c.L) have the fuzzy supports 2.2, 1.2, 2.6 and 0.4, so that (3,c.L) is discarded. The three unions of the
    first level have the fuzzy supports 0.8 for {(1,a.L), (2,b.M)}, 1.4 for {(1,a.L), (2,c.L)} and 1.0 for
    {(2,b.M), (2,c.L)}, so that the second level holds the last two. Their union {(1,a.L), (2,b.M), (2,c.L)} has
    the fuzzy support 0.6, contributed by the first transaction only, and the search stops.
    :meth:`getNumberOfCandidates` returns 8 (four events and four unions). These numbers were computed by hand
    from the code, since no GPU is available in the test environment; the patterns agree with those of
    F3P-Miner on this file.

    References
    ----------
    .. [1] P. Veena, P. Likhitha, R. U. Kiran, J. M. Luna, P. Fournier-Viger and K. Zettsu, "Discovering fuzzy partial
       periodic patterns in quantitative irregular multiple time series," in *Proc. IEEE International Conference on
       Fuzzy Systems (FUZZ-IEEE)*, 2023, pp. 1-7. https://doi.org/10.1109/FUZZ52849.2023.10309773

    Examples
    --------
    >>> _ = open("fuzzyTimeSeries.txt", "w").write(
    ...     "1\t2\t2:a.L\tb.M\tc.L:0.8\t0.6\t1.0\n"
    ...     "1\t2\t3:a.L\tb.M\tc.L:0.6\t0.2\t0.4\n"
    ...     "1\t2:a.L\tc.L:0.8\t0.6\n"
    ...     "2\t2:b.M\tc.L:0.4\t1.0\n")
    >>> from PAMI.fuzzyPartialPeriodicPatterns.cuda.cuF3PMiner import cuF3PMiner  # doctest: +SKIP
    >>> miner = cuF3PMiner("fuzzyTimeSeries.txt", minSup=1)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Fuzzy partial periodic patterns were generated successfully using cuF3PMiner algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):  # doctest: +SKIP
    ...     print(pattern, round(support, 2))
    ('(1,a.L)',) 2.2
    ('(1,a.L)', '(2,c.L)') 1.4
    ('(2,b.M)',) 1.2
    ('(2,b.M)', '(2,c.L)') 1.0
    ('(2,c.L)',) 2.6

    From a terminal, the program reads ``inputFile``, mines it and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.fuzzyPartialPeriodicPatterns.cuda.cuF3PMiner inputFile outputFile minSup [sep]
    """

    _minSup = float()
    _startTime = float()
    _endTime = float()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = "\t"
    _memoryUSS = float()
    _memoryRSS = float()
    _transactions = []
    _fuzzyValues = []
    _ts = []
    _dbLen = 0

    _supportKernel = _ab._cp.RawKernel(r'''

    extern "C" __global__

    void supportKernel(const float *matrix, const unsigned int *pairsA, const unsigned int *pairsB,
                       float *supports, unsigned int numElements, unsigned int numPairs)
    {
        __shared__ float partial[256];
        unsigned int p = blockIdx.x;
        if (p >= numPairs) return;
        const float *a = matrix + (unsigned long long)pairsA[p] * numElements;
        const float *b = matrix + (unsigned long long)pairsB[p] * numElements;
        float s = 0.0f;
        for (unsigned int t = threadIdx.x; t < numElements; t += blockDim.x)
        {
            float va = a[t];
            float vb = b[t];
            s += va < vb ? va : vb;
        }
        partial[threadIdx.x] = s;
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

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._transactions, self._fuzzyValues, self._ts = [], [], []
        if isinstance(self._iFile, _ab._pd.DataFrame):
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
                    line = line.decode("utf-8")
                    line = line.strip()
                    parts = line.split(":")
                    times = [x for x in parts[0].strip().split(self._sep) if x]
                    items = [x for x in parts[1].strip().split(self._sep) if x]
                    quantities = [float(x) for x in parts[2].strip().split(self._sep) if x]
                    tempList = ["(" + times[k] + "," + items[k] + ")" for k in range(len(times))]
                    self._ts.append(times)
                    self._transactions.append(tempList)
                    self._fuzzyValues.append(quantities)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line = line.strip()
                            parts = line.split(":")
                            times = [x for x in parts[0].strip().split(self._sep) if x]
                            items = [x for x in parts[1].strip().split(self._sep) if x]
                            quantities = [float(x) for x in parts[2].strip().split(self._sep) if x]
                            tempList = ["(" + times[k] + "," + items[k] + ")" for k in range(len(times))]
                            self._ts.append(times)
                            self._transactions.append(tempList)
                            self._fuzzyValues.append(quantities)
                except IOError:
                    print("File Not Found")
                    quit()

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
        """Return the timed item of an event label, the part before its last ``.``."""
        return label.rsplit('.', 1)[0] if '.' in label else label

    def arraysAndItems(self, minSup=None):
        """Build the degree vector of every event and return those of the events that reach minSup."""
        if minSup is None:
            minSup = self._convert(self._minSup)
        ArraysAndItems = {}

        for i in range(self._dbLen):
            for item, fuzzyValue in zip(self._transactions[i], self._fuzzyValues[i]):
                j = tuple([item])
                if j not in ArraysAndItems:
                    ArraysAndItems[j] = _ab._np.zeros(self._dbLen, dtype=_ab._np.float32)
                # an event that occurs twice in a line keeps its larger degree
                ArraysAndItems[j][i] = max(ArraysAndItems[j][i], fuzzyValue)

        newArraysAndItems = {}

        self._recordCandidates(ArraysAndItems)
        for k, v in ArraysAndItems.items():
            support = float(v.sum())
            if support >= minSup:
                self._finalPatterns[k] = support
                newArraysAndItems[k] = _ab._cp.array(v)

        return newArraysAndItems

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
    def startMine(self):
        """Mine the complete set of fuzzy partial periodic patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of fuzzy partial periodic patterns from the input database.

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
            seen = set()
            for i in range(len(ArraysAndItems)):
                # print(i, "/", len(ArraysAndItems), end="\r")
                iList = list(keys[i])
                for j in range(i + 1, len(ArraysAndItems)):
                    jList = list(keys[j])
                    union = tuple(sorted(set(iList + jList)))
                    if union in self._finalPatterns or union in seen:
                        continue
                    if len({self._baseItem(label) for label in union}) < len(union):
                        # a pattern holds at most one region of a timed item
                        continue
                    seen.add(union)
                    pairsA.append(i)
                    pairsB.append(j)
                    unions.append(union)
                    self._recordCandidate(union)

            if len(pairsA) > 0:
                numPairs = len(pairsA)
                matrix = _ab._cp.stack(list(ArraysAndItems.values()))
                pairsA = _ab._np.asarray(pairsA, dtype=_ab._np.uint32)
                pairsB = _ab._np.asarray(pairsB, dtype=_ab._np.uint32)
                supports = _ab._cp.zeros(numPairs, dtype=_ab._cp.float32)
                self._supportKernel((numPairs,), (256,),
                                    (matrix, _ab._cp.array(pairsA), _ab._cp.array(pairsB), supports,
                                     _ab._np.uint32(self._dbLen), _ab._np.uint32(numPairs)))
                supports = supports.get()

                survivors = _ab._np.where(supports >= minSup)[0]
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
        print("Fuzzy partial periodic patterns were generated successfully using cuF3PMiner algorithm ")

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
        """Return the fuzzy partial periodic patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the events of the pattern joined by a space) and ``Support``:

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
        """Write the fuzzy partial periodic patterns to a file.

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
        """Return the fuzzy partial periodic patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the events ``(time,item.region)`` of the pattern, sorted) to the support of the pattern (float).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of fuzzy partial periodic patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Fuzzy Partial Periodic Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in s:", self.getRuntime())

if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = cuF3PMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = cuF3PMiner(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Fuzzy Partial Periodic Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in s:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.fuzzyPartialPeriodicPatterns.cuda.cuF3PMiner inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
