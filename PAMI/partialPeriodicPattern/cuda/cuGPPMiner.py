"""cuGPPMiner: partial periodic pattern mining in temporal databases on a GPU (CuPy).

The algorithm is implemented by the class :class:`cuGPPMiner`.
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

from PAMI.partialPeriodicPattern.cuda import abstract as _ab
from deprecated import deprecated

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI import _transactionBits as _tb
from PAMI._aprioriJoin import aprioriJoin as _aprioriJoin
from PAMI._parameterNames import renamedParameters as _renamedParameters


class cuGPPMiner(CandidatePatternsMixin, _ab._partialPeriodicPatterns):
    r"""Partial periodic pattern mining on a GPU with cuGPPMiner (CuPy).

    cuGPPMiner discovers the partial periodic patterns of a temporal database [1]_ with an ECLAT-style level-wise
    search whose periodic supports are computed on an NVIDIA GPU with CuPy. The transactions of every partial
    periodic item are stored as a bit vector of 32-bit words, one bit per transaction in the order of timestamps,
    and a CUDA kernel computes the periodic support of all candidates of a level in parallel from the bitwise AND of
    their vectors and the timestamps of the transactions.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame. In a text file every line is a
        timestamp (an int) followed by the items, separated by ``sep``. A data frame has a column ``TS`` with the
        timestamps and a column ``Transactions`` with the items of each transaction, as a list or as a string
        joined by ``sep``.
    minPS : int, float or str
        Minimum periodic support (minPS). An int is a count; a float, or a str with a decimal point, is multiplied
        by the number of transactions, and a str without a decimal point is read as an int.
    maxPer : int, float or str
        Maximum inter-arrival time (period), in the unit of the timestamps. An int is used as it is; a float, or a
        str with a decimal point, is multiplied by the largest timestamp, and a str without a decimal point is read
        as an int.
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file, and of the items of a string in the
        ``Transactions`` column of a data frame. It does not change the output: the keys of :meth:`getPatterns` are
        the items joined by a tab.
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
    arraySize : int
        Number of 32-bit words of the bit vector of an item, set by :meth:`mine`.
    supportAndPeriod : cupy.RawKernel
        The CUDA kernel that computes the periodic supports of the candidates of a level.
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

       Check these constraints before calling ``mine()``, with
       ``PAMI.constraints.check("PAMI.partialPeriodicPattern.cuda.cuGPPMiner.cuGPPMiner", ...)``, which raises
       :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named ``min...``
       or ``max...`` that is 0, negative, not a number or a ratio above 1 (:class:`PAMI.InvalidThresholdError`);
       every other threshold, such as ``k`` or ``numRegions``, and any other value outside these constraints can
       make the result empty or wrong without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``periodicSupport`` (use ``minPS``) and ``period`` (use ``maxPer``). They are
       still accepted, with a DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    PPP_ECLAT : The same search on the CPU.
    gdscuGPPMiner : The same kernel on bit vectors read from parquet.

    Notes
    -----
    Let :math:`I` be a set of items and let a temporal database :math:`TDB` be a list of transactions
    :math:`(ts, Y)` with a timestamp :math:`ts` and :math:`Y \subseteq I`. Let :math:`TS^X = (ts_1, \ldots, ts_m)` be the
    ordered timestamps of the transactions that contain a pattern :math:`X`. The inter-arrival times of :math:`X` are
    :math:`iat_k = ts_{k+1} - ts_k` for :math:`1 \leq k < m`, and the periodic support of :math:`X` is
    :math:`PS(X) = |\{k : iat_k \leq maxPer\}|`, the number of periodic occurrences. :math:`X` is a partial periodic
    pattern if :math:`PS(X) \geq minPS`. Unlike the periodicity of a periodic-frequent pattern, a long gap only costs one
    periodic occurrence instead of disqualifying the pattern, and the gaps before the first and after the last
    occurrence are not counted. The periodic support is anti-monotone, so that a pattern whose periodic support is below
    minPS is never extended.

    In the running example (timestamps 1, 2, 3, 4 and 6) with period = 2, bread has the inter-arrival times 1, 1, 1 and 2
    (:math:`PS = 4`), milk has 1, 2 and 2 (:math:`PS = 3`), butter has 1 and 3 (:math:`PS = 1`), and {bread, milk} has
    :math:`PS = 3`.

    The transactions are ordered by timestamp, stably, so that transactions with one timestamp keep their
    input order, and bit :math:`31 - r \bmod 32` of word :math:`\lfloor r / 32 \rfloor` of the vector of an item is
    set if the item occurs in the :math:`r`-th transaction of that order; the kernel reads the timestamp of that
    transaction from an array of the ordered timestamps, so that the bitwise AND of the vectors of the items of a
    pattern marks exactly the transactions that contain the pattern. Two patterns of a
    level are joined if they share all items but the last; one CUDA thread computes the periodic support of one
    candidate. The class needs an NVIDIA GPU and CuPy (``cupy``); its module cannot be imported without it.
    The example below was not run on a GPU; it shows the calls only. By the definition, the result on the running
    example with periodicSupport = 2 and period = 2 is {bread} (PS 4), {milk} (PS 3) and {bread, milk} (PS 3).

    The program was written by Tarun Sreepada under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    cuGPPMiner is a level-wise search over bit vectors of transactions in which the periodic supports of all the
    candidates of a level are computed in parallel by a CUDA kernel. The algorithm has the following steps.

    1. *Items.* The database is read on the CPU, its transactions are ordered by timestamp (stably), and the
       positions of the transactions of every item in that order are collected. Every item is a candidate; its
       periodic support is computed with CuPy (counting the differences of at most ``maxPer`` between the ordered
       timestamps of its transactions), and the items that reach minPS are output, numbered in the order of their
       first occurrence, and encoded as bit vectors of :math:`\lceil |TDB| / 32 \rceil` words of 32 bits, one bit
       per transaction; the ordered timestamps are copied to the GPU once.
    2. *Candidate generation.* The items form the first level.
       The candidates of a level are kept in lexicographic order, and two of them that share all their items
       but the last are joined (the join step of Apriori); a union is discarded before its periodic support is
       computed unless every subset with one item less is a pattern of the level (the prune step).
    3. *Evaluation on the GPU.*
       One CUDA thread evaluates one candidate: it computes the bitwise AND of the vectors of its items word by
       word, visits the set bits in ascending order and, after the first set bit, adds one to the periodic support
       for every set bit whose timestamp differs from that of the previous set bit by at most ``maxPer``. The
       candidates whose periodic support reaches minPS are output and form the next level.

    *Pruning.* Only partial periodic patterns are joined, so that a candidate below minPS is never extended. Since
    the periodic support is anti-monotone (removing timestamps either drops an end gap or merges two gaps, which
    never increases the number of gaps of at most ``maxPer``), none of its supersets is partial periodic, and no
    partial periodic pattern is lost. For the same reason the prune step loses no pattern, and every partial periodic
    pattern with :math:`k + 1` items is the join of its two subsets that omit one of its last two items, which are
    partial periodic, so that the search is complete. The search stops when a level produces no candidate, and :meth:`getPatterns` returns every pattern with its periodic
    support.

    Since a bit stands for a transaction and not for a timestamp, a candidate occurs only in the transactions that
    contain all its items, and transactions that share a timestamp are counted separately, with an inter-arrival
    time of 0 between them; the periodic supports are those of :class:`PPP_ECLAT` and :class:`PPPGrowth` also when
    timestamps repeat or the input is not sorted by timestamp.

    *Running example* (the database of the Examples, periodicSupport = 2, period = 2). The five transactions, with
    the timestamps 1, 2, 3, 4 and 6, take the bit positions 0 to 4 of one word. The bits of bread are 0 to 4
    (timestamps 1, 2, 3, 4 and 6, :math:`PS = 4`), those of milk 0, 1, 3 and 4 (timestamps 1, 2, 4 and 6,
    :math:`PS = 3`), those of butter 1, 2 and 4 (:math:`PS = 1`) and that of jam 3 (:math:`PS = 0`), so bread and
    milk become the items 0 and 1. The only candidate of the second level, (0, 1), has the AND with the bits 0, 1, 3
    and 4, whose timestamps 1, 2, 4 and 6 have the distances 1, 2 and 2 and give :math:`PS = 3`; a single pattern
    cannot be joined, so the search stops with {bread}, {milk} and {bread, milk}. The candidates are the four items
    and {bread, milk}, so :meth:`getNumberOfCandidates` returns 5. This trace was reproduced by compiling the CUDA C
    source of the kernel with g++ and running it on the CPU, since CuPy and a GPU are not available in the test
    environment; it equals the output of :class:`PPP_ECLAT`.

    References
    ----------
    .. [1] R. U. Kiran, H. Shang, M. Toyoda and M. Kitsuregawa, "Discovering partial periodic itemsets in temporal
       databases," in *Proc. SSDBM*, 2017, article 30, pp. 1-6. https://doi.org/10.1145/3085504.3085535

    Examples
    --------
    >>> with open("temporalDatabase.txt", "w") as f:
    ...     _ = f.write("1\tbread\tmilk\n2\tbread\tbutter\tmilk\n3\tbread\tbutter\n"
    ...                 "4\tbread\tmilk\tjam\n6\tbread\tbutter\tmilk\n")
    >>> from PAMI.partialPeriodicPattern.cuda.cuGPPMiner import cuGPPMiner  # doctest: +SKIP
    >>> miner = cuGPPMiner("temporalDatabase.txt", minPS=2, maxPer=2)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    >>> patterns = miner.getPatterns()  # doctest: +SKIP

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.partialPeriodicPattern.cuda.cuGPPMiner inputFile outputFile periodicSupport period [sep]
    """

    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _itemsetCount = 0
    _writer = None
    _periodicSupport = str()
    _period = str()


    supportAndPeriod = _ab._cp.RawKernel('''
    #define uint32_t unsigned int

    extern "C" __global__
    void supportAndPeriod(
        uint32_t *bitValues, uint32_t arraySize,
        uint32_t *candidates, uint32_t numberOfKeys, uint32_t keySize,
        uint32_t *period,
        uint32_t maxPeriod, uint32_t maxTimeStamp,
        uint32_t *timeStamps
        )
    {
        // bit 31 - r % 32 of word r / 32 stands for the r-th transaction in the order of timestamps, and
        // timeStamps[r] is its timestamp; the AND of the vectors of the items of a candidate marks exactly the
        // transactions that contain the candidate
        uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
        if (tid >= numberOfKeys) return;

        uint32_t periodicSupport = 0;
        uint32_t previous = 0;
        int seen = 0;                   // the gap before the first occurrence is not an inter-arrival time

        for (uint32_t i = 0; i < arraySize; i++)
        {
            uint32_t intersection = 0xFFFFFFFF;
            for (uint32_t j = tid * keySize; j < (tid + 1) * keySize; j++)
            {
                intersection = intersection & bitValues[candidates[j] * arraySize + i];
            }
            if (intersection == 0) continue;
            for (uint32_t b = 0; b < 32; b++)
            {
                if ((intersection >> (31 - b)) & 1u)
                {
                    // two transactions with one timestamp give an inter-arrival time of 0
                    uint32_t ts = timeStamps[i * 32 + b];
                    if (seen && ts - previous <= maxPeriod) periodicSupport++;
                    previous = ts;
                    seen = 1;
                }
            }
        }
        period[tid] = periodicSupport;
    }
    ''', 'supportAndPeriod')

    @_renamedParameters('periodicSupport', 'period')
    def __init__(self, iFile, minPS, maxPer, sep='\t'):
        self._finalPatterns = {}
        self._mapSupport = {}
        super().__init__(iFile, minPS, maxPer, sep)
        # the thresholds as the user gave them; mine() converts them anew on every call
        self._periodicSupportInput = minPS
        self._periodInput = maxPer

    @staticmethod
    def _convert(value, base):
        """
        To convert the given user specified value: an int is a count, a float (or a str with a decimal point) is a
        proportion of ``base``, and a str without a decimal point is an int.

        :param value: user specified value
        :param base: the quantity of which a proportion is taken
        :return: converted value
        """
        if type(value) is str:
            value = float(value) if '.' in value else int(value)
        if type(value) is float:
            value = base * value
        return value

    def _creatingOneItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        #plist = []
        Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'cuGPPMiner', 'temporal', columns=('TS', 'Transactions'))
            ts, data = [], []
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'TS' in i:
                ts = self._iFile['TS'].tolist()
            if 'Transactions' in i:
                data = self._iFile['Transactions'].tolist()
            for i in range(len(data)):
                # a timestamp is an int; the items are a list or a string joined by sep
                items = data[i].split(self._sep) if isinstance(data[i], str) else list(data[i])
                tr = [ts[i]] + [x for x in items if x]
                Database.append(tr)
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if temp:
                        Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

        # one bit per transaction, in the order of timestamps: transactions with one timestamp stay distinct
        timeStamps, ArraysAndItems, maxTID = _tb.orderTransactions(Database)
        self._maxTS = maxTID
        # minPS is a count or a proportion of the number of transactions; period is in timestamp units, so that a
        # proportion is one of the largest timestamp
        self._periodicSupport = self._convert(self._periodicSupportInput, len(Database))
        self._period = self._convert(self._periodInput, maxTID)
        newArraysAndItems = {}
        arraySize = _tb.numberOfWords(len(Database), 32)
        self.arraySize = arraySize
        self._timeStamps = _ab._cp.array(_tb.timestampArray(timeStamps, 32), dtype=_ab._np.uint32)
        self._rename = {}
        number = 0
        self._recordCandidates((item,) for item in ArraysAndItems)
        for k, rows in ArraysAndItems.items():
            # the timestamps of the transactions of the item, in ascending order
            nv = _ab._cp.array([timeStamps[r] for r in rows], dtype=_ab._np.int64)
            differences = _ab._cp.diff(nv)
            perSup = _ab._cp.count_nonzero(differences <= self._period).get()
            if perSup >= self._periodicSupport:
                self._finalPatterns[k] = perSup
                newArraysAndItems[tuple([number])] = _tb.packRows(rows, arraySize, 32)
                self._rename[number] = str(k)
                number += 1
        return newArraysAndItems

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self):

        """Mine the complete set of partial periodic patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()


    def mine(self):
        """Mine the complete set of partial periodic patterns from the input database.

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
        ArraysAndItems = self._creatingOneItemSets()
        candidates = list(ArraysAndItems.keys())
        candidates = [list(i) for i in candidates]
        values = list(ArraysAndItems.values())

        values = _ab._cp.array(values)
        # print(values)

        # print(type(candidates[0]))

        while len(candidates) > 0:
            # print("Number of Candidates:", len(candidates))
            # the join and prune steps of Apriori: two patterns of the level that share all items but the last
            # are joined, and a union with a subset that is not a pattern of the level is discarded before it is
            # counted
            # (the periodic support is anti-monotone)
            newKeys = [list(union) for _, _, union in _aprioriJoin([tuple(int(x) for x in c) for c in candidates])]

            if len(newKeys) == 0:
                break

            # print(newKeys)

            self._recordCandidates(tuple(self._rename[x] for x in candidate) for candidate in newKeys)
            numberOfKeys = len(newKeys)
            keySize = len(newKeys[0])

            newKeys = _ab._cp.array(newKeys, dtype=_ab._cp.uint32)

            # newKeys = _ab._cp.flatten(newKeys)
            newKeys = _ab._cp.reshape(newKeys, (numberOfKeys * keySize,))

            period = _ab._cp.zeros(numberOfKeys, dtype=_ab._cp.uint32)

            self.supportAndPeriod((numberOfKeys//32 + 1,), (32,),
                                    (
                                        values, self.arraySize,
                                        newKeys, numberOfKeys, keySize,
                                        period,
                                        _ab._np.uint32(int(self._period)), _ab._np.uint32(self._maxTS),
                                        self._timeStamps
                                    )
            )

            newKeys = _ab._cp.reshape(newKeys, (numberOfKeys, keySize))
            newKeys = _ab._cp.asnumpy(newKeys)
            period = period.get()

            newCandidates = []
            for i in range(len(newKeys)):
                # print(newKeys[i], support[i], period[i])
                if period[i] >= self._periodicSupport:
                    newCandidates.append(list(newKeys[i]))
                    rename = [self._rename[j] for j in newKeys[i]]
                    rename = "\t".join(rename)
                    self._finalPatterns[rename] = period[i]

            # print()

            # print(newCandidates)

            candidates = newCandidates

        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryRSS = float()
        self._memoryUSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Partial periodic patterns were generated successfully using cuGPPMiner algorithm ")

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
        """Return the partial periodic patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the key of :meth:`getPatterns`) and ``periodicSupport`` (the periodic support
            of the pattern).
        """

        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a, b])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'periodicSupport'])
        return dataframe

    def save(self, outFile, fileFormat="csv"):
        """Write the partial periodic patterns to a file.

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
                s1 = x.replace(' ', '\t') + ":" + str(y)
                writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the partial periodic patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the periodic support of the pattern (numpy integer).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of partial periodic patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Partial Periodic Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in s:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = cuGPPMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = cuGPPMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Partial Periodic Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in s:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.partialPeriodicPattern.cuda.cuGPPMiner inputFile outputFile periodicSupport period [sep]")
        _ab._sys.exit(1)
