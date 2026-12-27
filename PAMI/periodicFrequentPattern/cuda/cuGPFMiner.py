"""cuGPFMiner: periodic-frequent pattern mining in temporal databases on a GPU (CuPy).

The algorithm is implemented by the class :class:`cuGPFMiner`.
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


# the cuda abstract module provides _cp (CuPy), which the basic one does not
from PAMI.periodicFrequentPattern.cuda import abstract as _ab
import pandas as pd
from deprecated import deprecated

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI import _transactionBits as _tb
from PAMI._aprioriJoin import aprioriJoin as _aprioriJoin
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod


class cuGPFMiner(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    r"""Periodic-frequent pattern mining on a GPU with cuGPFMiner (CuPy).

    cuGPFMiner [1]_ discovers the periodic-frequent patterns of a temporal database with an ECLAT-style level-wise
    search whose supports and periodicities are computed on an NVIDIA GPU with CuPy. The transactions of every
    periodic-frequent item are stored as a bit vector of 32-bit words, one bit per transaction in the order of
    timestamps, and a CUDA kernel computes the support and the periodicity of all candidates of a level in parallel
    from the bitwise AND of their vectors and the timestamps of the transactions.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame. In a text file every line is a
        timestamp (a positive int) followed by the items, separated by ``sep``. A data frame has a column ``TS``
        with the timestamps and a column ``Transactions`` with the items of each transaction, as a list or as a
        string joined by ``sep``.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions; a float, or a str with a decimal point, is
        multiplied by the number of transactions, and a str without a decimal point is read as an int.
    maxPer : int, float or str
        Maximum periodicity (maxPer), in the unit of the timestamps. An int is used as it is; a float, or a str with
        a decimal point, is multiplied by the largest timestamp, and a str without a decimal point is read as an
        int.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("cuGPFMiner", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         largest timestamp); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    gPFMinerBit : The same search with PyCUDA and 64-bit words.
    PFECLAT : The same search on the CPU.

    Notes
    -----
    Let :math:`I` be a set of items. A temporal database :math:`TDB` is a list of transactions :math:`(ts, Y)`,
    in which :math:`ts` is a timestamp and :math:`Y \subseteq I`. Let :math:`TS^X = (ts_1, \ldots, ts_m)` be the ordered
    timestamps of the transactions that contain a pattern :math:`X \subseteq I`. The support of :math:`X` is
    :math:`sup(X) = m`. The periods of :math:`X` are :math:`ts_1 - ts_{ini}`, :math:`ts_k - ts_{k-1}` for
    :math:`1 < k \leq m`, and :math:`ts_{fin} - ts_m`, where :math:`ts_{ini} = 0` and :math:`ts_{fin}` is the largest
    timestamp of :math:`TDB`; the periodicity :math:`per(X)` is the largest period. :math:`X` is a periodic-frequent
    pattern if :math:`sup(X) \geq minSup` and :math:`per(X) \leq maxPer`. Since the support cannot increase and the
    periodicity cannot decrease when a pattern is extended, an infrequent or aperiodic pattern is never extended.

    In the running example (the timestamps 1, 2, 3, 4 and 6), :math:`TS^{butter} = (2, 3, 6)` has the periods 2, 1, 3
    and 0, so that butter is frequent at minSup = 3 but not periodic at maxPer = 2, whereas bread (periodicity 2), milk
    (periodicity 2) and {bread, milk} (support 4, periodicity 2) are periodic-frequent.

    The transactions are ordered by timestamp, stably, so that transactions with one timestamp keep their input order,
    and bit :math:`31 - r \bmod 32` of word :math:`\lfloor r / 32 \rfloor` of the vector of an item is set if the item
    occurs in the :math:`r`-th transaction of that order; the kernel reads the timestamp of that transaction from an
    array of the ordered timestamps. The bitwise AND of the vectors of the items of a pattern therefore marks exactly
    the transactions that contain the pattern, so that its popcount is the support and transactions that share a
    timestamp count separately, with a period of 0 between them, as in PF-ECLAT. The class needs an NVIDIA GPU and CuPy
    (``cupy``); its module cannot be imported without it. The example below was not run on a GPU; it shows the calls
    only. By the definition, the result on the running example with minSup = 3 and maxPer = 2 is {bread} (support 5,
    periodicity 2), {milk} (4, 2) and {bread, milk} (4, 2).

    The program was written by Tarun Sreepada under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    cuGPFMiner enumerates the candidates level by level, as PF-ECLAT does, and evaluates all candidates of a level
    in one kernel launch, one CUDA thread per candidate. The algorithm has the following steps.

    1. *Items.* One scan orders the transactions by timestamp (stably) and collects, for every item, the positions
       of its transactions in that order; every item is a candidate. The items with support at least minSup and
       periodicity at most maxPer, in the order of their first occurrence, are output, numbered and stored on the
       GPU as bit vectors of :math:`\lceil |TDB| / 32 \rceil` words of 32 bits, one bit per transaction; the
       ordered timestamps are copied to the GPU once.
    2. *Join and prune of a level.* Two patterns of a level whose items agree except for the last are joined into
       a candidate of the next length (the join step of Apriori), and a candidate is discarded before it is counted
       unless every subset with one item less is a pattern of the level (the prune step); the candidates are copied to the GPU as an array of item numbers.
    3. *Support and periodicity on the GPU.* The thread of a candidate forms, word by word, the bitwise AND of
       the vectors of all its items, adds its popcount to the support, and visits its set bits in increasing order;
       the period of a set bit is the difference between the timestamp of its transaction and that of the previous
       set bit (timestamp 0 for the first one), and the last period runs to :math:`ts_{fin}`. The periodicity is the
       largest period. The scan stops after a word in which the periodicity exceeds maxPer, since it can then only
       exceed maxPer.
    4. *Next level.* The candidates with support at least minSup and periodicity at most maxPer are output and
       form the next level; since the support is anti-monotone and the periodicity is monotone, no superset of a
       rejected candidate is periodic-frequent, so that it is not joined again and the prune step loses no pattern.
       Every periodic-frequent pattern with :math:`k + 1` items is the join of its two subsets that omit one of
       its last two items, so that the search is complete. The search stops when a level produces no candidate.

    Since a bit stands for a transaction and not for a timestamp, a candidate occurs only in the transactions that
    contain all its items, and transactions that share a timestamp are counted separately, with a period of 0
    between them; the support and the periodicity are those of PF-ECLAT also when timestamps repeat or the input is
    not sorted by timestamp.

    *Running example* (the database of the Examples, minSup = 3, maxPer = 2). The five transactions, with the
    timestamps 1, 2, 3, 4 and 6, take the bit positions 0 to 4 of one word. Bread (support 5, periodicity 2) and
    milk (4, 2) receive the numbers 0 and 1 and the vectors with the bits {0, 1, 2, 3, 4} and {0, 1, 3, 4}; butter
    fails maxPer and jam fails minSup. The only candidate of the second level is (bread, milk), whose AND has the
    bits {0, 1, 3, 4}, that is, the timestamps 1, 2, 4 and 6, so that its support is 4 and its periods are 1, 1, 2,
    2 and 0 (periodicity 2); the third level is empty. :meth:`getNumberOfCandidates` returns 5. This trace was
    reproduced by compiling the CUDA C source of the kernel with g++ and running it on the CPU, since no GPU is
    available in the test environment.

    References
    ----------
    .. [1] T. Sreepada, R. U. Kiran, Y. Watanobe and K. Goda, "A novel GPU-accelerated algorithm to discover
       periodic-frequent patterns in temporal databases," in *Proc. IEEE BigData*, 2022, pp. 121-126.
       https://doi.org/10.1109/BigData55660.2022.10020216

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.periodicFrequentPattern.cuda.cuGPFMiner import cuGPFMiner  # doctest: +SKIP
    >>> miner = cuGPFMiner(db, minSup=3, maxPer=2)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    >>> patterns = miner.getPatterns()  # doctest: +SKIP

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.periodicFrequentPattern.cuda.cuGPFMiner inputFile outputFile minSup maxPer [sep]
    """
    
    _iFile = " "
    _oFile = " "
    _sep = " "
    _dbSize = None
    _Database = None
    _minSup = str()
    _maxPer = str()
    _startTime = None
    _endTime = None
    _memoryUSS = float()
    _memoryRSS = float()


    supportAndPeriod = _ab._cp.RawKernel('''
    #define uint32_t unsigned int

    extern "C" __global__
    void supportAndPeriod(
        uint32_t *bitValues, uint32_t arraySize,
        uint32_t *candidates, uint32_t numberOfKeys, uint32_t keySize,
        uint32_t *support, uint32_t *period,
        uint32_t maxPeriod, uint32_t maxTimeStamp,
        uint32_t *timeStamps
        )
    {
        // bit 31 - r % 32 of word r / 32 stands for the r-th transaction in the order of timestamps, and
        // timeStamps[r] is its timestamp; the AND of the vectors of the items of a candidate marks exactly the
        // transactions that contain the candidate
        uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
        if (tid >= numberOfKeys) return;

        uint32_t supportCount = 0;
        uint32_t periodicity = 0;
        uint32_t previous = 0;          // ts_ini = 0, so that the first period is ts_1 - 0

        for (uint32_t i = 0; i < arraySize; i++)
        {
            uint32_t intersection = 0xFFFFFFFF;
            for (uint32_t j = tid * keySize; j < (tid + 1) * keySize; j++)
            {
                intersection = intersection & bitValues[candidates[j] * arraySize + i];
            }
            if (intersection == 0) continue;
            supportCount += __popc(intersection);
            for (uint32_t b = 0; b < 32; b++)
            {
                if ((intersection >> (31 - b)) & 1u)
                {
                    // two transactions with one timestamp give a period of 0
                    uint32_t ts = timeStamps[i * 32 + b];
                    if (ts - previous > periodicity) periodicity = ts - previous;
                    previous = ts;
                }
            }
            if (periodicity > maxPeriod)
            {
                // the periodicity can only grow: the candidate is aperiodic, and its support is not needed
                support[tid] = supportCount;
                period[tid] = periodicity;
                return;
            }
        }
        // the last period, ts_fin - ts_m
        if (maxTimeStamp - previous > periodicity) periodicity = maxTimeStamp - previous;
        support[tid] = supportCount;
        period[tid] = periodicity;
    }
    ''', 'supportAndPeriod')

    def __init__(self, iFile, minSup, maxPer, sep='\t'):
        self._tidSet = set()
        self._finalPatterns = {}
        super().__init__(iFile, minSup, maxPer, sep)
        # the thresholds as the user gave them; mine() converts them anew on every call
        self._minSupInput = minSup
        self._maxPerInput = maxPer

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
            _dbIO.checkColumns(self._iFile, 'cuGPFMiner', 'temporal', columns=('TS', 'Transactions'))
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
        # minSup is a count or a proportion of the number of transactions; maxPer is in timestamp units, so that a
        # proportion is one of the largest timestamp
        self._minSup = self._convert(self._minSupInput, len(Database))
        self._maxPer = self._convert(self._maxPerInput, maxTID)
        newArraysAndItems = {}
        arraySize = _tb.numberOfWords(len(Database), 32)
        self.arraySize = arraySize
        self._timeStamps = _ab._cp.array(_tb.timestampArray(timeStamps, 32), dtype=_ab._np.uint32)
        self._rename = {}
        number = 0
        self._recordCandidates((item,) for item in ArraysAndItems)
        for k, rows in ArraysAndItems.items():
            v = [timeStamps[r] for r in rows]
            if len(v) >= self._minSup:
                # the periods run from 0 to the first timestamp and from the last one to the largest timestamp
                nv = _ab._cp.array([0] + v + [maxTID], dtype=_ab._np.int64)
                differences = _ab._cp.diff(nv)
                maxDiff = int(_ab._cp.max(differences))
                if maxDiff <= self._maxPer:
                    self._finalPatterns[k] = [len(v), maxDiff]
                    newArraysAndItems[tuple([number])] = _tb.packRows(rows, arraySize, 32)
                    self._rename[number] = str(k)
                    number += 1
        return newArraysAndItems

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self.mine()

    def mine(self):
            """Mine the complete set of periodic-frequent patterns from the input database.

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
                # the join and prune steps of Apriori: two patterns of the level that share all items but the last
                # are joined, and a union with a subset that is not a pattern of the level is discarded before it is
                # counted
                # (the support is anti-monotone and the periodicity is monotone)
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

                support = _ab._cp.zeros(numberOfKeys, dtype=_ab._cp.uint32)
                period = _ab._cp.zeros(numberOfKeys, dtype=_ab._cp.uint32)

                self.supportAndPeriod((numberOfKeys // 32 + 1,), (32,),
                                      (
                                          values, self.arraySize,
                                          newKeys, numberOfKeys, keySize,
                                          support, period,
                                          _ab._np.uint32(int(self._maxPer)), _ab._np.uint32(self._maxTS),
                                          self._timeStamps
                                      )
                                      )

                newKeys = _ab._cp.reshape(newKeys, (numberOfKeys, keySize))
                newKeys = _ab._cp.asnumpy(newKeys)
                support = support.get()
                period = period.get()

                newCandidates = []
                for i in range(len(newKeys)):
                    # print(newKeys[i], support[i], period[i])
                    if support[i] >= self._minSup and period[i] <= self._maxPer:
                        newCandidates.append(list(newKeys[i]))
                        rename = [self._rename[j] for j in newKeys[i]]
                        rename = "\t".join(rename)
                        self._finalPatterns[rename] = [support[i], period[i]]

                # print()

                # print(newCandidates)

                candidates = newCandidates

            self._endTime = _ab._time.time()
            process = _ab._psutil.Process(_ab._os.getpid())
            self._memoryRSS = float()
            self._memoryUSS = float()
            self._memoryUSS = process.memory_full_info().uss
            self._memoryRSS = process.memory_info().rss
            print("Periodic-Frequent patterns were generated successfully using cuGPFMiner algorithm ")

    # 'Mine' was the original name of this method; kept so that existing code keeps working.
    Mine = _deprecatedMethod('mine', 'Mine')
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
        """Return the periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the key of :meth:`getPatterns`) and ``Support``, ``Periodicity``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Periodicity`` (int) -- largest period of the pattern
        """

        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a, b[0], b[1]])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity'])
        return dataframe

    def save(self, outFile, fileFormat="csv"):
        """Write the periodic-frequent patterns to a file.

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
                s1 = x.replace(' ', '\t') + ":" + str(y[0]) + ":" + str(y[1])
                writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the list ``[support, periodicity]`` of the pattern (numpy integers).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())
                    

if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = cuGPFMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = cuGPFMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Periodic-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.periodicFrequentPattern.cuda.cuGPFMiner inputFile outputFile minSup maxPer [sep]")
        _ab._sys.exit(1)
