"""gPPMiner: partial periodic pattern mining in temporal databases on a GPU (PyCUDA).

The algorithm is implemented by the class :class:`gPPMiner`.
"""

import os
import csv
import time
import psutil
import numpy as np
from deprecated import deprecated
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

supportAndPeriod = SourceModule(r"""
    
#define uint64_t unsigned long long int

__global__ void supportAndPeriod(uint64_t *bitArray, // one bit per transaction, for every item
                                uint64_t *period, // for period
                                uint64_t *thingsToCompare, // for things to compare
                                uint64_t *thingsToCompareIndex, // for things to compare index
                                uint64_t numberOfThingsToCompare, // for number of things to compare
                                uint64_t numberOfBits, // for number of bits
                                uint64_t numberOfElements, // for number of elements
                                uint64_t maxPeriod, // for max period
                                uint64_t maxTimeStamp, // the largest timestamp (not needed for the periodic support)
                                uint64_t *timeStamps){ // timestamp of every transaction, in bit order

        // bit numberOfBits - 1 - r % numberOfBits of word r / numberOfBits stands for the r-th transaction in the
        // order of timestamps, so that the AND of the vectors of the items marks the transactions that contain them
        uint64_t threadIDX = blockIdx.x * blockDim.x + threadIdx.x;

        if (threadIDX > numberOfThingsToCompare-2) return;

        uint64_t holder = 0;
        uint64_t periodicSupport = 0;
        uint64_t previous = 0;
        bool seen = false; // the gap before the first occurrence is not an inter-arrival time

        for (uint64_t i = 0; i < numberOfElements; i++){
            // intersection
            holder = bitArray[thingsToCompare[thingsToCompareIndex[threadIDX]] * numberOfElements + i];
            for (uint64_t j = thingsToCompareIndex[threadIDX]+1; j < thingsToCompareIndex[threadIDX + 1]; j++){
                holder = holder & bitArray[thingsToCompare[j] * numberOfElements + i];
            }
            if (holder == 0) continue;

            // inter-arrival times between consecutive transactions; one timestamp twice gives 0
            for (uint64_t j = 0; j < numberOfBits; j++){
                if ((holder >> (numberOfBits - 1 - j)) & 1ULL){
                    uint64_t ts = timeStamps[i * numberOfBits + j];
                    if (seen && ts - previous <= maxPeriod) periodicSupport++;
                    previous = ts;
                    seen = true;
                }
            }

        }
        period[threadIDX] = periodicSupport;
        return;

    }

"""
                                )


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI import _transactionBits as _tb
from PAMI._aprioriJoin import aprioriJoin as _aprioriJoin
from PAMI._parameterNames import renamedParameters as _renamedParameters


class gPPMiner(CandidatePatternsMixin):

    r"""Partial periodic pattern mining on a GPU with gPPMiner (PyCUDA).

    gPPMiner discovers the partial periodic patterns [1]_ of a temporal database with an ECLAT-style level-wise
    search whose periodic supports are computed on an NVIDIA GPU with PyCUDA. The transactions of every item are
    stored as a bit vector of 64-bit words, one bit per transaction in the order of timestamps, and a CUDA kernel
    computes the periodic support of all candidates of a level in parallel from the bitwise AND of their vectors and
    the timestamps of the transactions.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input temporal database, read through ``PAMI._databaseIO.openDatabase`` (a text file of any supported
        format, or a data frame with the columns ``TS`` and ``Transactions``). Every transaction is a positive
        integer timestamp followed by its items; the transactions may come in any order of timestamp.
    minPS : int, float or str
        Minimum periodic support (minPS). An int is a count; a float, or a str with a decimal point, is multiplied
        by the number of transactions, and a str without a decimal point is read as an int.
    maxPer : int, float or str
        Maximum inter-arrival time (period), in the unit of the timestamps. An int is used as it is; a float, or a
        str with a decimal point, is multiplied by the largest timestamp, and a str without a decimal point is read
        as an int.
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file.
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
    iFile : str, os.PathLike or pandas.DataFrame
        The input database.
    sep : str
        Separator of the timestamp and the items in a line of a text file.
    minPS : int or float
        The minimum periodic support; after :meth:`mine`, the value converted to a count.
    period : int or float
        The maximum inter-arrival time; after :meth:`mine`, the value converted to the unit of the timestamps.
    Patterns : dict
        The partial periodic patterns found by the last call of :meth:`mine` (see :meth:`getPatterns`).
    maxTimeStamp : int
        The largest timestamp of the database, set by :meth:`mine`.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("gPPMiner", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         largest timestamp); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``filePath`` (use ``iFile``), ``periodicSupport`` (use ``minPS``) and
       ``maxPeriod`` (use ``maxPer``). They are still accepted, with a DeprecationWarning, and will be removed in a
       future version.

    See Also
    --------
    cuGPPMiner : The same search with CuPy.
    PPP_ECLAT : The same search on the CPU.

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

    The transactions are ordered by timestamp, stably, so that transactions with one timestamp keep their input order,
    and bit :math:`63 - r \bmod 64` of word :math:`\lfloor r / 64 \rfloor` of the vector of an item is set if the item
    occurs in the :math:`r`-th transaction of that order; the kernel reads the timestamp of that transaction from an
    array of the ordered timestamps, so that the bitwise AND of the vectors of the items of a pattern marks exactly the
    transactions that contain the pattern. The timestamps must be non-negative integers. A pattern of any length is kept
    if its periodic support is at least ``minPS``. The keys of :meth:`getPatterns` are tuples of str (sorted
    for patterns of two or more items). The class needs an NVIDIA GPU and PyCUDA (``pycuda``); its module cannot be
    imported without it. It has no ``getPatternsAsDataFrame`` or ``save`` method. The example below was not run on a
    GPU; it shows the calls only.

    The module gives no credits.

    How it works
    ------------
    gPPMiner is a recursive, ECLAT-style search over bit vectors of transactions in which the periodic supports of the
    candidates generated from one set of patterns are computed in parallel by a PyCUDA kernel. The algorithm has the
    following steps.

    1. *Items.* The database is read on the CPU, its transactions are ordered by timestamp (stably), and the
       positions of the transactions of every item in that order are collected; the items are sorted in ascending
       order of support. Every item is a candidate, and its periodic support is computed on the CPU. The items that
       reach minPS are output, numbered in that order, and encoded as bit vectors of :math:`\lceil |TDB| / 64
       \rceil` words of 64 bits, one bit per transaction; the vectors and the ordered timestamps are copied to the
       GPU once.
    2. *Candidate generation.* The numbered items form the first set of patterns.
       The candidates of a level are kept in lexicographic order, and two of them that share all their items
       but the last are joined (the join step of Apriori); a union is discarded before its periodic support is
       computed unless every subset with one item less is a pattern of the level (the prune step).
    3. *Evaluation on the GPU.* One CUDA thread evaluates one candidate: it computes the bitwise AND of the vectors
       of its items word by word, visits the set bits in ascending order and, after the first set bit, adds one to
       the periodic support for every set bit whose timestamp differs from that of the previous set bit by at most
       ``maxPer``. The candidates whose periodic support reaches minPS are output (their items sorted by name),
       and the search continues recursively from them while they number at least two.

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

    *Running example* (the database of the Examples, periodicSupport = 2, maxPer = 2). The supports are jam 1,
    butter 3, milk 4 and bread 5, and the periodic supports 0, 1, 3 and 4, so milk and bread become the items 0 and
    1. The five transactions, with the timestamps 1, 2, 3, 4 and 6, take the bit positions 0 to 4 of one word. The
    only candidate generated from milk and bread, (milk, bread), has the AND with the bits 0, 1, 3 and 4, whose
    timestamps 1, 2, 4 and 6 have the distances 1, 2 and 2 and give :math:`PS = 3`; it is output as ``('bread',
    'milk')``, and the search stops. The candidates are the four items and {milk, bread}, so
    :meth:`getNumberOfCandidates` returns 5. This trace was reproduced by compiling the CUDA C source of the kernel
    with g++ and running it on the CPU, since PyCUDA and a GPU are not available in the test environment; it equals
    the output of :class:`PPP_ECLAT`.

    References
    ----------
    .. [1] R. U. Kiran, H. Shang, M. Toyoda and M. Kitsuregawa, "Discovering partial periodic itemsets in temporal
       databases," in *Proc. SSDBM*, 2017, article 30, pp. 1-6. https://doi.org/10.1145/3085504.3085535

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.partialPeriodicPattern.cuda.gPPMiner import gPPMiner  # doctest: +SKIP
    >>> miner = gPPMiner(db, minPS=2, maxPer=2)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    >>> patterns = miner.getPatterns()  # doctest: +SKIP

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.partialPeriodicPattern.cuda.gPPMiner inputFile periodicSupport maxPer [sep]
    """
    supportAndPeriod = supportAndPeriod.get_function("supportAndPeriod")

    @_renamedParameters('filePath', 'periodicSupport', 'maxPeriod')
    def __init__(self, iFile, minPS, maxPer, sep="\t"):
        self.filePath = iFile
        self.sep = sep
        self.periodicSupportInput = minPS
        self.periodicSupport = minPS
        self.Patterns = {}
        self.periodInput = maxPer
        self.period = maxPer
        self.__time = 0
        self.__memRSS = 0
        self.__memUSS = 0
        self.__GPU_MEM = 0
        self.__baseGPUMem = 0

    def __readFile(self):
        """
        Read the file and return the data in a dictionary

        :return: dict: dictionary of the data
        """
        database = []
        _dbIO.checkColumns(self.filePath, 'gPPMiner', 'temporal', cells=True)
        with _dbIO.openDatabase(self.filePath, self.sep) as f:
            reader = csv.reader(f, delimiter=self.sep)
            for row in reader:
                # a white-space line or token is no item
                line = [str(item).strip() for item in row if str(item).strip()]
                if line:
                    database.append(line)
        numberOfTransactions = len(database)
        # one bit per transaction, in the order of timestamps, so that transactions with one timestamp stay
        # distinct; the largest timestamp is taken over all lines, since the input need not be sorted
        self.timeStamps, basePattern, self.maxTimeStamp = _tb.orderTransactions(database)
        self.numberOfTransactions = numberOfTransactions

        # minPS is a count or a proportion of the number of transactions; period is in timestamp units, so that
        # a proportion is one of the largest timestamp
        self.periodicSupport = self._convert(self.periodicSupportInput, numberOfTransactions)
        self.period = self._convert(self.periodInput, self.maxTimeStamp)

        basePattern = dict(
            sorted(basePattern.items(), key=lambda x: len(x[1])))

        return basePattern

    @staticmethod
    def _convert(value, base):
        """
        Convert a user-specified threshold: an int is a count, a float (or a str with a decimal point) is a
        proportion of ``base``, and a str without a decimal point is an int.

        :param value: user-specified value
        :param base: the quantity of which a proportion is taken
        :return: converted value
        """
        if type(value) is str:
            value = float(value) if '.' in value else int(value)
        if type(value) is float:
            value = base * value
        return value

    def __getPeriodicSupport(self, array):
        """
        Get the maximum period of the array

        :param array (list): list of the array
        :return: int: maximum period
        """

        # sort the array
        array = sorted(array)

        periodicSupport = 0

        for i in range(1,len(array)):
            if array[i] - array[i-1] <= self.period:
                periodicSupport += 1

        return periodicSupport

    def __generateBitArray(self, fileData):
        """
        Convert the dictionary into a bit array with valid candidates and return it with
        index which can be used to locate the candidates when multiplied with self.lengthOfArray

        :param: fileData (dict): dictionary of the data
        :return: list: bit array
        :return: list: index of the bit array

        """
        self.numberOfBits = 64
        # one bit per transaction: bit 63 - r % 64 of word r // 64 stands for the r-th transaction in the order of
        # timestamps
        self.bitsToGen = _tb.numberOfWords(self.numberOfTransactions, self.numberOfBits)
        self.lengthOfArray = self.bitsToGen
        index = 0
        index2id = []
        bitValues = []
        for key, rows in fileData.items():
            periodicSupport = self.__getPeriodicSupport([self.timeStamps[r] for r in rows])
            if periodicSupport >= self.periodicSupport:
                index2id.append(key)
                bitValues.append(_tb.packRows(rows, self.bitsToGen, self.numberOfBits))
                index += 1
                self.Patterns[tuple([key])] = periodicSupport
        bitValues = np.array(bitValues, dtype=np.uint64)
        gpuBitArray = cuda.mem_alloc(bitValues.nbytes)
        self.bvnb = bitValues.nbytes
        cuda.memcpy_htod(gpuBitArray, bitValues)
        # the timestamps of the transactions in bit order, read by the kernel for the inter-arrival times
        timeStamps = _tb.timestampArray(self.timeStamps, self.numberOfBits)
        self.gpuTimeStamps = cuda.mem_alloc(timeStamps.nbytes)
        self.bvnb += timeStamps.nbytes
        cuda.memcpy_htod(self.gpuTimeStamps, timeStamps)
        return gpuBitArray, index2id

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self):
        """Mine the complete set of partial periodic patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    # def __eclat(self, bitValues, keys, index2id):
    #     """
    #     Recursive Eclat
    #
    #     Args:
    #     :param bitValues (list): bit array
    #     :param keys (list): list of keys
    #     :param index2id (list): list of index to id
    #     """
    #     print("Number of Keys: " + str(len(keys)))
    #     locations = [0]
    #     newKeys = []
    #     for i in range(len(keys)):
    #         for j in range(i+1, len(keys)):
    #             if keys[i][:-1] == keys[j][:-1] and keys[i][-1] != keys[j][-1]:
    #                 newCan = keys[i] + [keys[j][-1]]
    #                 newKeys.append(newCan)
    #                 locations.append(locations[-1]+len(newKeys[-1]))
    #             else:
    #                 break
    #
    #     if len(locations) > 1:
    #         locations = np.array(locations, dtype=np.uint64)
    #         newKeys = np.array(newKeys, dtype=np.uint64)
    #         newKeys = newKeys.flatten()
    #         period = np.zeros(len(newKeys), dtype=np.uint64)
    #
    #         totalMemory = period.nbytes + \
    #             newKeys.nbytes + locations.nbytes + self.bvnb
    #         if totalMemory > self.__GPU_MEM:
    #             self.__GPU_MEM = totalMemory - self.__baseGPUMem
    #
    #         gpuPeriod = cuda.mem_alloc(period.nbytes)
    #         gpuNewKeys = cuda.mem_alloc(newKeys.nbytes)
    #         gpuLocations = cuda.mem_alloc(locations.nbytes)
    #         cuda.memcpy_htod(gpuPeriod, period)
    #         cuda.memcpy_htod(gpuNewKeys, newKeys)
    #         cuda.memcpy_htod(gpuLocations, locations)
    #
    #         # print("GPU Launching")
    #         self.supportAndPeriod(bitValues, gpuPeriod,
    #                               gpuNewKeys, gpuLocations, np.uint64(
    #                                   len(locations)),
    #                               np.uint64(self.numberOfBits), np.uint64(
    #                                   self.lengthOfArray),
    #                               np.uint64(self.period), np.uint64(
    #                                   self.maxTimeStamp),
    #                               block=(32, 1, 1), grid=(len(locations)//32+1, 1, 1))
    #
    #         cuda.memcpy_dtoh(period, gpuPeriod)
    #         # print("GPU Finished")
    #
    #         # free
    #         gpuPeriod.free()
    #         gpuNewKeys.free()
    #         gpuLocations.free()
    #
    #         keys = newKeys
    #         newKeys = []
    #         for i in range(len(locations)-1):
    #             # print(support[i], period[i])
    #             # print("i: " + str(i), end="\r")
    #             if period[i] > self.periodicSupport:
    #                 key = keys[locations[i]:locations[i+1]]
    #                 nkey = sorted([index2id[key[i]] for i in range(len(key))])
    #                 if tuple(nkey) not in self.Patterns:
    #                     self.Patterns[tuple(nkey)] = period[i]
    #                     newKeys.append(list(key))
    #         # print()
    #
    #         keys = newKeys
    #         if len(keys) > 1:
    #             self.__eclat(bitValues, keys, index2id)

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
        startTime = time.time()
        self.Patterns = {}
        self.__GPU_MEM = 0
        data = self.__readFile()
        self._recordCandidates((key,) for key in data)
        bitValues, index2id = self.__generateBitArray(data)
        keys = []

        for i in range(len(index2id)):
            keys.append([i])

        if len(keys) > 1:
            self.__eclat(bitValues, keys, index2id)

        print(
            "Partial periodic patterns were generated successfully using gPPMiner"
        )
        self.__time = time.time() - startTime
        self.__memRSS = psutil.Process(os.getpid()).memory_info().rss
        self.__memUSS = psutil.Process(os.getpid()).memory_full_info().uss

    def __eclat(self, bitValues, keys, index2id):
        """
        Recursive Eclat

        Args:
        :param bitValues (list): bit array
        :param keys (list): list of keys
        :param index2id (list): list of index to id
        """
        locations = [0]
        # the join and prune steps of Apriori: two patterns of the level that share all items but the last are joined,
        # and a union with a subset that is not a pattern of the level is discarded before it is counted
        # (the periodic support is anti-monotone)
        newKeys = []
        for _, _, union in _aprioriJoin([tuple(int(x) for x in k) for k in keys]):
            newCan = list(union)
            self._recordCandidate(tuple(index2id[key] for key in newCan))
            newKeys.append(newCan)
            locations.append(locations[-1]+len(newKeys[-1]))

        if len(locations) > 1:
            locations = np.array(locations, dtype=np.uint64)
            newKeys = np.array(newKeys, dtype=np.uint64)
            newKeys = newKeys.flatten()
            period = np.zeros(len(newKeys), dtype=np.uint64)

            totalMemory = period.nbytes + \
                newKeys.nbytes + locations.nbytes + self.bvnb
            if totalMemory > self.__GPU_MEM:
                self.__GPU_MEM = totalMemory - self.__baseGPUMem

            gpuPeriod = cuda.mem_alloc(period.nbytes)
            gpuNewKeys = cuda.mem_alloc(newKeys.nbytes)
            gpuLocations = cuda.mem_alloc(locations.nbytes)
            cuda.memcpy_htod(gpuPeriod, period)
            cuda.memcpy_htod(gpuNewKeys, newKeys)
            cuda.memcpy_htod(gpuLocations, locations)

            # print("GPU Launching")
            self.supportAndPeriod(bitValues, gpuPeriod,
                                  gpuNewKeys, gpuLocations, np.uint64(
                                      len(locations)),
                                  np.uint64(self.numberOfBits), np.uint64(
                                      self.lengthOfArray),
                                  np.uint64(self.period), np.uint64(
                                      self.maxTimeStamp), self.gpuTimeStamps,
                                  block=(32, 1, 1), grid=(len(locations)//32+1, 1, 1))

            cuda.memcpy_dtoh(period, gpuPeriod)
            # print("GPU Finished")

            # free
            gpuPeriod.free()
            gpuNewKeys.free()
            gpuLocations.free()

            keys = newKeys
            newKeys = []
            for i in range(len(locations)-1):
                # print(support[i], period[i])
                # print("i: " + str(i), end="\r")
                # the same threshold as for single items: PS >= minPS
                if period[i] >= self.periodicSupport:
                    key = keys[locations[i]:locations[i+1]]
                    nkey = sorted([index2id[key[i]] for i in range(len(key))])
                    if tuple(nkey) not in self.Patterns:
                        self.Patterns[tuple(nkey)] = int(period[i])
                        newKeys.append(list(key))
            # print()

            keys = newKeys
            if len(keys) > 1:
                self.__eclat(bitValues, keys, index2id)


    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """
        return self.__time

    def getMemoryRSS(self):
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """
        return self.__memRSS

    def getMemoryUSS(self):
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """
        return self.__memUSS

    def getGPUMemory(self):
        """Return the GPU memory used by the last mining run.

        Returns
        -------
        int
            Device memory in bytes.
        """
        return self.__GPU_MEM

    def getPatterns(self):
        """Return the partial periodic patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern) to the periodic support of the pattern (int or numpy.uint64).
        """
        return self.Patterns


if __name__ == "__main__":
    import sys
    if len(sys.argv) not in (4, 5):
        print("Usage: python -m PAMI.partialPeriodicPattern.cuda.gPPMiner inputFile periodicSupport maxPeriod [sep]")
        sys.exit(1)
    sep = sys.argv[4] if len(sys.argv) == 5 else "\t"
    obj = gPPMiner(sys.argv[1], sys.argv[2], sys.argv[3], sep)
    obj.mine()
    print("Time: ", obj.getRuntime())
    print("Patterns: ", len(obj.getPatterns()))
    print("GPU MEM: ", obj.getGPUMemory())
    print("Mem RSS: ", obj.getMemoryRSS())
    print("Mem USS: ", obj.getMemoryUSS())
