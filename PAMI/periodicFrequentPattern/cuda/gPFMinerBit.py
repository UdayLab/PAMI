"""gPFMinerBit: periodic-frequent pattern mining in temporal databases on a GPU.

The algorithm is implemented by the class :class:`gPFMinerBit`.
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


import os
import sys
import csv
import time
import psutil
import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

from PAMI.periodicFrequentPattern.basic import abstract as _ab
import pandas as pd
from deprecated import deprecated


supportAndPeriod = SourceModule(r"""

__global__ void supportAndPeriod(unsigned long long int *bitArray, // one bit per transaction, for every item
                                unsigned long long int *support, // for support
                                unsigned long long int *period, // for period
                                unsigned long long int *thingsToCompare, // for things to compare
                                unsigned long long int *thingsToCompareIndex, // for things to compare index
                                unsigned long long int numberOfThingsToCompare, // for number of things to compare
                                unsigned long long int numberOfBits, // for number of bits
                                unsigned long long int numberOfElements, // for number of elements
                                unsigned long long int maxPeriod, // for max period
                                unsigned long long int maxTimeStamp, // the largest timestamp, ts_fin
                                unsigned long long int *timeStamps){ // timestamp of every transaction, in bit order

        // bit numberOfBits - 1 - r % numberOfBits of word r / numberOfBits stands for the r-th transaction in the
        // order of timestamps, so that the AND of the vectors of the items marks the transactions that contain them
        unsigned long long int threadIDX = blockIdx.x * blockDim.x + threadIdx.x;

        if (threadIDX > numberOfThingsToCompare-2) return;

        unsigned long long int holder = 0;
        unsigned long long int supportCounter = 0;
        unsigned long long int periodicity = 0;
        unsigned long long int previous = 0; // ts_ini = 0, so that the first period is ts_1 - 0

        for (unsigned long long int i = 0; i < numberOfElements; i++){
            // intersection
            holder = bitArray[thingsToCompare[thingsToCompareIndex[threadIDX]] * numberOfElements + i];
            for (unsigned long long int j = thingsToCompareIndex[threadIDX]+1; j < thingsToCompareIndex[threadIDX + 1]; j++){
                holder = holder & bitArray[thingsToCompare[j] * numberOfElements + i];
            }
            if (holder == 0) continue;
            supportCounter += __popcll(holder);

            // periods between the timestamps of consecutive transactions; one timestamp twice gives 0
            for (unsigned long long int j = 0; j < numberOfBits; j++){
                if ((holder >> (numberOfBits - 1 - j)) & 1ULL){
                    unsigned long long int ts = timeStamps[i * numberOfBits + j];
                    if (ts - previous > periodicity) periodicity = ts - previous;
                    previous = ts;
                }
            }
            if (periodicity > maxPeriod){
                // the periodicity can only grow: the candidate is aperiodic
                period[threadIDX] = periodicity;
                support[threadIDX] = supportCounter;
                return;
            }
        }
        // the last period, ts_fin - ts_m
        if (maxTimeStamp - previous > periodicity) periodicity = maxTimeStamp - previous;
        support[threadIDX] = supportCounter;
        period[threadIDX] = periodicity;
        return;

    }

"""
                                )


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI import _transactionBits as _tb
from PAMI._aprioriJoin import aprioriJoin as _aprioriJoin
from PAMI._parameterNames import renamedParameters as _renamedParameters
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod


class gPFMinerBit(CandidatePatternsMixin):

    r"""Periodic-frequent pattern mining on a GPU with gPFMinerBit (ECLAT over bit vectors).

    gPFMinerBit discovers the periodic-frequent patterns of a temporal database with an ECLAT-style level-wise
    search whose support and periodicity are computed on an NVIDIA GPU with PyCUDA [1]_. The timestamps of every
    periodic-frequent item are stored as a bit vector of 64-bit words, and a CUDA kernel computes the support and
    periodicity of all candidates of a level in parallel from the bitwise AND of their vectors.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input temporal database, read through ``PAMI._databaseIO.openDatabase`` (a text file of any supported
        format, or a data frame with the columns ``TS`` and ``Transactions``). Every transaction is a positive
        integer timestamp followed by its items; the transactions may come in any order of timestamp.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions; a float, or a str with a decimal point, is
        multiplied by the number of transactions, and a str without a decimal point is read as an int.
    maxPer : int, float or str
        Maximum periodicity (maxPer), in the unit of the timestamps. An int is used as it is; a float, or a str with
        a decimal point, is multiplied by the largest timestamp, and a str without a decimal point is read as an
        int.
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
        The input database, as given to the constructor.
    sep : str
        Separator of the timestamp and the items in a line of a text file.
    minSupInput, maxPeriodInput : int, float or str
        The thresholds as given to the constructor; :meth:`mine` converts them anew on every call.
    minSup, maxPer : int or float
        The thresholds in absolute units (a number of transactions and a number of timestamp units), set by
        :meth:`mine`.
    maxTimeStamp : int
        Largest timestamp of the database, set by :meth:`mine`.
    numberOfTransactions : int
        Number of transactions (lines) of the database, set by :meth:`mine`.
    timeStamps : list of int
        Timestamps of the transactions in ascending order (the order of the bits), set by :meth:`mine`.
    Patterns : dict
        The periodic-frequent patterns found by the last call of :meth:`mine` (see :meth:`getPatterns`).
    numberOfBits, bitsToGen, lengthOfArray : int
        Bits per word of the bit vectors (64), number of words of a vector, and length of the vector of an item,
        set by :meth:`mine`.
    bvnb : int
        Size of the bit vectors of all periodic-frequent items and of the array of timestamps in device memory, in
        bytes, set by :meth:`mine`.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("gPFMinerBit", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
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

       Deprecated parameter names: ``filePath`` (use ``iFile``) and ``maxPeriod`` (use ``maxPer``). They are still
       accepted, with a DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    PFECLAT : The same search on the CPU.
    cuGPFMiner : GPU miner based on CuPy.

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

    The transactions are ordered by timestamp, stably, so that transactions with one timestamp keep their input
    order, and bit :math:`63 - r \bmod 64` of word :math:`\lfloor r / 64 \rfloor` of the vector of an item is set if
    the item occurs in the :math:`r`-th transaction of that order; the kernel reads the timestamp of that transaction
    from an array of the ordered timestamps. The bitwise AND of the vectors of the items of a pattern therefore marks
    exactly the transactions that contain the pattern, so that its popcount is the support and transactions that
    share a timestamp count separately, with a period of 0 between them, as in PF-ECLAT. The class needs an
    NVIDIA GPU, the CUDA toolkit and PyCUDA (``pycuda``); its module cannot be imported without them.
    :meth:`getGPUMemory` returns the device memory used. The example below was not run on a GPU; it shows the calls
    only.

    The program was written by Tarun Sreepada under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    gPFMinerBit enumerates the candidates level by level, as PF-ECLAT does, and evaluates all candidates of a
    level in one kernel launch, one CUDA thread per candidate. The algorithm has the following steps.

    1. *Items.* One scan orders the transactions by timestamp (stably) and collects, for every item, the positions
       of its transactions in that order; every item is a candidate. The items are sorted in descending order of
       support, and those with support at least minSup and periodicity at most maxPer are output and stored on the
       GPU as bit vectors of :math:`\lceil |TDB| / 64 \rceil` words of 64 bits, one bit per transaction; the
       ordered timestamps are copied to the GPU once.
    2. *Join and prune of a level.* Two patterns of a level whose items agree except for the last are joined into
       a candidate of the next length (the join step of Apriori), and a candidate is discarded before it is counted
       unless every subset with one item less is a pattern of the level (the prune step); the candidates and the offsets of their items are copied to the GPU.
    3. *Support and periodicity on the GPU.* The thread of a candidate forms, word by word, the bitwise AND of
       the vectors of its items, adds its popcount to the support, and visits its set bits in increasing order; the
       period of a set bit is the difference between the timestamp of its transaction and that of the previous set
       bit (timestamp 0 for the first one), and the last period runs to :math:`ts_{fin}`. The scan stops after a
       word in which the largest period exceeds maxPer, since the periodicity can then only exceed maxPer.
    4. *Next level.* The candidates with support at least minSup and periodicity at most maxPer are output and
       form the next level, which is mined recursively; since the support is anti-monotone and the periodicity is
       monotone, a rejected candidate is not extended and the prune step loses no pattern, and every
       periodic-frequent pattern with :math:`k + 1` items is the join of its two subsets that omit one of its last
       two items, so that the search is complete. The search stops at an empty level.

    Since a bit stands for a transaction and not for a timestamp, a candidate occurs only in the transactions that
    contain all its items, and transactions that share a timestamp are counted separately, with a period of 0
    between them; the support and the periodicity are those of PF-ECLAT also when timestamps repeat or the input is
    not sorted by timestamp. A timestamp of 0 is allowed.

    *Running example* (the database of the Examples, minSup = 3, maxPer = 2). The items in descending order of
    support are bread (support 5, periodicity 2), milk (4, 2), butter (3, 3) and jam (1, 4). The five
    transactions, with the timestamps 1, 2, 3, 4 and 6, take the bit positions 0 to 4 of one word, so that bread
    and milk are stored as vectors with the bits {0, 1, 2, 3, 4} and {0, 1, 3, 4}. The only candidate, (bread,
    milk), has the AND {0, 1, 3, 4}, that is, the timestamps 1, 2, 4 and 6, hence support 4 and periodicity 2, and
    the next level has no candidate. :meth:`getNumberOfCandidates` returns 5. This trace was reproduced by
    compiling the CUDA C source of the kernel with g++ and running it on the CPU, since no GPU is available in the
    test environment.

    References
    ----------
    .. [1] P. Ravikumar, P. Likhitha, B. Venus Vikranth Raj, R. U. Kiran, Y. Watanobe and K. Zettsu, "Efficient
       discovery of periodic-frequent patterns in columnar temporal databases," *Electronics*, vol. 10,
       no. 12, 1478, 2021. https://doi.org/10.3390/electronics10121478

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.periodicFrequentPattern.cuda.gPFMinerBit import gPFMinerBit  # doctest: +SKIP
    >>> miner = gPFMinerBit(db, minSup=3, maxPer=2)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    >>> patterns = miner.getPatterns()  # doctest: +SKIP

    By the definition, the result on the running example is {bread} (support 5, periodicity 2), {milk} (4, 2) and
    {bread, milk} (4, 2), with tuple keys such as ``('bread', 'milk')``.

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.periodicFrequentPattern.cuda.gPFMinerBit inputFile minSup maxPer sep outputFile
    """

    # the kernel is called as self.supportAndPeriod in __eclat
    supportAndPeriod = supportAndPeriod.get_function("supportAndPeriod")

    @_renamedParameters('filePath', 'maxPeriod')
    def __init__(self, iFile, minSup, maxPer, sep="\t"):
        self.filePath = iFile
        self.sep = sep
        self.minSupInput = minSup
        self.minSup = minSup
        self.Patterns = {}
        self.maxPeriodInput = maxPer
        self.maxPeriod = maxPer
        self.__time = 0
        self.__memRSS = 0
        self.__memUSS = 0
        self.__GPU_MEM = 0
        self.__baseGPUMem = 0
        """
         :Methods:
        
        __readFile(): Read the file and return the data in a dictionary

        __getMaxPeriod(): Get the maximum period of the patterns

        __generateBitArray(): Generate the bit array

        getRuntime(): Get the runtime of the algorithm

        getMemoryRSS(): Get the memory used by the program

        getMemoryUSS(): Get the memory used by the program

        getGPUMemory(): Get the GPU memory used by the program

        getPatterns(): Get the patterns"""

    def __readFile(self):
        """
        Read the file and return the data in a dictionary

        :return: dict: dictionary of the data
        """
        database = []
        _dbIO.checkColumns(self.filePath, 'gPFMinerBit', 'temporal', cells=True)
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
        self.timeStamps, rows, self.maxTimeStamp = _tb.orderTransactions(database)
        self.numberOfTransactions = numberOfTransactions
        # every item is mapped to the positions of its transactions in that order
        basePattern = rows

        # minSup is a count or a proportion of the number of transactions; maxPer is in timestamp units, so that a
        # proportion is one of the largest timestamp
        self.minSup = self._convert(self.minSupInput, numberOfTransactions)
        self.maxPeriod = self._convert(self.maxPeriodInput, self.maxTimeStamp)
        basePattern = dict(
            sorted(basePattern.items(), key=lambda x: len(x[1]), reverse=True))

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

    def __getMaxPeriod(self, array):
        """
        Get the maximum period of the array

        :param array (list): list of the array
        :return: int: maximum period
        """

        cur = 0
        per = 0
        # sort the array
        array = sorted(array)
        array.append(self.maxTimeStamp)

        for tid in array:
            per = max(per, tid - cur)
            if per > self.maxPeriod:
                break
            cur = tid
        return per

    def __generateBitArray(self, fileData):
        """
        Convert the dictionary into a bit array with valid candidates and return it with
        index which can be used to locate the candidates when multiplied with self.lengthOfArray

        :param fileData (dict): dictionary of the data

        :return:
            list: bit array
            list: index of the bit array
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
            value = [self.timeStamps[r] for r in rows]
            if len(value) >= self.minSup and self.__getMaxPeriod(value) <= self.maxPeriod:
                index2id.append(key)
                bitValues.append(_tb.packRows(rows, self.bitsToGen, self.numberOfBits))
                index += 1
                self.Patterns[tuple([key])] = [len(
                    value), self.__getMaxPeriod(value)]
        bitValues = np.array(bitValues, dtype=np.uint64)
        gpuBitArray = cuda.mem_alloc(bitValues.nbytes)
        self.bvnb = bitValues.nbytes
        cuda.memcpy_htod(gpuBitArray, bitValues)
        # the timestamps of the transactions in bit order, read by the kernel for the periods
        timeStamps = _tb.timestampArray(self.timeStamps, self.numberOfBits)
        self.gpuTimeStamps = cuda.mem_alloc(timeStamps.nbytes)
        self.bvnb += timeStamps.nbytes
        cuda.memcpy_htod(self.gpuTimeStamps, timeStamps)
        return gpuBitArray, index2id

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
        startTime = time.time()
        self.Patterns = {}
        self.__GPU_MEM = 0
        data = self.__readFile()
        self._recordCandidates((key,) for key in data)
        bitValues, index2id = self.__generateBitArray(data)

        keys = [[i] for i in range(len(index2id))]

        if len(keys) > 1:
            self.__eclat(bitValues, keys, index2id)

        print(
            "Periodic-Frequent patterns were generated successfully using gPFMinerBit"
        )
        self.__time = time.time() - startTime
        self.__memRSS = psutil.Process(os.getpid()).memory_info().rss
        self.__memUSS = psutil.Process(os.getpid()).memory_full_info().uss

    # 'Mine' was the original name of this method; kept so that existing code keeps working.
    Mine = _deprecatedMethod('mine', 'Mine')
    def __eclat(self, bitValues, keys, index2id):
        """
        Recursive Eclat

        :param bitValues (list): bit array
        :param keys (list): list of keys
        :param index2id (list): list of index to id
        """
        locations = [0]
        # the join and prune steps of Apriori: two patterns of the level that share all items but the last are joined,
        # and a union with a subset that is not a pattern of the level is discarded before it is counted
        # (the support is anti-monotone and the periodicity is monotone)
        newKeys = []
        for _, _, union in _aprioriJoin([tuple(int(x) for x in k) for k in keys]):
            newCan = list(union)
            self._recordCandidate(tuple(index2id[key] for key in newCan))
            newKeys.append(newCan)
            locations.append(locations[-1]+len(newKeys[-1]))

        locations = np.array(locations, dtype=np.uint64)
        newKeys = np.array(newKeys, dtype=np.uint64)
        newKeys = newKeys.flatten()
        support = np.zeros(len(newKeys), dtype=np.uint64)
        period = np.zeros(len(newKeys), dtype=np.uint64)

        if len(locations) > 1:
            totalMemory = support.nbytes + period.nbytes + \
                newKeys.nbytes + locations.nbytes + self.bvnb
            if totalMemory > self.__GPU_MEM:
                self.__GPU_MEM = totalMemory - self.__baseGPUMem

            gpuSupport = cuda.mem_alloc(support.nbytes)
            gpuPeriod = cuda.mem_alloc(period.nbytes)
            gpuNewKeys = cuda.mem_alloc(newKeys.nbytes)
            gpuLocations = cuda.mem_alloc(locations.nbytes)

            cuda.memcpy_htod(gpuSupport, support)
            cuda.memcpy_htod(gpuPeriod, period)
            cuda.memcpy_htod(gpuNewKeys, newKeys)
            cuda.memcpy_htod(gpuLocations, locations)

            # print("Number of New Keys: " + str(len(newKeys)))

            self.supportAndPeriod(bitValues, gpuSupport, gpuPeriod,
                                  gpuNewKeys, gpuLocations, np.uint64(
                                      len(locations)),
                                  np.uint64(self.numberOfBits), np.uint64(
                                      self.lengthOfArray),
                                  np.uint64(int(self.maxPeriod)), np.uint64(
                                      self.maxTimeStamp), self.gpuTimeStamps,
                                  block=(32, 1, 1), grid=(len(locations)//32+1, 1, 1))

            cuda.memcpy_dtoh(support, gpuSupport)
            cuda.memcpy_dtoh(period, gpuPeriod)

            # free
            gpuSupport.free()
            gpuPeriod.free()
            gpuNewKeys.free()
            gpuLocations.free()

            keys = newKeys
            newKeys = []

            #counter = 0
            #top = 5
            for i in range(len(locations)-1):
                # print(support[i], period[i])
                # if i == 0:
                #     key = keys[locations[i]:locations[i+1]]
                #     nkey = sorted([index2id[key[i]] for i in range(len(key))])
                #     print(key, nkey, support[i], period[i])
                if support[i] >= self.minSup and period[i] <= self.maxPeriod:
                    key = keys[locations[i]:locations[i+1]]
                    
                    nkey = list([index2id[key[i]] for i in range(len(key))])
                    if tuple(nkey) not in self.Patterns:
                        self.Patterns[tuple(nkey)] = [support[i], period[i]]
                        newKeys.append(list(key))
                        # if counter < top:
                        #     print(nkey, support[i], period[i])
                        #     counter += 1


            keys = newKeys
            if len(keys) > 0:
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
        """Return the periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern) to the list ``[support, periodicity]`` of the pattern (list of int; numpy.uint64 for patterns of two or more items).
        """
        return self.Patterns
    
    def getPatternsAsDataFrame(self):
        """Return the periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the items joined by a space) and ``Support``, ``Periodicity``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Periodicity`` (int) -- largest period of the pattern
        """
        data = [[" ".join(str(item) for item in pattern), values[0], values[1]]
                for pattern, values in self.Patterns.items()]
        return pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity'])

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
        with open(outFile, 'w') as writer:
            for pattern, values in self.Patterns.items():
                items = "\t".join(str(item) for item in pattern)
                writer.write("%s:%s:%s\n" % (items, values[0], values[1]))

    def savePatterns(self, fileName):
        """Write the patterns to a text file, one line per pattern: the key tuple, the support and the
        periodicity, separated by tabs.

        Parameters
        ----------
        fileName : str
            Name of the output file.
        """
        with open(fileName, "w") as f:
            for key in self.Patterns:
                f.write(str(key) + "\t" + str(self.Patterns[key][0]) + "\t" + str(self.Patterns[key][1]) + "\n")


if __name__ == "__main__":
    # filePath = "temporal_T10I4D100K.csv"
    # sep = "\t"
    # support = 50
    # maxPeriod = 25000
    # obj = gPFMinerBit(filePath, support, maxPeriod, sep)
    # obj.mine()
    # print("Time: ", obj.getRuntime())
    # print("Patterns: ", len(obj.getPatterns()))
    # print("GPU MEM: ", obj.getGPUMemory())
    # print("Mem RSS: ", obj.getMemoryRSS())
    # print("Mem USS: ", obj.getMemoryUSS())
    if len(sys.argv) != 6:
        print("Usage: python3 gPFMinerBit.py <input file> <min support> <max period> <separator> <output file>")
        sys.exit(1)
    filePath_ = sys.argv[1]
    # the thresholds are converted by mine(): a str without a decimal point is a count, with one a proportion
    support_ = sys.argv[2]
    maxPeriod_ = sys.argv[3]
    sep_ = sys.argv[4]
    output = sys.argv[5]
    obj = gPFMinerBit(filePath_, support_, maxPeriod_, sep_)
    obj.mine()
    obj.savePatterns(output)
    print("Time: ", obj.getRuntime())
    print("Patterns: ", len(obj.getPatterns()))
    print("GPU MEM: ", obj.getGPUMemory())
    print("Mem RSS: ", obj.getMemoryRSS())
    print("Mem USS: ", obj.getMemoryUSS())

