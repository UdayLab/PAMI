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


class cuGPFMiner(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    r"""Periodic-frequent pattern mining on a GPU with cuGPFMiner (CuPy).

    cuGPFMiner [1]_ discovers the periodic-frequent patterns of a temporal database with an ECLAT-style level-wise
    search whose supports and periodicities are computed on an NVIDIA GPU with CuPy. The timestamps of every
    periodic-frequent item are stored as a bit vector of 32-bit words, and a CUDA kernel computes the support and
    the periodicity of all candidates of a level in parallel from the bitwise AND of their vectors.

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

    Bit :math:`31 - t \bmod 32` of word :math:`\lfloor t / 32 \rfloor` of the vector of an item is set if the item
    occurs at timestamp :math:`t`. The class needs an NVIDIA GPU and CuPy (``cupy``); its module cannot be imported
    without it. The example below was not run on a GPU; it shows the calls only. By the definition, the result on the
    running example with minSup = 3 and maxPer = 2 is {bread} (support 5, periodicity 2), {milk} (4, 2) and {bread,
    milk} (4, 2).

    The program was written by Tarun Sreepada under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    cuGPFMiner enumerates the candidates level by level, as PF-ECLAT does, and evaluates all candidates of a level
    in one kernel launch, one CUDA thread per candidate. The algorithm has the following steps.

    1. *Items.* One scan collects the timestamps of every item; every item is a candidate. The items with
       support at least minSup and periodicity at most maxPer, in the order of their first occurrence, are
       output, numbered and stored on the GPU as bit vectors of :math:`\lfloor ts_{fin} / 32 \rfloor + 1` words
       of 32 bits.
    2. *Join of a level.* Two patterns of a level whose items agree except for the last are joined into a
       candidate of the next length; the candidates are copied to the GPU as an array of item numbers.
    3. *Support and periodicity on the GPU.* The thread of a candidate forms, word by word, the bitwise AND of
       the vectors of all its items, and scans the bits in increasing order of time from timestamp 0 to
       :math:`ts_{fin}`, counting the set bits and the largest gap between them. The scan stops as soon as the
       current gap exceeds maxPer, since the periodicity can then only exceed maxPer.
    4. *Next level.* The candidates with support at least minSup and periodicity at most maxPer are output and
       form the next level; by the anti-monotonicity of support and periodicity, no superset of a rejected
       candidate is periodic-frequent, so that it is not joined again. The search stops when a level produces
       no candidate.

    Since a bit stands for a timestamp, two transactions with the same timestamp count once in the support of
    a candidate of length two or more, whereas the support of an item counts its transactions; the result
    agrees with PF-ECLAT on databases with distinct timestamps.

    *Running example* (the database of the Examples, minSup = 3, maxPer = 2). Bread (support 5, periodicity 2)
    and milk (4, 2) receive the numbers 0 and 1 and the vectors with the bits {1, 2, 3, 4, 6} and {1, 2, 4, 6};
    butter fails maxPer and jam fails minSup. The only candidate of the second level is (bread, milk), whose AND
    has the bits {1, 2, 4, 6}, so that its support is 4 and its periodicity 2; the third level is empty.
    :meth:`getNumberOfCandidates` returns 5. The trace was derived from the code, which was not run, since no
    GPU is available in the test environment.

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
    _tidSet = set()
    _finalPatterns = {}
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
        uint32_t maxPeriod, uint32_t maxTimeStamp
        )
    {
        uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
        if (tid >= numberOfKeys) return;

        uint32_t intersection = 0;

        uint32_t supportCount = 0;
        uint32_t periodCount = 0;
        uint32_t traversed = 0;
        uint32_t bitRepr[32];
        // bit 0 of the first word stands for timestamp 0, so that the first period is counted from ts_ini = 0
        uint32_t bitRepIndex = 0;


        for (uint32_t i = 0; i < arraySize; i++)
        {
            intersection = 0xFFFFFFFF;
            for (uint32_t j = tid * keySize; j < (tid + 1) * keySize; j++)
            { 
                intersection = intersection & bitValues[candidates[j] * arraySize + i];
            }

            // reset bitRepr
            for (uint32_t j = 0; j < 32; j++)
            {
                bitRepr[j] = 0;
            }

            // convert intersection to bitRepr
            bitRepIndex = 31;
            while (intersection > 0)
            {
                bitRepr[bitRepIndex] = intersection % 2;
                intersection = intersection / 2;
                bitRepIndex--;   
            }

            for (uint32_t j = 0; j < 32; j++)
            {
                if (traversed > 0) periodCount++;
                traversed++;
                if (periodCount > maxPeriod)
                {
                    period[tid] = periodCount;
                    support[tid] = supportCount;
                    return;
                }
                if (bitRepr[j] == 1)
                {
                    supportCount++;
                    if (periodCount > period[tid]) period[tid] = periodCount;
                    periodCount = 0;
                }
                if (traversed == maxTimeStamp + 1)
                {
                    support[tid] = supportCount;
                    if (periodCount > period[tid]) period[tid] = periodCount;
                    return;
                }
            }
        }

    }
    
    ''', 'supportAndPeriod')

    def __init__(self, iFile, minSup, maxPer, sep='\t'):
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
                except IOError:
                    print("File Not Found")
                    quit()

        ArraysAndItems = {}

        maxTID = 0
        for i in range(len(Database)):
            tid = int(Database[i][0])
            for j in Database[i][1:]:
                j = tuple([j])
                if j not in ArraysAndItems:
                    ArraysAndItems[j] = [tid]
                else:
                    ArraysAndItems[j].append(tid)
                maxTID = max(maxTID, tid)
        
        self._maxTS = maxTID
        # minSup is a count or a proportion of the number of transactions; maxPer is in timestamp units, so that a
        # proportion is one of the largest timestamp
        self._minSup = self._convert(self._minSupInput, len(Database))
        self._maxPer = self._convert(self._maxPerInput, maxTID)
        newArraysAndItems = {}
        # bit t stands for timestamp t, so that timestamp maxTID needs the word maxTID // 32 also when it is a
        # multiple of 32
        arraySize = maxTID // 32 + 1
        self.arraySize = arraySize

        self._rename = {}
        number = 0


        self._recordCandidates(ArraysAndItems)
        for k,v in ArraysAndItems.items():
            if len(v) >= self._minSup:
                nv = v.copy()
                nv.append(maxTID)
                nv.append(0)
                nv = _ab._cp.array(nv, dtype=_ab._np.uint32)
                nv = _ab._cp.sort(nv)
                differences = _ab._cp.diff(nv)
                maxDiff = int(_ab._cp.max(differences))
                if maxDiff <= self._maxPer:
                    # print(k, len(v), v, nv, differences, maxDiff)
                    self._finalPatterns["\t".join(k)] = [len(v), maxDiff]
                    # newArraysAndItems[k] = _ab._np.array(v, dtype=_ab._np.uint32)
                    bitRep = _ab._np.zeros(arraySize, dtype=_ab._np.uint32)
                    for i in range(len(v)):
                        bitRep[v[i] // 32] |= 1 << 31 - (v[i] % 32)
                    # print(k,v, end = " ")
                    # for i in range(len(bitRep)):
                    #     print(_ab._np.binary_repr(bitRep[i], width=32), end = " ")
                    # print()
                    newArraysAndItems[tuple([number])] = bitRep
                    self._rename[number] = str(k[0])
                    number += 1

        return newArraysAndItems

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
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
                newKeys = []
                for i in range(len(candidates)):
                    for j in range(i + 1, len(candidates)):
                        if candidates[i][:-1] == candidates[j][:-1] and candidates[i][-1] != candidates[j][-1]:
                            newKeys.append(candidates[i] + candidates[j][-1:])
                        else:
                            break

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
                                          _ab._np.uint32(int(self._maxPer)), _ab._np.uint32(self._maxTS)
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
    Mine = mine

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
