"""gdscuGPPMiner: partial periodic pattern mining on a GPU from bit vectors in a parquet file.

The algorithm is implemented by the class :class:`gdscuGPPMiner`.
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
import cupy as cp
import cudf
from deprecated import deprecated

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class gdscuGPPMiner(CandidatePatternsMixin, _ab._partialPeriodicPatterns):
    r"""Partial periodic pattern mining on a GPU from bit vectors stored in a parquet file.

    gdscuGPPMiner discovers the partial periodic patterns [1]_ of a temporal database that is already stored as bit
    vectors, with the CUDA kernel of :class:`cuGPPMiner`. The vectors are read with cuDF straight into GPU memory
    (GPUDirect Storage), so that the database is never parsed on the CPU.

    Parameters
    ----------
    iFile : str or os.PathLike
        Parquet file read with ``cudf.read_parquet``: one row per item, whose columns are the 32-bit words of the
        bit vector of the item's timestamps. The items are identified by their row numbers.
    periodicSupport : int
        Minimum periodic support (minPS), a count. A float fails, because the size of the database is not known when
        it is converted.
    period : int
        Maximum inter-arrival time (period), in the unit of the timestamps.
    sep : str, default='\t'
        Not used for reading; the keys of :meth:`getPatterns` are the row numbers joined by a tab.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    cuGPPMiner : The same kernel on a text database.
    PPP_ECLAT : The same search on the CPU.

    Notes
    -----
    Let :math:`I` be a set of items and let a temporal database :math:`TDB` be a list of transactions
    :math:`(ts, Y)` with a timestamp :math:`ts` and :math:`Y \subseteq I`. Let :math:`TS^X = (ts_1, \ldots, ts_m)` be the
    ordered timestamps of the transactions that contain a pattern :math:`X`. The inter-arrival times of :math:`X` are
    :math:`iat_k = ts_{k+1} - ts_k` for :math:`1 \leq k < m`, and the periodic support of :math:`X` is
    :math:`PS(X) = |\{k : iat_k \leq period\}|`, the number of periodic occurrences. :math:`X` is a partial periodic
    pattern if :math:`PS(X) \geq minPS`. Unlike the periodicity of a periodic-frequent pattern, a long gap only costs one
    periodic occurrence instead of disqualifying the pattern, and the gaps before the first and after the last
    occurrence are not counted. The periodic support is anti-monotone, so that a pattern whose periodic support is below
    minPS is never extended.

    In the running example (timestamps 1, 2, 3, 4 and 6) with period = 2, bread has the inter-arrival times 1, 1, 1 and 2
    (:math:`PS = 4`), milk has 1, 2 and 2 (:math:`PS = 3`), butter has 1 and 3 (:math:`PS = 1`), and {bread, milk} has
    :math:`PS = 3`.

    The largest timestamp is taken as 32 times the number of columns. The class needs an NVIDIA GPU, CuPy and
    cuDF (``cupy``, ``cudf``); its module cannot be imported without them. :meth:`getPatternsAsDataFrame` raises
    TypeError, since it expects a list value. The example below was not run on a GPU; it shows the calls only.

    The program was written by Tarun Sreepada under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] R. U. Kiran, H. Shang, M. Toyoda and M. Kitsuregawa, "Discovering partial periodic itemsets in temporal
       databases," in *Proc. SSDBM*, 2017, article 30, pp. 1-6. https://doi.org/10.1145/3085504.3085535

    Examples
    --------
    >>> from PAMI.partialPeriodicPattern.cuda.gdscuGPPMiner import gdscuGPPMiner  # doctest: +SKIP
    >>> miner = gdscuGPPMiner("bitVectors.parquet", periodicSupport=2, period=2)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    >>> patterns = miner.getPatterns()  # doctest: +SKIP

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.partialPeriodicPattern.cuda.gdscuGPPMiner inputFile outputFile periodicSupport period [sep]
    """

    _startTime = float()
    _endTime = float()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _mapSupport = {}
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
        uint32_t maxPeriod, uint32_t maxTimeStamp
        )
    {
        uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
        if (tid >= numberOfKeys) return;

        uint32_t intersection = 0;

        uint32_t periodCount = 0;
        uint32_t traversed = 0;

        uint32_t bitRepr[32];
        uint32_t bitRepIndex = 31;

        int flag = 0;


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
                periodCount++;
                traversed++;
                if (bitRepr[j] == 1)
                {
                    if (flag == 0) {
                      flag++;
                    }
                    else{
                      if (periodCount <= maxPeriod) 
                      {
                        period[tid]++;
                      }
                    }
                    periodCount = 0;

                }
                if (traversed == maxTimeStamp + 1)
                {
                    return;
                }
            }
        }

    }

    ''', 'supportAndPeriod')

    def _convert(self, value):
        """
        To convert the given user specified value

        :param value: user specified value
        :return: converted value
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (self._dbSize * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (self._dbSize * value)
            else:
                value = int(value)
        return value

    def _creatingOneItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        df = cudf.read_parquet(self._iFile)

        data = df.to_cupy()
        data = cp.ravel(data)

        keys = cp.array([x for x in range(len(df.index))], dtype = cp.uint32)
        numberOfKeys = len(keys)
        period = cp.zeros(numberOfKeys, dtype = cp.uint32)
        arrSize = len(df.columns)
        self._maxTS = arrSize  * 32
        maxTS = self._maxTS

        self.arraySize = arrSize


        self.supportAndPeriod((numberOfKeys//32 + 1,), (32,),
                                    (
                                        data, arrSize,
                                        keys, numberOfKeys, 1,
                                        period,
                                        self._period, maxTS
                                    )
        )
        period = period.get()
        keys = keys.get()
        self._recordCandidates((int(key),) for key in keys)

        newKeys = []

        for i in range(len(keys)):
            if period[i] >= self._periodicSupport:
                newKeys.append(keys[i])
                self._finalPatterns[str(keys[i])] = period[i]

        # candidates = newKeys
        candidates = [list([x]) for x in newKeys]
    
        return candidates, data

    @deprecated("It is recommended to use mine() instead of mine() for mining process")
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

        self._period = self._convert(self._period)
        self._periodicSupport = self._convert(self._periodicSupport)
        self._finalPatterns = {}
        candidates, values = self._creatingOneItemSets()
        # candidates = list(ArraysAndItems.keys())
        # candidates = [list(i) for i in candidates]
        # values = list(ArraysAndItems.values())

        # values = _ab._cp.array(values)
        # print(values)

        # print(type(candidates[0]))

        while len(candidates) > 0:
            # print("Number of Candidates:", len(candidates))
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

            self._recordCandidates(tuple(int(key) for key in candidate) for candidate in newKeys)
            numberOfKeys = len(newKeys)
            keySize = len(newKeys[0])

            newKeys = _ab._cp.array(newKeys, dtype=_ab._cp.uint32)

            # newKeys = _ab._cp.flatten(newKeys)
            newKeys = _ab._cp.reshape(newKeys, (numberOfKeys * keySize,))

            period = _ab._cp.zeros(numberOfKeys, dtype=_ab._cp.uint32)

            self.supportAndPeriod((numberOfKeys // 32 + 1,), (32,),
                                  (
                                      values, self.arraySize,
                                      newKeys, numberOfKeys, keySize,
                                      period,
                                      self._period, self._maxTS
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
                    rename = [str(j) for j in newKeys[i]]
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
        print("Periodic-Frequent patterns were generated successfully using gPPMiner algorithm ")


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
        """Return the patterns as a data frame.

        The method reads ``value[0]`` and ``value[1]`` from the int values of :meth:`getPatterns` and
        therefore raises TypeError as soon as a pattern has been found.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns``, ``Support`` and ``Periodicity`` (empty if no pattern was found).
        """

        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a, b[0], b[1]])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity'])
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
        writer = open(self._oFile, 'w+')
        for x, y in self._finalPatterns.items():
            # print(x,y)
            # print(type(x), type(y))
            s1 = x.replace(' ', '\t') + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the partial periodic patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the row numbers of the items joined by a tab) to the periodic support of the pattern (numpy integer).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of partial periodic patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in s:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = gdscuGPPMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = gdscuGPPMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Periodic-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in s:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
