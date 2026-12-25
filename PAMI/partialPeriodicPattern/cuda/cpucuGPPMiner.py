"""cpucuGPPMiner: partial periodic pattern mining on a GPU from bit vectors in a parquet file read on the CPU.

The algorithm is implemented by the class :class:`cpucuGPPMiner`.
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
import pandas as pd
from deprecated import deprecated

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class cpucuGPPMiner(CandidatePatternsMixin, _ab._partialPeriodicPatterns):
    r"""Partial periodic pattern mining on a GPU from bit vectors stored in a parquet file read on the CPU.

    cpucuGPPMiner discovers the partial periodic patterns [1]_ of a temporal database that is already stored as bit
    vectors, with the CUDA kernel of :class:`cuGPPMiner`. Unlike :class:`gdscuGPPMiner`, which reads the vectors
    with cuDF straight into GPU memory, it reads them with pandas on the CPU and then copies them to the GPU.

    Parameters
    ----------
    iFile : str or os.PathLike
        Parquet file read with ``pandas.read_parquet``: one row per item, whose columns are the 32-bit words of the
        bit vector of the item's timestamps. The items are identified by their row numbers.
    periodicSupport : int, float or str
        Minimum periodic support (minPS). An int is a count; a float, or a str with a decimal point, is multiplied
        by the number of transactions (the number of timestamps at which some item occurs), and a str without a
        decimal point is read as an int.
    period : int, float or str
        Maximum inter-arrival time (period), in the unit of the timestamps. An int is used as it is; a float, or a
        str with a decimal point, is multiplied by the largest timestamp (the last set bit), and a str without a
        decimal point is read as an int.
    sep : str, default='\t'
        Not used for reading; the keys of :meth:`getPatterns` are the row numbers joined by a tab.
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
    arraySize : int
        Number of 32-bit words of the bit vector of an item (the number of columns of the file), set by
        :meth:`mine`.
    supportAndPeriod : cupy.RawKernel
        The CUDA kernel that computes the periodic supports of the candidates of a level.
    timeout : float or None
        Time limit of one call of :meth:`mine`, in seconds; None means no limit.
    memoryLimitMB : float or None
        Limit of the resident memory of the process during :meth:`mine`, in mebibytes; None means no limit.
    keepCandidates : bool
        Whether :meth:`getCandidatePatterns` keeps the candidates tested by :meth:`mine` (see
        :meth:`getNumberOfCandidates`).

    See Also
    --------
    cuGPPMiner : The same kernel on a text database.
    gdscuGPPMiner : The same search, reading the vectors with cuDF.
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

    Bit :math:`31 - t \bmod 32` of word :math:`\lfloor t / 32 \rfloor` of the vector of an item is set if the item
    occurs at timestamp :math:`t`. The class needs an NVIDIA GPU and CuPy (``cupy``); its module cannot be
    imported without it. The example below was not run on a GPU; it shows the calls only.

    The program was written by Tarun Sreepada under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    cpucuGPPMiner is the level-wise search of :class:`cuGPPMiner` on a database that is already stored as bit
    vectors, one row of a parquet file per item. The algorithm has the following steps.

    1. *Reading.* The file is read with ``pandas.read_parquet`` on the CPU and copied to the GPU
       as an array of 32-bit words. The number of transactions, the number of bit positions set in the bitwise OR
       of all vectors, and the largest timestamp, the last such position, convert a proportional minPS or period.
    2. *Items.* Every row is a candidate. The CUDA kernel, called with candidates of one item, computes the
       periodic support of every row, and the rows that reach minPS are output (their keys are the row numbers) and
       form the first level.
    3. *Candidate generation.*
       The candidates of a level are kept in lexicographic order, and two of them that share all their items
       but the last are joined; the inner loop stops at the first candidate with another prefix.
    4. *Evaluation on the GPU.*
       One CUDA thread evaluates one candidate: it computes the bitwise AND of the vectors of its items word by
       word, scans the bits in ascending order of timestamp and, after the first set bit, adds one to the periodic
       support for every set bit whose distance to the previous set bit is at most ``period``. The candidates whose
       periodic support reaches minPS are output and form the next level.

    *Pruning.* Only partial periodic patterns are joined, so that a candidate below minPS is never extended. Since
    the periodic support is anti-monotone (removing timestamps either drops an end gap or merges two gaps, which
    never increases the number of gaps of at most ``period``), none of its supersets is partial periodic, and no
    partial periodic pattern is lost. Two candidates are joined only when they share their prefix, as in ECLAT;
    unlike Apriori, the other subsets of a candidate are not checked before its periodic support is computed. The
    search stops when a level produces no candidate, and :meth:`getPatterns` returns every pattern with its periodic
    support.

    Every timestamp is one bit of a vector, so that transactions that share a timestamp are merged into one
    occurrence, whereas :class:`PPP_ECLAT` counts the rows separately; on a database with distinct timestamps, as in
    the Examples, both give the same periodic supports.

    *Running example.* If the rows 0, 1, 2 and 3 of the file hold the bit vectors of bread (timestamps 1, 2, 3, 4
    and 6), milk (1, 2, 4, 6), butter (2, 3, 6) and jam (4) of the database of the Examples of :class:`cuGPPMiner`,
    then with periodicSupport = 2 and period = 2 the rows have the periodic supports 4, 3, 1 and 0, so rows 0 and 1
    form the first level. The candidate (0, 1) has the bits 1, 2, 4 and 6 and :math:`PS = 3`, and the search stops
    with the keys ``0``, ``1`` and the pair of 0 and 1; :meth:`getNumberOfCandidates` returns 5. A GPU is not
    available in the environment in which this documentation was written, so the example was not executed; these
    numbers follow from the definitions.

    References
    ----------
    .. [1] R. U. Kiran, H. Shang, M. Toyoda and M. Kitsuregawa, "Discovering partial periodic itemsets in temporal
       databases," in *Proc. SSDBM*, 2017, article 30, pp. 1-6. https://doi.org/10.1145/3085504.3085535

    Examples
    --------
    >>> from PAMI.partialPeriodicPattern.cuda.cpucuGPPMiner import cpucuGPPMiner  # doctest: +SKIP
    >>> miner = cpucuGPPMiner("bitVectors.parquet", periodicSupport=2, period=2)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    >>> patterns = miner.getPatterns()  # doctest: +SKIP

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.partialPeriodicPattern.cuda.cpucuGPPMiner inputFile outputFile periodicSupport period [sep]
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

    def __init__(self, iFile, periodicSupport, period, sep='\t'):
        super().__init__(iFile, periodicSupport, period, sep)
        # the thresholds as the user gave them; mine() converts them anew on every call
        self._periodicSupportInput = periodicSupport
        self._periodInput = period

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

    @staticmethod
    def _transactionsAndLargestTimestamp(words):
        """
        The number of transactions and the largest timestamp of a database given as bit vectors.

        :param words: 2-D array of uint32 words, one row per item; bit ``31 - t % 32`` of word ``t // 32`` is set if
            the item occurs at timestamp ``t``
        :return: the number of timestamps at which some item occurs, and the largest of them (0 if there is none)
        """
        union = _ab._np.bitwise_or.reduce(_ab._np.asarray(words, dtype=_ab._np.uint32).reshape(len(words), -1), axis=0)
        bits = _ab._np.unpackbits(union.astype('>u4').view(_ab._np.uint8))
        occupied = _ab._np.flatnonzero(bits)
        return len(occupied), (int(occupied[-1]) if len(occupied) else 0)

    def _creatingOneItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        df = pd.read_parquet(self._iFile)

        data = cp.array(df.to_numpy(), dtype=cp.uint32)
        # minPS is a count or a proportion of the number of transactions; period is in timestamp units, so that a
        # proportion is one of the largest timestamp
        numberOfTransactions, largestTimestamp = self._transactionsAndLargestTimestamp(cp.asnumpy(data))
        self._periodicSupport = self._convert(self._periodicSupportInput, numberOfTransactions)
        self._period = self._convert(self._periodInput, largestTimestamp)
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
                                        _ab._np.uint32(int(self._period)), _ab._np.uint32(maxTS)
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
                                      _ab._np.uint32(int(self._period)), _ab._np.uint32(self._maxTS)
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
        print("Partial periodic patterns were generated successfully using cpucuGPPMiner algorithm ")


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
            Maps each pattern (str, the row numbers of the items joined by a tab) to the periodic support of the pattern (numpy integer).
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
            _ap = cpucuGPPMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = cpucuGPPMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Partial Periodic Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in s:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.partialPeriodicPattern.cuda.cpucuGPPMiner inputFile outputFile periodicSupport period [sep]")
        _ab._sys.exit(1)
