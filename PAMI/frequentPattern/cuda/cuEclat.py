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

    The search proceeds level by level over all equivalence classes at once (not depth-first). A pattern is
    extended only if it is frequent. The order of the items is the iteration order of the Python sets that hold
    the transactions, so that the order of the items in a key of :meth:`getPatterns` can differ between runs;
    the example therefore sorts the items of each pattern.

    The class requires an NVIDIA GPU with CUDA and the packages ``cupy`` and ``pycuda``: the module
    ``PAMI.frequentPattern.cuda.abstract`` imports both, and the class selects GPU 0 when it is defined, so
    that the module cannot be imported without a GPU.

    The program was written by Tarun Sreepada under the supervision of Professor Rage Uday Kiran.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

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
    >>> def items(pattern):
    ...     return tuple(sorted(pattern))
    >>> for pattern, support in sorted((items(p), s) for p, s in miner.getPatterns().items()):  # doctest: +SKIP
    ...     print(pattern, support)
    ('bread',) 5
    ('bread', 'butter') 3
    ('bread', 'milk') 4
    ('butter',) 3
    ('milk',) 4

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to ``outputFile``;
    the optional ``sep`` is the separator of the items. The program calls :meth:`mine` twice.

    .. code-block:: console

       $ python -m PAMI.frequentPattern.cuda.cuEclat inputFile outputFile minSup [sep]
    """

    _ab._cp.cuda.Device(0).use()



    _minSup = float()
    _startTime = float()
    _endTime = float()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _Database = []

    _batchedIntersectKernel = _makeBatchedIntersectKernel()

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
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
        for k,v in ArraysAndItems.items():
            ArraysAndItems[k] = _ab._cp.array(v, dtype=_ab._np.uint32)
            if len(v) >= self._minSup:
                self._finalPatterns[k] = len(v)
                newArraysAndItems[k] = ArraysAndItems[k]

        return newArraysAndItems

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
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
        self._startTime = _ab._time.time()
        self._creatingItemSets()
        self._minSup = self._convert(self._minSup)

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
            Columns ``Patterns`` (the items of the pattern joined by ``sep``) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern

        .. warning::
            The code calls ``str.replace`` on every key, but all keys are tuples, so that the call
            raises AttributeError after every run that finds a frequent item.
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b])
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

        .. warning::
            For a text format (csv, tsv, txt) the code calls ``str.strip`` on every key, which raises
            AttributeError for the tuple keys; the other formats go through :meth:`getPatternsAsDataFrame` and
            fail in the same way.
        """
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), outFile, fileFormat)
            return
        self._oFile = outFile
        writer = open(self._oFile, 'w+')
        for x, y in self._finalPatterns.items():
            s1 = x.strip() + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern, in an order that depends on the run) to the support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in s:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = cuEclat(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = cuEclat(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in s:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")




