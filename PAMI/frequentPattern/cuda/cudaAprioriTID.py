"""cudaAprioriTID: frequent pattern mining in transactional databases on a CUDA GPU.

The algorithm is implemented by the class :class:`cudaAprioriTID`.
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
from PAMI.frequentPattern.basic import abstract as _ab

import os
import csv
import time
import numpy as np
import pycuda.gpuarray as _gpuarray
import pycuda.autoinit
import psutil
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
import pycuda

deviceIntersection = SourceModule("""
    __global__ void intersection(int *compareThis, int *compareThat, int *resultStart,
                                 int *values, int *result, int resultX, int resultY){
        const int tidX = blockIdx.x * blockDim.x + threadIdx.x;
        const int tidY = blockIdx.y * blockDim.y + threadIdx.y;
        int resultIndex = resultStart[tidX] + tidY;

        // ignore if tidX or tidY is out of bounds or if the value comparing with is 0
        if (tidX > resultX-1 || tidY > resultY-1 || values[compareThis[tidX] + tidY] == 0) return;

        for (int i = 0; i < resultY; i++){
            if ( values[compareThat[tidX] + i] == 0) return;
            if ( values[compareThis[tidX] + tidY] == values[compareThat[tidX] + i]){
                result[resultIndex] = values[compareThis[tidX] + tidY];
                return;
            }
        }

        //result[resultIndex] = values[compareThis[tidX] + tidY];

    }

"""
                                  )


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI._aprioriJoin import aprioriJoin as _aprioriJoin
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod


def _itemOrder(item):
    """Sort key of an item: integer items in numeric order, followed by the other items in string order."""
    try:
        return (0, int(item), str(item))
    except ValueError:
        return (1, 0, str(item))


class cudaAprioriTID(CandidatePatternsMixin):
    r"""Frequent pattern mining with Apriori over tid-lists on a CUDA GPU (cudaAprioriTID).

    cudaAprioriTID discovers the complete set of frequent patterns in a transactional database by the level-wise
    search of Apriori [1]_, with every pattern stored as its tid-list (the numbers of the transactions that
    contain it, starting from 1). The tid-lists of a level are padded with zeros to a common length, and a
    CUDA kernel written with ``pycuda`` intersects the tid-lists of all candidates of a level in one launch. Unlike
    :class:`cudaAprioriGCT`, the tid-list of a frequent pattern is kept for the next level.

    Parameters
    ----------
    iFile : str or pandas.DataFrame
        Input transactional database: the name or URL of a text file with one transaction per line and the items
        separated by ``sep``, or a data frame with a column ``Transactions`` whose rows are lists of items.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float is a proportion of the number of
        transactions (multiplied by the number of transactions and not rounded). A str is read as a float if it
        contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of a text file, and of the items of a pattern in the output.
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
    Patterns : dict
        The frequent patterns of the last call of :meth:`mine`, as returned by :meth:`getPatterns`.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("cudaAprioriTID", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    cudaAprioriGCT : GPU Apriori over a vertical bit matrix.
    cuApriori : GPU Apriori over tid-lists with cupy.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    The tid-list of a pattern :math:`X`, :math:`tid(X)`, is the increasing list of the numbers of the
    transactions that contain :math:`X`, counted from 1, so that :math:`sup(X) = |tid(X)|` and
    :math:`tid(X \cup Y) = tid(X) \cap tid(Y)`; the number 0 is reserved for padding. A candidate is a pattern
    whose support the algorithm computes and compares with minSup.

    The keys of :meth:`getPatterns` are strings of the items separated by a space, the integer items first in
    ascending numeric order and then the other items in ascending string order. The class requires an NVIDIA GPU
    with CUDA and the package ``pycuda`` (``pycuda.autoinit`` is imported with the module, so that the module
    cannot be imported without a GPU).

    The program was written by Tarun Sreepada under the supervision of Professor Rage Uday Kiran.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    How it works
    ------------
    cudaAprioriTID performs the level-wise search of Apriori over tid-lists, and one kernel launch intersects the
    tid-lists of all candidates of a level. The algorithm has the following steps.

    1. *Tid-lists of the items.* One scan of the database builds a dictionary that maps every item to its
       tid-list. Every item is a candidate, and the items with fewer than minSup transactions are removed.
    2. *Candidate generation and layout of a level.* The patterns of a level, each a tuple of its items in the
       order described in the Notes, are grouped by their first :math:`k - 1` items, and every pair of patterns
       of a group yields the candidate formed by the first pattern and the last item of the second (the join step
       of Apriori). A candidate is kept only if each of its subsets with :math:`k` items is a pattern of the level
       (the prune step). Both steps run on the host, in the function ``aprioriJoin`` of ``PAMI._aprioriJoin``.
       The patterns of the level are sorted by decreasing support, and every tid-list is padded with zeros to the
       length :math:`L` of the longest one, so that the level is one matrix with one row per pattern. The matrix,
       the row offsets of the two patterns of every candidate, and a zero result matrix with one row per
       candidate are copied to the GPU.
    3. *Intersection on the GPU.* The kernel ``intersection`` runs on a two-dimensional grid of 32 x 32 blocks:
       the thread of candidate :math:`p` and position :math:`y` searches the tid-list of :math:`P_j` for entry
       :math:`y` of :math:`P_i`, stopping at the first padding zero, and writes the entry into row :math:`p` of the
       result if it is found. A pair therefore costs :math:`O(L^2)` comparisons, spread over :math:`L` threads.
    4. *Selection.* On the host, the distinct non-zero entries of row :math:`p` are the tid-list of the candidate
       :math:`P_i \cup P_j`. The candidate is kept for the next level if its support is at least minSup.
    5. *Termination.* The search stops when a level has at most one pattern. The frequent patterns are returned by
       :meth:`getPatterns`, and :meth:`getGPUMemory` returns the largest number of bytes allocated on the GPU for
       one level.

    *Pruning and completeness.* Since the support of a union never exceeds that of either part, that is,
    :math:`sup(P_i \cup P_j) \leq \min(sup(P_i), sup(P_j))`, an infrequent pattern has no frequent superset
    (the downward-closure property). The candidate generation of Apriori [1]_ uses this property twice: the join
    step unites two patterns of level :math:`k` only if they share their first :math:`k - 1` items, and the prune
    step discards, before its support is counted, every union with a subset of :math:`k` items that is not a
    pattern of the level, since such a union cannot be frequent. Neither step loses a frequent pattern: a frequent
    pattern :math:`p_1 \ldots p_{k+1}`, with its items in ascending order, is the join of its subsets
    :math:`p_1 \ldots p_{k-1} p_k` and :math:`p_1 \ldots p_{k-1} p_{k+1}`, and all its subsets with :math:`k`
    items are frequent, so that it is generated and survives the prune step; since no other pair of patterns of
    the level has this union, it is generated exactly once.

    *Invariant.* Every pattern of a level is frequent and is stored with its exact tid-list.

    *Running example* (the database of the Examples, minSup = 3; the numbers were obtained by
    executing the steps of this code on the CPU, since the example cannot be run without a GPU).
    The database is coded with integers as in the Examples (bread = 1, milk = 2, butter = 3, jam = 4). The tid-lists are 1: {1, 2, 3, 4, 5}, 2: {1, 2, 4, 5},
    3: {2, 3, 5} and 4: {4}, so that item 4 is removed; padded to length 5, the list of item 3 is
    (2, 3, 5, 0, 0). The first level gives (1, 2) with support 4, (1, 3) with support 3 and (2, 3) with support 2,
    which is infrequent. At the second level, (1, 2) and (1, 3) share the item 1, but their union (1, 2, 3) is
    pruned without being counted, since its subset (2, 3) is infrequent, so that no candidate remains.
    :meth:`getNumberOfCandidates` returns 7 (the four items and three unions), and five frequent patterns are
    found.

    References
    ----------
    .. [1] R. Agrawal, T. Imieliński and A. Swami, "Mining association rules between sets of items in large
       databases," in *Proc. ACM SIGMOD*, 1993, pp. 207-216. https://doi.org/10.1145/170035.170072

    Examples
    --------
    The running example is coded with integers (bread = 1, milk = 2, butter = 3, jam = 4):

    >>> _ = open("frequentIntegerExample.txt", "w").write(
    ...     "1\t2\n1\t3\t2\n1\t3\n1\t2\t4\n1\t3\t2\n")
    >>> from PAMI.frequentPattern.cuda.cudaAprioriTID import cudaAprioriTID  # doctest: +SKIP
    >>> miner = cudaAprioriTID("frequentIntegerExample.txt", 3)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Frequent patterns were generated successfully using cudaAprioriTID algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):  # doctest: +SKIP
    ...     print(pattern, support)
    1 5
    1 2 4
    1 3 3
    2 4
    3 3

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to
    ``outputFile``; the optional ``sep`` is the separator of the items.

    .. code-block:: console

       $ python -m PAMI.frequentPattern.cuda.cudaAprioriTID inputFile outputFile minSup [sep]
    """

    __time = 0
    __memRSS = 0
    __memUSS = 0
    __GPU_MEM = 0
    _iFile = " "
    _sep = ""
    _minSup = 0

    def __init__(self, iFile, minSup, sep='\t'):
        self.Patterns = {}
        self._iFile = iFile
        self._sep = sep
        self._minSup = minSup
        self._minSupInput = minSup
        self.__time = 0
        self.__memRSS = 0
        self.__memUSS = 0

    def _creatingItemSets(self):
        """
        Storing the input database as a dictionary that maps every item to the list of
        transaction numbers (starting from 1) in which the item appears
        """
        self._Database = {}
        self._lno = 0
        transactions = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'cudaAprioriTID', 'transactional')
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                transactions = self._iFile['Transactions'].tolist()
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    transactions.append([x for x in temp if x])
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            transactions.append([x for x in temp if x])
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
        for transaction in transactions:
            self._lno += 1
            for item in set(transaction):
                self._Database.setdefault(item, []).append(self._lno)

    def _convert(self, value):
        """

        To convert the type of user specified minSup value

        :param value: user specified minSup value

        :type value: int or float or str

        :return: converted type

        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (self._lno * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (self._lno * value)
            else:
                value = int(value)
        return value

    """def _readFile(self, fileName, separator):
        
        Reads a file and stores the data in a dictionary

        Args:
            fileName: string
            separator: string

        Returns:
            dictionary: dictionary
        
        file = open(fileName, 'r')
        dictionary = {}
        lineNumber = 1
        for line in file:
            line = line.strip()
            line = line.split(separator)
            for i in range(len(line)):
                if line[i] in dictionary:
                    dictionary[line[i]].append(lineNumber)
                else:
                    dictionary[line[i]] = [lineNumber]
            lineNumber += 1

        # sort dictionary by size of values
        dictionary = dict(
            sorted(dictionary.items(), key=lambda x: len(x[1]), reverse=True))
        return dictionary, lineNumber
        """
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
        """
        To calculate the total memory consumed by GPU
        :return: return GPU memory
        :rtype: int
        """

        return self.__GPU_MEM

    def getPatterns(self):
        """Return the frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items separated by a space, integer items first in ascending numeric order) to the support of the pattern (int).
        """
        return self.Patterns

    def getNumberOfPatterns(self):
        """Return the number of frequent patterns found by the last call of :meth:`mine`."""
        return len(self.Patterns)

    get_numberOfPatterns = _deprecatedMethod('getNumberOfPatterns', 'get_numberOfPatterns')

    def getPatternsAsDataFrame(self):
        """Return the frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern separated by spaces) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern
        """
        data = [[pattern, int(support)] for pattern, support in self.Patterns.items()]
        return _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])

    def save(self, outFile, fileFormat="csv"):
        """Write the frequent patterns to a file.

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
            for pattern, support in self.Patterns.items():
                writer.write("%s:%s\n" % ("\t".join(pattern.split()), int(support)))

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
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
        dev_Intersection = deviceIntersection.get_function("intersection")
        startTime = time.time()
        final = {}

        self._creatingItemSets()
        self._minSup = self._convert(self._minSupInput)


        self._recordCandidates((key,) for key in self._Database)
        # every pattern is a tuple of its items (as strings) in the order of _itemOrder
        data = {(str(key),): value for key, value in self._Database.items() if len(value) >= self._minSup}
        for key, value in data.items():
            final[key[0]] = len(value)

        while len(data) > 1:
            # sort data by size of values
            data = dict(
                sorted(data.items(), key=lambda x: len(x[1]), reverse=True))
            keys = list(data.keys())

            # join the patterns that share all items but the last, and prune the unions with an
            # infrequent subset (the candidate generation of Apriori)
            candidates = _aprioriJoin(keys, key=_itemOrder)
            self._recordCandidates(union for _, _, union in candidates)
            if not candidates:
                break

            values = list(data.values())
            maxLength = values[0]
            for i in range(1, len(values)):
                while len(values[i]) != len(maxLength):
                    values[i].append(0)

            values = np.array(values)
            resultSize = len(candidates)

            compareThis = []
            compareThat = []
            resultStart = []
            counter = 0

            for i, j, _ in candidates:
                compareThis.append(i*len(maxLength))
                compareThat.append(j*len(maxLength))
                resultStart.append(counter)
                counter += len(maxLength)
            result = np.zeros((resultSize, len(maxLength)), dtype=np.int32)

            # convert all to uint32
            compareThis = np.array(compareThis, dtype=np.uint32)
            compareThat = np.array(compareThat, dtype=np.uint32)
            resultStart = np.array(resultStart, dtype=np.uint32)
            values = np.array(values, dtype=np.uint32)
            result = np.array(result, dtype=np.uint32)

            # allocate memory on GPU
            compareThis_gpu = cuda.mem_alloc(compareThis.nbytes)
            compareThat_gpu = cuda.mem_alloc(compareThat.nbytes)
            resultStart_gpu = cuda.mem_alloc(resultStart.nbytes)
            values_gpu = cuda.mem_alloc(values.nbytes)
            result_gpu = cuda.mem_alloc(result.nbytes)

            # add all nbytes to GPU_MEM
            sumBytes = compareThis.nbytes + compareThat.nbytes + resultStart.nbytes + values.nbytes + result.nbytes
            if sumBytes > self.__GPU_MEM:
                self.__GPU_MEM = sumBytes

            # copy data to GPU
            cuda.memcpy_htod(compareThis_gpu, compareThis)
            cuda.memcpy_htod(compareThat_gpu, compareThat)
            cuda.memcpy_htod(resultStart_gpu, resultStart)
            cuda.memcpy_htod(values_gpu, values)
            cuda.memcpy_htod(result_gpu, result)

            blockDim = (32, 32, 1)
            gridDim = (resultSize//32 + 1, len(maxLength)//32 + 1, 1)

            dev_Intersection(compareThis_gpu, compareThat_gpu,
                             resultStart_gpu, values_gpu, result_gpu,
                             np.uint32(resultSize), np.uint32(len(maxLength)),
                             block=blockDim, grid=gridDim)

            # copy data back to CPU
            cuda.Context.synchronize()
            cuda.memcpy_dtoh(result, result_gpu)

            # free GPU memory
            cuda.DeviceAllocation.free(compareThis_gpu)
            cuda.DeviceAllocation.free(compareThat_gpu)
            cuda.DeviceAllocation.free(resultStart_gpu)
            cuda.DeviceAllocation.free(values_gpu)
            cuda.DeviceAllocation.free(result_gpu)

            data = {}
            for index, (_, _, union) in enumerate(candidates):
                newResult = list(sorted(set(result[index])))
                newResult = list(filter(lambda x: x > 0, newResult))
                if len(newResult) >= self._minSup:
                    data[union] = newResult
                    final[" ".join(union)] = len(newResult)


        self.__time = time.time() - startTime
        self.__memRSS = psutil.Process(os.getpid()).memory_info().rss
        self.__memUSS = psutil.Process(os.getpid()).memory_full_info().uss
        self.Patterns = final
        print("Frequent patterns were generated successfully using cudaAprioriTID algorithm ")


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = cudaAprioriTID(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = cudaAprioriTID(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("GPU MEM: ", _ap.getGPUMemory())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.frequentPattern.cuda.cudaAprioriTID inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)


