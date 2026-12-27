"""cudaAprioriGCT: frequent pattern mining in transactional databases on a CUDA GPU.

The algorithm is implemented by the class :class:`cudaAprioriGCT`.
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
# import abstract as _ab

import os
import time
import numpy as np
import pycuda.gpuarray as gpuarray
import psutil


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI._aprioriJoin import aprioriJoin as _aprioriJoin
from PAMI._parameterNames import renamedParameters as _renamedParameters, warnDeprecated as _warnDeprecated
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod


def _itemOrder(item):
    """Sort key of an item: integer items in numeric order, followed by the other items in string order."""
    try:
        return (0, int(item), str(item))
    except ValueError:
        return (1, 0, str(item))


class cudaAprioriGCT(CandidatePatternsMixin, _ab._frequentPatterns):
    r"""Frequent pattern mining with Apriori over a vertical bit matrix on a CUDA GPU (cudaAprioriGCT).

    cudaAprioriGCT discovers the complete set of frequent patterns in a transactional database by the level-wise
    search of Apriori [1]_. The database is stored on the GPU as a vertical matrix with one row per item and one
    16-bit cell per transaction, set to 1 if the transaction contains the item. The support of a candidate is the
    sum of the element-wise product of the rows of its items, computed with ``pycuda.gpuarray``. In contrast to
    :class:`cudaAprioriTID`, no tid-lists are kept: every support is recomputed from the item rows.

    Parameters
    ----------
    iFile : str or pandas.DataFrame
        Input transactional database: the name or URL of a text file with one transaction per line and the items
        separated by ``sep``, or a data frame with a column ``Transactions`` whose rows are lists of items.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float is a proportion of the number of
        transactions (multiplied by the number of transactions and not rounded). A str is read as a float if it
        contains a decimal point and as an int otherwise.
    *legacy
        Not used: earlier versions took an unused third argument, ``cudaAprioriGCT(filePath, minSup, iFile, sep)``.
        A call that passes three or four values by position still works, with the third value ignored and a
        :class:`DeprecationWarning`; the fourth is the separator.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("cudaAprioriGCT", ...)``,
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

       Deprecated parameter names: ``filePath`` (use ``iFile``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    cudaEclatGCT : The same matrix with prefix-based joins.
    cudaAprioriTID : GPU Apriori over tid-lists.
    cuAprioriBit : GPU Apriori over packed bit vectors.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    The vertical matrix of the database has one row per item and one 16-bit cell per transaction, equal to 1 if
    the transaction contains the item and 0 otherwise. The element-wise product of the rows of the items of a
    pattern :math:`X` is therefore the indicator vector of the transactions that contain :math:`X`, and
    :math:`sup(X)` is its sum. A candidate is a pattern whose support the algorithm computes and compares with
    minSup.

    The keys of :meth:`getPatterns` are strings of the items separated by a space, the integer items first in
    ascending numeric order and then the other items in ascending string order, and the values are the supports
    (int). The class requires an NVIDIA GPU with CUDA and the package ``pycuda`` (``pycuda.autoinit`` is imported
    with the module, so that the module cannot be imported without a GPU).

    The program was written by Tarun Sreepada under the supervision of Professor Rage Uday Kiran.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    How it works
    ------------
    cudaAprioriGCT performs the level-wise search of Apriori, but stores no tid-list: every pattern is represented
    by the rows of its items, and its support is recomputed from the vertical matrix on the GPU. The algorithm has
    the following steps.

    1. *Vertical matrix.* One pass over the database numbers the items in the order of their first occurrence and
       builds the vertical matrix, which is copied to the GPU with ``pycuda.gpuarray``.
    2. *Support of the items.* The support of every item is the sum of its row, summed in 32-bit integers. Every
       item is a candidate, and the frequent items, each with the index of its row, form the first level.
    3. *Candidate generation and counting.* The patterns of a level, each a tuple of its items in the
       order described in the Notes, are grouped by their first :math:`k - 1` items, and every pair of patterns
       of a group yields the candidate formed by the first pattern and the last item of the second (the join step
       of Apriori). A candidate is kept only if each of its subsets with :math:`k` items is a pattern of the level
       (the prune step). Both steps run on the host, in the function ``aprioriJoin`` of ``PAMI._aprioriJoin``.
       For every candidate, the rows of its items are multiplied element-wise on the GPU and the product is
       summed; the candidates are processed one after another, each with its own GPU operations.
    4. *Selection.* The candidates with support at least minSup form the next level, keyed by their items in the
       order described in the Notes.
    5. *Termination.* The search stops when a level is empty, and the frequent patterns are returned by
       :meth:`getPatterns`; :meth:`getGPUMemory` returns the size of the vertical matrix in bytes.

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

    *Invariant.* Every pattern of a level is frequent and is stored with the row indices of all its items, so that
    its support can be recomputed exactly from the matrix.

    *Running example* (the database of the Examples, minSup = 3; the numbers were obtained by
    executing the steps of this code on the CPU, since the example cannot be run without a GPU).
    The database is coded with integers as in the Examples (bread = 1, milk = 2, butter = 3, jam = 4). The rows are 1, 2, 3 and 4, with the supports 5, 4, 3 and 1,
    so that item 4 is removed. The first level gives (1, 2) with support 4, (1, 3) with support 3 and (2, 3) with
    support 2, which is infrequent. At the second level, (1, 2) and (1, 3) share the item 1, but their union
    (1, 2, 3) is pruned without being counted, since its subset (2, 3) is infrequent, so that the third level is
    empty. :meth:`getNumberOfCandidates` returns 7 (the four items and three unions), and five frequent patterns
    are found.

    References
    ----------
    .. [1] R. Agrawal, T. Imieliński and A. Swami, "Mining association rules between sets of items in large
       databases," in *Proc. ACM SIGMOD*, 1993, pp. 207-216. https://doi.org/10.1145/170035.170072

    Examples
    --------
    The running example is coded with integers (bread = 1, milk = 2, butter = 3, jam = 4):

    >>> _ = open("frequentIntegerExample.txt", "w").write(
    ...     "1\t2\n1\t3\t2\n1\t3\n1\t2\t4\n1\t3\t2\n")
    >>> from PAMI.frequentPattern.cuda.cudaAprioriGCT import cudaAprioriGCT  # doctest: +SKIP
    >>> miner = cudaAprioriGCT("frequentIntegerExample.txt", 3)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Frequent patterns were generated successfully using cudaAprioriGCT algorithm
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

       $ python -m PAMI.frequentPattern.cuda.cudaAprioriGCT inputFile outputFile minSup [sep]
    """

    __time = 0
    __memRSS = 0
    __memUSS = 0
    __GPU_MEM = 0
    _minSup = 0

    @_renamedParameters('filePath')
    def __init__(self, iFile, minSup, *legacy, sep='\t'):
        # Earlier versions were cudaAprioriGCT(filePath, minSup, iFile=None, sep='\t') and ignored their third
        # argument. A call that still passes it by position keeps working, with the value ignored as before and a
        # DeprecationWarning, so that cudaAprioriGCT(f, 3, ',') does not silently change its separator.
        if len(legacy) > 2:
            raise TypeError(f"cudaAprioriGCT() takes at most 4 positional arguments but {len(legacy) + 2} were given")
        if legacy:
            if len(legacy) == 2:
                sep = legacy[1]
            _warnDeprecated("cudaAprioriGCT: the third positional argument is not used and will be removed in a "
                            "future version; give the separator by keyword, as sep=...")
        self._finalPatterns = {}
        super().__init__(iFile, minSup, sep)
        self._iFile = iFile
        self._sep = sep
        self._minSup = minSup
        self._minSupInput = minSup
        self.__time = 0
        self.__memRSS = 0
        self.__memUSS = 0

    def __creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self.__Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'cudaAprioriGCT', 'transactional')
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                self.__Database = self._iFile['Transactions'].tolist()

            # print(self.Database)
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self.__Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line = line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            self.__Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def __convert(self, value):
        """

        To convert the type of user specified minSup value

        :param value: user specified minSup value

        :type value: int or float or str

        :return: converted type

        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (len(self.__Database) * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (len(self.__Database) * value)
            else:
                value = int(value)
        return value

    def _computeVerticalBitvectorData(self):
        """Build the vertical item-by-transaction matrix on the GPU and the map from row index to item."""
        # ---build item to idx mapping---#
        idx = 0
        item2idx = {}
        for transaction in self.__Database:
            for item in transaction:
                if not item in item2idx:
                    item2idx[item] = idx
                    idx += 1
        idx2item = {idx: str(item) for item, idx in item2idx.items()}
        # ---build vertical data---#
        vb_data = np.zeros((len(item2idx), len(self.__Database)), dtype=np.uint16)
        for trans_id, transaction in enumerate(self.__Database):
            for item in transaction:
                vb_data[item2idx[item], trans_id] = 1
        vb_data = gpuarray.to_gpu(vb_data.astype(np.uint16))
        return vb_data, idx2item

    compute_vertical_bitvector_data = _deprecatedMethod('_computeVerticalBitvectorData', 'compute_vertical_bitvector_data')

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
        return self._finalPatterns

    def getNumberOfPatterns(self):
        """Return the number of frequent patterns found by the last call of :meth:`mine`."""
        return len(self._finalPatterns)

    get_numberOfPatterns = _deprecatedMethod('getNumberOfPatterns', 'get_numberOfPatterns')

    def getPatternsAsDataFrame(self):
        """Return the frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern separated by spaces) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a, b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataFrame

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
        self._oFile = outFile
        with open(self._oFile, 'w+') as writer:
            for x, y in self._finalPatterns.items():
                if type(x) == tuple:
                    pattern = ""
                    for item in x:
                        pattern = pattern + str(item) + " "
                    s1 = pattern + ":" + str(y)
                else:
                    s1 = str(x) + ":" + str(y)
                writer.write("%s \n" % s1)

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
        startTime = time.time()
        basePattern = {}
        final = {}

        self.__creatingItemSets()
        self._minSup = self.__convert(self._minSupInput)
        vb_data, idx2item = self._computeVerticalBitvectorData()

        self._recordCandidates((idx2item[j],) for j in range(len(vb_data)))
        for i in range(len(vb_data)):
            support = int(gpuarray.sum(vb_data[i], dtype=np.uint32).get())
            if support >= self._minSup:
                basePattern[(idx2item[i],)] = [i]
                final[idx2item[i]] = support

        while len(basePattern) > 0:
            temp = {}
            keysList = list(basePattern.keys())
            valuesList = list(basePattern.values())
            # join the patterns that share all items but the last, and prune the unions with an
            # infrequent subset (the candidate generation of Apriori)
            for i, j, union in _aprioriJoin(keysList, key=_itemOrder):
                values = sorted(set(valuesList[i]) | set(valuesList[j]))
                totalArray = vb_data[values[0]]
                for k in range(1, len(values)):
                    totalArray = totalArray.__mul__(vb_data[values[k]])
                self._recordCandidate(union)
                support = int(gpuarray.sum(totalArray, dtype=np.uint32).get())
                if support >= self._minSup:
                    temp[union] = values
                    final[" ".join(union)] = support
            basePattern = temp

        self.__time = time.time() - startTime
        self.__memRSS = psutil.Process(os.getpid()).memory_info().rss
        self.__memUSS = psutil.Process(os.getpid()).memory_full_info().uss
        self._finalPatterns = final
        self.__GPU_MEM = vb_data.nbytes
        print("Frequent patterns were generated successfully using cudaAprioriGCT algorithm ")

    def printResults(self):
        """Print the number of frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("GPU MEM: ", self.getGPUMemory())
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = cudaAprioriGCT(_ab._sys.argv[1], _ab._sys.argv[3], sep=_ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = cudaAprioriGCT(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("GPU MEM: ", _ap.getGPUMemory())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.frequentPattern.cuda.cudaAprioriGCT inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)

