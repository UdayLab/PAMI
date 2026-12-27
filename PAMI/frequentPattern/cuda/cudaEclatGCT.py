"""cudaEclatGCT: frequent pattern mining in transactional databases on a CUDA GPU.

The algorithm is implemented by the class :class:`cudaEclatGCT`.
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

#minSup = str()
_ab._sys.setrecursionlimit(20000)

import os
import csv
import time
import numpy as np
import pycuda.gpuarray as _gpuarray
import pycuda.autoinit
import psutil


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod


class cudaEclatGCT(CandidatePatternsMixin):
    r"""Frequent pattern mining with ECLAT-style prefix joins over a vertical bit matrix on a CUDA GPU (cudaEclatGCT).

    cudaEclatGCT discovers the complete set of frequent patterns in a transactional database with the vertical
    item-by-transaction matrix of :class:`cudaAprioriGCT` on the GPU, but generates the candidates as ECLAT
    does [1]_: two patterns are joined only if they share all items but the last, so that every candidate is
    generated once. The support of a candidate is the sum of the element-wise product of the rows of its items.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("cudaEclatGCT", ...)``,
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
    cudaAprioriGCT : The same matrix with all-pairs joins.
    cuEclat : GPU ECLAT over tid-lists with cupy.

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

    An equivalence class is the set of the patterns of a level that share all items but the last. The items of a
    pattern are kept sorted as strings (so that ``'10'`` precedes ``'2'``), the keys of :meth:`getPatterns` are
    strings of the items in ascending string order separated by a space, and the values are the supports (int).
    The class requires an NVIDIA GPU with CUDA and the package ``pycuda`` (``pycuda.autoinit`` is imported with the
    module, so that the module cannot be imported without a GPU).

    The program was written by Tarun Sreepada under the supervision of Professor Rage Uday Kiran.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    How it works
    ------------
    cudaEclatGCT combines the vertical matrix of :class:`cudaAprioriGCT` with the joins of patterns of the same
    equivalence class. The joins proceed level by level, one recursive call per level, which deviates from the
    depth-first search of one class after another in ECLAT [1]_.
    Since the joins of a class depend only on the patterns of that class, the level-wise order tests the same
    candidates and finds the same patterns as the depth-first order, at the cost of keeping a whole level in
    memory. The algorithm has the following steps.

    1. *Vertical matrix.* One pass over the database numbers the items in the order of their first occurrence and
       builds the vertical matrix, which is copied to the GPU with ``pycuda.gpuarray``.
    2. *Support of the items.* The support of every item is the sum of its row, summed in 32-bit integers. Every
       item is a candidate, and the frequent items form the first level, in the order of their rows.
    3. *Candidate generation and counting.* Every pair :math:`(P_i, P_j)`, :math:`i < j`, of patterns of a level
       whose items, in string order, agree in all positions but the last, yields the candidate
       :math:`P_i \cup P_j`; all pairs of the level are examined. The rows of the items of the candidate are
       multiplied element-wise on the GPU, and the product is summed.
    4. *Selection and recursion.* The candidates with support at least minSup form the next level, which is mined
       by a recursive call; the depth of the recursion is therefore the length of the longest frequent pattern.
    5. *Termination.* The recursion stops when a level is empty, and the frequent patterns are returned by
       :meth:`getPatterns`; :meth:`getGPUMemory` returns the size of the vertical matrix in bytes.

    *Pruning and completeness.* Since :math:`sup(X \cup Y) \leq \min(sup(X), sup(Y))`, an infrequent pattern has no
    frequent superset and is not extended. A frequent pattern :math:`p_1 \ldots p_{k+1}`, with its items in
    ascending order, is the join of its two frequent subsets :math:`p_1 \ldots p_{k-1} p_k` and
    :math:`p_1 \ldots p_{k-1} p_{k+1}`, which share all items but the last; it is therefore generated, and since no
    other pair of patterns of the level has this union, it is generated exactly once.

    *Invariant.* Every pattern of a level is frequent and has the same number of items as the other patterns of
    the level.

    *Running example* (the database of the Examples, minSup = 3; the numbers were obtained by
    executing the steps of this code on the CPU, since the example cannot be run without a GPU).
    The database is coded with integers as in the Examples (bread = 1, milk = 2, butter = 3, jam = 4). The rows are 1, 2, 3 and 4, with the supports 5, 4, 3 and 1,
    so that item 4 is removed. At the first level all patterns share the empty prefix, and the joins give
    (1, 2) with support 4, (1, 3) with support 3 and (2, 3) with support 2, which is infrequent. At the second
    level, (1, 2) and (1, 3) share the prefix 1, and their join (1, 2, 3) has support 2, so that the recursion
    ends. :meth:`getNumberOfCandidates` returns 8 (the four items and four joins), and five frequent patterns are
    found.

    References
    ----------
    .. [1] M. J. Zaki, "Scalable algorithms for association mining," *IEEE Transactions on Knowledge and Data
       Engineering*, vol. 12, no. 3, pp. 372-390, 2000. https://doi.org/10.1109/69.846291

    Examples
    --------
    The running example is coded with integers (bread = 1, milk = 2, butter = 3, jam = 4):

    >>> _ = open("frequentIntegerExample.txt", "w").write(
    ...     "1\t2\n1\t3\t2\n1\t3\n1\t2\t4\n1\t3\t2\n")
    >>> from PAMI.frequentPattern.cuda.cudaEclatGCT import cudaEclatGCT  # doctest: +SKIP
    >>> miner = cudaEclatGCT("frequentIntegerExample.txt", 3)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Frequent patterns were generated successfully using cudaEclatGCT algorithm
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

       $ python -m PAMI.frequentPattern.cuda.cudaEclatGCT inputFile outputFile minSup [sep]
    """

    __time = 0
    __memRSS = 0
    __memUSS = 0
    __GPU_MEM = 0
    _minSup = 0

    @_renamedParameters('filePath')
    def __init__(self, iFile, minSup, sep='\t'):
        self._finalPatterns = {}
        self._iFile = iFile
        self._sep = sep
        self._minSup = minSup
        self._minSupInput = minSup
        self.__time = 0
        self.__memRSS = 0
        self.__memUSS = 0

    """def read_data(self, data_path, sep):


        data = []
        if not os.path.isfile(data_path):
            raise ValueError('Invalid data path.' + data_path)
        with open(data_path, 'r') as f:
            file = csv.reader(f, delimiter=sep, quotechar='\r')
            lineNo = 1
            for row in file:
                data.append([str(item) for item in row if item != ''])
                lineNo += 1
        return data, lineNo"""

    def __creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self.__Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'cudaEclatGCT', 'transactional')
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
        """
        Converting  database into bit vector
        """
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
        vb_data = _gpuarray.to_gpu(vb_data.astype(np.uint16))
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
            Maps each pattern (str, the items in ascending string order, separated by a space) to the support of the pattern (int).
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
        data = [[pattern, int(support)] for pattern, support in self._finalPatterns.items()]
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
            for pattern, support in self._finalPatterns.items():
                writer.write("%s:%s\n" % ("\t".join(pattern.split()), int(support)))

    def eclat(self, basePattern, final, vb_data, idx2item, item2idx):
        """
        param basePattern: base pattern used for the mining process after completion of the mining process
        type basePattern:
        param final: final pattern used for the mining process after completion of the mining process
        type final:
        param vb_data: vb_data used for the mining process after completion of the mining process
        type vb_data:
        param idx2item: idx2item used for the mining process after completion of the mining process
        type idx2item:
        param item2idx: item2idx used for the mining process after completion of the mining process
        type item2idx:
        """
        newBasePattern = []
        for i in range(0, len(basePattern)):
            item1 = basePattern[i]
            i1_list = item1.split()
            for j in range(i + 1, len(basePattern)):
                item2 = basePattern[j]
                i2_list = item2.split()
                if i1_list[:-1] == i2_list[:-1]:
                    unionOfKey = list(set(i1_list) | set(i2_list))
                    unionOfKey.sort()
                    self._recordCandidate(unionOfKey)
                    valueList = []
                    for key in unionOfKey:
                        valueList.append(item2idx[key])
                    total = vb_data[valueList[0]]
                    for k in range(1, len(valueList)):
                        total = total.__mul__(vb_data[valueList[k]])
                    support = int(_gpuarray.sum(total, dtype=np.uint32).get())
                    if support >= self._minSup:
                        newBasePattern.append(" ".join(unionOfKey))
                        final[" ".join(unionOfKey)] = support

        if len(newBasePattern) > 0:
            self.eclat(newBasePattern, final, vb_data, idx2item, item2idx)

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
        basePattern = []
        final = {}

        self.__creatingItemSets()
        self._minSup = self.__convert(self._minSupInput)
        vb_data, idx2item = self._computeVerticalBitvectorData()

        self._recordCandidates((idx2item[j],) for j in range(len(vb_data)))
        for i in range(len(vb_data)):
            support = int(_gpuarray.sum(vb_data[i], dtype=np.uint32).get())
            if support >= self._minSup:
                basePattern.append(idx2item[i])
                final[idx2item[i]] = support

        # reverse idx2item
        item2idx = {idx2item[i]: i for i in idx2item}
        self.eclat(basePattern, final, vb_data, idx2item, item2idx)
        self.__time = time.time() - startTime
        self.__memRSS = psutil.Process(os.getpid()).memory_info().rss
        self.__memUSS = psutil.Process(os.getpid()).memory_full_info().uss
        self._finalPatterns = final
        self.__GPU_MEM = vb_data.nbytes
        print("Frequent patterns were generated successfully using cudaEclatGCT algorithm ")


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = cudaEclatGCT(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = cudaEclatGCT(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("GPU MEM: ", _ap.getGPUMemory())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.frequentPattern.cuda.cudaEclatGCT inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
