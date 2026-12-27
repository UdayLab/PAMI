"""GPUEFIM: high utility pattern mining in transactional utility databases on a GPU.

The algorithm is implemented by the class :class:`GPUEFIM`.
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
import time
import mmap
import psutil
import cupy as cp
import numpy as np
from deprecated import deprecated

searchGPU = cp.RawKernel(r'''

#define uint32_t unsigned int

extern "C" __global__
void searchGPU(uint32_t *items, uint32_t *utils, uint32_t *indexesStart, uint32_t *indexesEnd, uint32_t numTransactions,
                uint32_t *candidates, uint32_t candidateSize, uint32_t numCandidates,
                uint32_t *candidateCost, uint32_t *candidateLocalUtil, uint32_t *candidateSubtreeUtil,
                uint32_t *secondaryReference, uint32_t *secondaries, uint32_t numSecondaries)
{

    uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= numTransactions) return;
    uint32_t *cands = new uint32_t[candidateSize];

    uint32_t start = indexesStart[tid];
    uint32_t end = indexesEnd[tid];

    for (uint32_t i = 0; i < numCandidates; i++) {
        for (uint32_t j = 0; j < candidateSize; j++) {
            cands[j] = candidates[i * candidateSize + j];
        }

        uint32_t found = 0;
        uint32_t foundCost = 0;
        uint32_t foundLoc = 0;

        for (uint32_t j = start; j < end; j++)
        {
            if (found < candidateSize && items[j] == cands[found])
            {
                found++;
                foundCost += utils[j];
                foundLoc = j;
            }
        }

        if (found != candidateSize) continue;

        atomicAdd(&candidateCost[i], foundCost);

        for (uint32_t j = foundLoc + 1; j < end; j++)
        {
            if (secondaries[secondaryReference[i] * numSecondaries + items[j]])
            {
                foundCost += utils[j];
            }
        }

        uint32_t temp = 0;
        for (uint32_t j = foundLoc + 1; j < end; j++)
        {
            if (secondaries[secondaryReference[i] * numSecondaries + items[j]])
            {
                atomicAdd(&candidateLocalUtil[i * numSecondaries + items[j]], foundCost);
                atomicAdd(&candidateSubtreeUtil[i * numSecondaries + items[j]], foundCost - temp);
                temp += utils[j];
            }
        }
    }

    delete[] cands;

}

''', 'searchGPU')

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod


class GPUEFIM(CandidatePatternsMixin):

    r"""High utility pattern mining with EFIM on a CUDA GPU.

    GPUEFIM discovers the complete set of high utility itemsets (HUIs) in a transactional utility database with the
    local-utility and subtree-utility bounds of EFIM [1]_. The search is level-wise, as in efimParallel, but the
    projections of all candidates of a level are evaluated by one CUDA kernel, in which every thread scans one
    transaction.

    Parameters
    ----------
    iFile : str or os.PathLike
        Input utility database: the name of a file. Each line of a text file is one transaction of the form
        ``items:transactionUtility:utilities``, in which ``items`` and ``utilities`` are lists separated by ``sep``
        and ``transactionUtility`` is the sum of the utilities of the transaction, e.g. ``bread milk:5:3 2`` for
        ``sep=' '``. Files in the parquet, feather, json, jsonl and xlsx formats are converted to lines of this
        form, and the format is detected from the extension.
    minUtil : int or float
        Minimum utility (minUtil), compared with the sum of the utilities of a pattern; it is used as given, so that
        it must be a number.
    sep : str, default='\t'
        Separator of the items and of the utilities in a line of the input files.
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

    iFile : str or os.PathLike
        The input database given at construction.
    minUtil : int or float
        The minimum utility given at construction.
    sep : str
        Separator of the items and of the utilities in the input file.
    Patterns : dict
        The high utility patterns of the latest run, mapping a tuple of items to its utility (a ``numpy.uint32``);
        :meth:`getPatterns` returns this dictionary.
    rename : dict
        Map from the integer code of an item to its name, built by :meth:`mine`.
    items, utils, indexesStart, indexesEnd : cupy.ndarray
        The merged database on the GPU: the codes and the utilities of the items of all transactions, concatenated,
        and the first and one-past-last position of every transaction in them.
    numTransactions : int
        Number of merged transactions, which is the number of GPU threads of a kernel launch.
    secondaryLen : int
        Length of the 0/1 vector of secondary items of a candidate (the number of items plus one).
    start : float
        Time at which the latest run of :meth:`mine` started, in seconds since the epoch.
    runtime : float
        Wall-clock time of the latest run of :meth:`mine`, in seconds (see :meth:`getRuntime`).
    memoryRSS, memoryUSS : int
        Resident set size and unique set size of the process at the end of the latest run, in bytes.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with
       ``PAMI.constraints.check("PAMI.highUtilityPattern.parallel.GPUEFIM.GPUEFIM", ...)``, which raises
       :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named ``min...``
       or ``max...`` that is 0, negative, not a number or a ratio above 1 (:class:`PAMI.InvalidThresholdError`);
       every other threshold, such as ``k`` or ``numRegions``, and any other value outside these constraints can
       make the result empty or wrong without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
       - ``minUtil``: a number greater than 0 (a utility).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``inputFile`` (use ``iFile``) and ``outputFile`` of save() (use ``outFile``).
       They are still accepted, with a DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    EFIM : The sequential EFIM.
    efimParallel : Level-wise EFIM on CPU worker processes.

    Notes
    -----
    Let :math:`I` be a set of items and let a utility database :math:`UDB` be a list of transactions. Every
    transaction :math:`T \subseteq I` stores, for each item :math:`i \in T`, a positive utility :math:`u(i, T)`, such as
    the quantity of the item multiplied by its unit price. The utility of an itemset :math:`X \subseteq T` in :math:`T`
    is :math:`u(X, T) = \sum_{i \in X} u(i, T)`, and the utility of :math:`X` in the database is
    :math:`u(X) = \sum_{T \in UDB,\, X \subseteq T} u(X, T)`. The transaction utility of :math:`T` is
    :math:`tu(T) = \sum_{i \in T} u(i, T)`, and the transaction-weighted utility (TWU) of :math:`X` is
    :math:`TWU(X) = \sum_{T \in UDB,\, X \subseteq T} tu(T)`. An itemset :math:`X` is a high utility itemset (HUI) if
    :math:`u(X) \geq minUtil`, where minUtil is the user-specified minimum utility. Utility is neither monotone nor
    anti-monotone, so that a superset of a low-utility itemset may be a HUI. However,
    :math:`u(Y) \leq TWU(Y) \leq TWU(X)` for every :math:`Y \supseteq X`, which implies that no superset of an itemset
    whose TWU is below minUtil is a HUI (the transaction-weighted downward-closure property).

    The running example of the utility miners has five transactions over the items bread, milk, butter and jam,
    whose unit prices are 1, 2, 4 and 5:

    ===  ===================================  =====
    TID  items with their utilities           tu(T)
    ===  ===================================  =====
    1    bread (3), milk (2)                  5
    2    bread (1), butter (8), milk (4)      13
    3    bread (2), butter (4)                6
    4    bread (1), milk (2), jam (10)        13
    5    bread (2), butter (4), milk (6)      12
    ===  ===================================  =====

    For example, :math:`u(\{bread, milk\}) = 5 + 5 + 3 + 8 = 21` and
    :math:`TWU(\{bread, milk\}) = 5 + 13 + 13 + 12 = 43`. At minUtil = 20 the HUIs are {bread, milk} (21),
    {bread, butter} (21), {butter, milk} (22) and {bread, butter, milk} (25). No single item is a HUI, since the largest
    utility of an item is :math:`u(\{butter\}) = 16`, which shows that utility is not anti-monotone.

    How it works
    ------------
    GPUEFIM performs the level-wise search of efimParallel without building projected databases: every level scans the
    whole merged database on the GPU once, for all candidates of the level together. The module requires an NVIDIA GPU
    with CUDA and the package ``cupy``. The algorithm has the following steps.

    1. *TWU and renaming.* As in efimParallel, one scan of the file computes the TWU of every item, the items whose TWU
       is below minUtil are removed, the others receive the codes :math:`n, n - 1, \ldots, 1` in descending order of
       TWU, and the items of every transaction are sorted by ascending code (ascending TWU).
    2. *Merged database on the GPU.* Transactions with the same set of items are merged by summing their utilities,
       and the merged transactions are concatenated into two ``uint32`` arrays, the codes and the utilities of their
       items, with the start and end position of every transaction; these arrays are copied to the GPU once. The same
       pass computes the subtree utility :math:`su(\emptyset, z)` of every item; the items with
       :math:`su(\emptyset, z) \geq minUtil` are the primary items of the first level, and every item is secondary.
    3. *Candidates of a level.* Every itemset :math:`\alpha` of the current level carries its primary items and a 0/1
       vector of its secondary items; each candidate is :math:`\alpha \cup \{e\}` for a primary item :math:`e` of
       :math:`\alpha`, and it refers to the secondary vector of :math:`\alpha`.
    4. *Kernel.* One CUDA thread processes one merged transaction :math:`T` for all candidates. Since the candidate and
       the transaction are both sorted by code, one left-to-right scan decides whether :math:`T` contains the candidate
       :math:`\beta` and yields :math:`u(\beta, T)`, which is added atomically to :math:`u(\beta)`. For every secondary
       item :math:`z` of :math:`\alpha` after the last item of :math:`\beta` in :math:`T`, the thread then adds
       :math:`u(\beta, T)` plus the utilities of all such items to :math:`lu(\beta, z)`, and :math:`u(\beta, T)` plus
       the utilities of :math:`z` and of the items after it to :math:`su(\beta, z)`.
    5. *Pruning.* The host copies the results back: :math:`\beta` is a HUI if :math:`u(\beta) \geq minUtil`, its items
       with :math:`su(\beta, z) \geq minUtil` are its primary items and its items with :math:`lu(\beta, z) \geq minUtil`
       form its secondary vector. These are the bounds of EFIM, so that the pruning loses no HUI [1]_.
    6. *Termination.* Every :math:`\beta` with a primary item enters the next level, and the search stops when no
       candidate has one. The codes are decoded into tuples of item names, which :meth:`getPatterns` returns.

    *Implementation.* The utilities are accumulated in 32-bit unsigned integers, so that the utility of a pattern
    must stay below :math:`2^{32}`, and every thread allocates a buffer for one candidate on the device heap. The work
    of a level is proportional to the number of its candidates times the total length of the merged transactions,
    since no transaction is removed from the scans of deeper levels.

    *Running example* (the database of the Examples, minUtil = 20). The example was not executed here, since it needs
    a CUDA GPU; the values below are those of efimParallel on the same database, which are the same by construction,
    since both programs use the same renaming, merging and bounds. Jam is removed, the merged database has the three
    transactions (milk 4, bread 4), (butter 12, milk 10, bread 3) and (butter 4, bread 2), and the subtree utilities
    butter 31, milk 21 and bread 9 make butter and milk the primary items of the first level. The levels evaluate
    {butter} (16) and {milk} (14); then {butter, milk} (22), {butter, bread} (21) and {milk, bread} (21); and finally
    {butter, milk, bread} (25), so that six candidates are counted and four HUIs are found.

    References
    ----------
    .. [1] S. Zida, P. Fournier-Viger, J. C.-W. Lin, C.-W. Wu and V. S. Tseng, "EFIM: a fast and memory efficient
       algorithm for high-utility itemset mining," *Knowledge and Information Systems*, vol. 51, no. 2,
       pp. 595-625, 2017. https://doi.org/10.1007/s10115-016-0986-0

    Examples
    --------
    >>> rows = ["bread milk:5:3 2", "bread butter milk:13:1 8 4", "bread butter:6:2 4",
    ...         "bread milk jam:13:1 2 10", "bread butter milk:12:2 4 6"]
    >>> with open("utilityDatabase.txt", "w") as f:
    ...     _ = f.write("\n".join(rows) + "\n")
    >>> from PAMI.highUtilityPattern.parallel.GPUEFIM import GPUEFIM  # doctest: +SKIP
    >>> miner = GPUEFIM("utilityDatabase.txt", minUtil=20, sep=" ")  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    High Utility patterns were generated successfully using GPUEFIM algorithm
    >>> for pattern, utility in sorted(miner.getPatterns().items()):  # doctest: +SKIP
    ...     print(pattern, int(utility))

    The keys of :meth:`getPatterns` are tuples of items and the utilities are ``numpy.uint32`` values. The patterns can
    be written to a file, or returned as a data frame with the columns ``Patterns`` and ``Utility``:

    >>> miner.save("highUtilityPatterns.txt", fileFormat="txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame()  # doctest: +SKIP

    From a terminal, the program reads ``iFile``, mines it with the integer ``minUtil`` and writes the
    patterns to ``outFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.highUtilityPattern.parallel.GPUEFIM inputFile outputFile minUtil [sep]
    """

    @_renamedParameters('inputFile')
    def __init__(self, iFile, minUtil, sep = '\t'):
        # self.runtime = None
        # self.memoryUSS = None
        # self.memoryRSS = None
        # self.start = None
        # self.numTransactions = None
        # self.indexesEnd = None
        # self.secondaryLen = None
        # self.indexesStart = None
        # self.utils = None
        # self.items = None
        self.inputFile = iFile
        self.minUtil = minUtil
        self.sep = sep
        self.Patterns = {}
        self.rename = {}


    # Read input file
    def _readFile(self):
        """
        Read the input file and return the filtered transactions, primary items, and secondary items.

        :return: filtered_transactions (dict): A dictionary containing the filtered transactions.
        :return: primary (set): A set containing the primary items.
        :return: secondary (set): A set containing the secondary items.

        """

        file_data = []
        twu = {}

        # the columns of a DataFrame are looked up by name, as EFIM looks them up
        with _dbIO.openDatabase(_dbIO.sectionColumns(self.inputFile, 'GPUEFIM', 'utility', _dbIO.UTILITY),
                                self.sep) as f:
            for line in f:
                if not line.strip():
                    continue
                line = line.strip().split(":")
                
                # Parse and process the line
                line = [x.split(self.sep) for x in line]
                weight = int(line[1][0])

                # Update file data with the parsed items
                file_data.append([line[0], [int(x) for x in line[2]]])

                for k in line[0]:
                    if k not in twu:
                        twu[k] = weight
                    else:
                        twu[k] += weight

        # Filter TWU dictionary based on minUtil (minimum utility threshold)
        twu = {k: v for k, v in twu.items() if v >= self.minUtil}

        # Sort TWU items by utility
        twu = {k: v for k, v in sorted(twu.items(), key=lambda item: item[1], reverse=True)}

        strToInt = {}
        t = len(twu)
        for k in twu.keys():
            strToInt[k] = t
            self.rename[t] = k
            t -= 1

        secondary = set(self.rename.keys())

        # Filter and sort transactions
        subtree = {}
        filtered_transactions = {}

        for col in file_data:
            zipped = zip(col[0], col[1])
            transaction = [(strToInt[x], y) for x, y in zipped if x in strToInt]
            transaction = sorted(transaction, key=lambda x: x[0])
            if len(transaction) > 0:
                val = [x[1] for x in transaction]
                key = [x[0] for x in transaction]
                
                fs = frozenset(key)

                if fs not in filtered_transactions:
                    filtered_transactions[fs] = [key, val, 0]
                else:
                    filtered_transactions[fs][1] = [x + y for x, y in zip(filtered_transactions[fs][1], val)]

                subUtil = sum([x[1] for x in transaction])
                temp = 0

                for i in range(len(transaction)):
                    item = key[i]
                    if item not in subtree:
                        subtree[item] = subUtil - temp
                    else:
                        subtree[item] += subUtil - temp
                    temp += val[i]

        indexesStart = [0]
        indexesEnd = []
        items = []
        utils = []

        for key in filtered_transactions.keys():
            # print(indexesStart[-1], end="|")
            indexesEnd.append(indexesStart[-1] + len(filtered_transactions[key][0]))
            items.extend(filtered_transactions[key][0])
            utils.extend(filtered_transactions[key][1])
            # for i in range(len(filtered_transactions[key][0])):
            #     print(str(filtered_transactions[key][0][i]) + ":" + str(filtered_transactions[key][1][i]), end=" ")
            # print("|", indexesEnd[-1])
            indexesStart.append(indexesEnd[-1])

        indexesStart.pop()

        self.items = cp.array(items, dtype=np.uint32)
        self.utils = cp.array(utils, dtype=np.uint32)
        self.indexesStart = cp.array(indexesStart, dtype=np.uint32)
        self.indexesEnd = cp.array(indexesEnd, dtype=np.uint32)

        primary = [key for key in subtree.keys() if subtree[key] >= self.minUtil]

        # secondary is from 0 to len(secondary) - 1
        secondary = [i for i in range(len(secondary) + 1)]

        self.secondaryLen = len(secondary)
        self.numTransactions = len(filtered_transactions)
        
        return primary, secondary

    read_file = _deprecatedMethod('_readFile', 'read_file')

    def search(self, collection):
        """
        Search for frequent patterns in the given collections.

        :param collection: The collection to search in.

        :type collection: list
        """
        while len(collection) > 0:
            candidates = []
            secondaryReference = []
            secondaries = []

            temp = 0
            for item in collection:
                for primary in item[1]:
                    candidates.append(item[0] + [primary])
                    secondaryReference.append(temp)
                temp += 1
                # print(item[2])
                secondaries.extend(item[2])

            candidateSize = len(collection[0][0]) + 1
            self._recordCandidates(tuple(self.rename[x] for x in candidate) for candidate in candidates)
            numCandidates = len(candidates)
            # print("Candidates: ", numCandidates)

            # flatten candidates
            candidates = [item for sublist in candidates for item in sublist]
            candidates = cp.array(candidates, dtype=np.uint32)

            # print(secondaries)
            secondaries = cp.array(secondaries, dtype=np.uint32)
            secondaryReference = cp.array(secondaryReference, dtype=np.uint32)

            costs = cp.zeros(numCandidates, dtype=np.uint32)
            localUtil = cp.zeros(numCandidates * self.secondaryLen, dtype=np.uint32)
            subtreeUtil = cp.zeros(numCandidates * self.secondaryLen, dtype=np.uint32)

            # items, utils, indexesStart, indexesEnd, numTransactions
            # candidates, candidateSize, numCandidates,
            # candidateCost, candidateLocalUtil, candidateSubtreeUtil, 
            # secondaryReference, secondaries, numSecondaries

            numOfThreads = 32
            numOfBlocks = self.numTransactions // numOfThreads + 1

            searchGPU((numOfBlocks,), (numOfThreads,), 
                    (self.items, self.utils, self.indexesStart, self.indexesEnd, self.numTransactions,
                        candidates, candidateSize, numCandidates,  
                        costs, localUtil, subtreeUtil,
                        secondaryReference, secondaries, self.secondaryLen))
            cp.cuda.runtime.deviceSynchronize()

            # get results from GPU
            candidates = candidates.get()
            costs = costs.get()
            localUtil = localUtil.get()
            subtreeUtil = subtreeUtil.get()

            # resize candidates
            candidates = np.resize(candidates, (numCandidates, candidateSize))
            localUtil = np.resize(localUtil, (numCandidates, self.secondaryLen))
            subtreeUtil = np.resize(subtreeUtil, (numCandidates, self.secondaryLen))

            newCollections = []
            #  collection = [[[], primary, secondary]]  

            for i in range(numCandidates):
                # print(candidates[i], costs[i], subtreeUtil[i], localUtil[i])
                if costs[i] >= self.minUtil:
                    self.Patterns[tuple(candidates[i])] = costs[i]
                
                newSubtreeUtil = []
                for j in range(len(subtreeUtil[i])):
                    if subtreeUtil[i][j] >= self.minUtil:
                        newSubtreeUtil.append(j)
                if len(newSubtreeUtil) > 0:
                    newLocalUtil = []
                    for j in range(len(localUtil[i])):
                        if localUtil[i][j] >= self.minUtil:
                            newLocalUtil.append(1)
                        else:
                            newLocalUtil.append(0)

                    # print(candidates[i], newSubtreeUtil, newLocalUtil)
                    newCollections.append([list(candidates[i]), newSubtreeUtil, newLocalUtil])
                    # print()
                
            collection = newCollections


    @_renamedParameters('outputFile')
    def save(self, outFile, fileFormat="csv"):
        """Write the high utility patterns to a file.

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
        with open(outFile, 'w') as f:
            for key, value in self.Patterns.items():
                joined = " ".join(key) + " #UTIL: " + str(value) + "\n"
                f.write(joined)

    def getPatternsAsDataFrame(self):
        """Return the high utility patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Utility``:

            * ``Utility`` (numpy.uint32) -- utility of the pattern
        """
        import pandas as pd
        data = [[" ".join(key), value] for key, value in self.Patterns.items()]
        return pd.DataFrame(data, columns=['Patterns', 'Utility'])

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of high utility patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """

        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of high utility patterns from the input database.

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
        ps = psutil.Process(os.getpid())

        self.start = time.time()
        self.Patterns = {}
        self.rename = {}

        primary, secondary = self._readFile()

        collection = [[[], primary, secondary]]

        self.search(collection)

        self.memoryRSS = ps.memory_info().rss
        self.memoryUSS = ps.memory_full_info().uss

        end = time.time()
        self.runtime = end - self.start

        newPatterns = {}
        for key, value in self.Patterns.items():
            newKey = tuple([self.rename[x] for x in key])
            newPatterns[newKey] = value

        self.Patterns = newPatterns
        print("High Utility patterns were generated successfully using GPUEFIM algorithm")


    def getPatterns(self):
        """Return the high utility patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern) to the utility of the pattern (numpy.uint32).
        """
        return self.Patterns

    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """
        return self.runtime

    def getMemoryRSS(self):
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """
        return self.memoryRSS

    def getMemoryUSS(self):
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """
        return self.memoryUSS

    
    def printResults(self):
        """Print the number of high utility patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of High Utility Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 4 or len(sys.argv) == 5:
        if len(sys.argv) == 5:
            _ap = GPUEFIM(sys.argv[1], int(sys.argv[3]), sys.argv[4])
        else:
            _ap = GPUEFIM(sys.argv[1], int(sys.argv[3]))
        _ap.mine()
        print("Total number of High Utility Patterns:", len(_ap.getPatterns()))
        _ap.save(sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.highUtilityPattern.parallel.GPUEFIM inputFile outputFile minUtil [sep]")
        sys.exit(1)
