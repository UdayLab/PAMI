"""cuREFIM: relative high utility pattern mining in transactional utility databases on a GPU.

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

from PAMI.relativeHighUtilityPattern.basic import abstract as _ab
import pandas as pd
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

    r"""Relative high utility pattern mining with EFIM on a CUDA GPU.

    The class GPUEFIM of the module cuREFIM discovers the relative high utility itemsets (RHUIs) of RHUIM [1]_ in a
    transactional utility database with the level-wise, GPU-based search of
    :class:`~PAMI.highUtilityPattern.parallel.GPUEFIM.GPUEFIM`, which uses the bounds of EFIM [2]_. The utility
    ratio of every high utility itemset is computed from the utilities of its single items, which are summed while
    the database is read, and is compared with a threshold given as a fraction.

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
    ratio : float or str
        Minimum utility ratio, as a fraction in [0, 1] (unlike the percentage minUR of RHUIM). A str is converted
        with ``float``.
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
    iFile : str or os.PathLike
        The input database, as given.
    minUtil : int or float
        The minimum utility, as given.
    ratio : float
        The minimum utility ratio, converted with ``float`` by :meth:`mine`.
    sep : str
        The separator of the input file.
    Patterns : dict
        The patterns of the last call of :meth:`mine`, keyed by tuples of items; each value holds the utility and the
        utility ratio. Read it with :meth:`getPatterns`.
    rename : dict of int to str
        The item of every integer code used by the search.
    storeAll : dict of int to int
        The utility :math:`u(\{i\})` of every item that survives the TWU pruning, keyed by its code.
    items, utils, indexesStart, indexesEnd : cupy.ndarray or None
        The merged database on the GPU: the items and utilities of all transactions, and the start and end offsets of
        every transaction.
    numTransactions : int or None
        Number of merged transactions, which is the number of GPU threads of a launch.
    secondaryLen : int or None
        Length of the vector of secondary-item flags of a candidate (the number of items plus one).
    runtime : float or None
        Wall-clock time of the last call of :meth:`mine`, in seconds; read it with :meth:`getRuntime`.
    memoryUSS, memoryRSS : int or None
        Unique and resident memory of the process after the last call of :meth:`mine`, in bytes.
    start : float or None
        Start time of the last call of :meth:`mine`, in seconds since the epoch.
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

       Check these constraints before calling ``mine()``, with
       ``PAMI.constraints.check("PAMI.relativeHighUtilityPattern.parallel.cuREFIM.GPUEFIM", ...)``, which raises
       :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named ``min...``
       or ``max...`` that is 0, negative, not a number or a ratio above 1 (:class:`PAMI.InvalidThresholdError`);
       every other threshold, such as ``k`` or ``numRegions``, and any other value outside these constraints can
       make the result empty or wrong without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
       - ``minUtil``: a number greater than 0 (a utility).
       - ``ratio``: a number in (0, 1]; a fraction, unlike the percentage minUR of RHUIM.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``inputFile`` (use ``iFile``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    RHUIM : Relative high utility itemsets on the CPU.
    GPUEFIM : High utility itemsets on a GPU (:mod:`PAMI.highUtilityPattern.parallel.GPUEFIM`).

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

    The utility ratio of an itemset :math:`X` with at least two items is
    :math:`ur(X) = u(X) / \sum_{i \in X} u(\{i\})`, the share of the utility of its items that the items earn together;
    it lies in (0, 1] and, like the all-confidence of frequent patterns, does not depend on the transactions that contain
    none of the items (it is null-invariant). An itemset is reported if :math:`u(X) \geq minUtil` and, for two or more items,
    :math:`ur(X) \geq ratio`; single items are reported with the ratio 1. Bounds of the ratio prune the search as well
    (see How it works).

    The module requires an NVIDIA GPU with CUDA and the package ``cupy``. The utilities are accumulated in 32-bit
    unsigned integers, so that the utility of a pattern and its bounds must stay below :math:`2^{32}`.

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
    The search is level-wise: every level holds the candidates of one length, which are formed from the prefixes of
    the previous level and their primary items, and one launch of a CUDA kernel evaluates all candidates of a level
    against all transactions at once. The algorithm has the following steps.

    1. *First scan.* One scan of the file computes the TWU of every item. The items whose TWU is below minUtil are
       removed, since no superset of them is a HUI, and the others are renamed by the integers :math:`1, \ldots, n`,
       the item of largest TWU receiving :math:`n`, so that a transaction sorted by code lists its items in ascending
       order of TWU. The utility :math:`u(\{i\})` of every remaining item is summed (``storeAll``).
    2. *Initial database.* Every transaction is reduced to the remaining items and sorted by code, and
       transactions with the same items are merged by adding their utilities. The merged transactions are copied to
       the GPU as flat arrays of items and utilities with the start and end offset of every transaction. The subtree
       utility of every item is accumulated in the same pass, and the items whose subtree utility reaches minUtil
       are the primary items of the empty prefix; every item is secondary.
    3. *Evaluation of a level.* Every pair of a prefix :math:`P` of the level and one of its primary items
       :math:`e` is a candidate :math:`P \cup \{e\}`. One GPU thread per merged transaction checks whether the
       transaction contains each candidate and, if so, adds its utility in the transaction to
       :math:`u(P \cup \{e\})` and the local and subtree utilities of every secondary item after the last item of the
       candidate, with atomic additions to 32-bit unsigned counters.
    4. *Test.* A candidate is output if :math:`u(P \cup \{e\}) \geq minUtil` and, for two or more items, its utility
       divided by :math:`\sum_{i \in P \cup \{e\}} u(\{i\})` is at least ratio; a single item is output with the ratio 1.
    5. *Next level.* With :math:`U_k = \sum_{i \in P \cup \{e, k\}} u(\{i\})`, an item :math:`k` becomes a primary
       item of the candidate if its subtree utility :math:`su` is at least minUtil and :math:`su / U_k \geq ratio`,
       and a secondary item if its local utility :math:`lu` satisfies the same two conditions; a candidate with at
       least one primary item is a prefix of the next level. The search stops when a level is empty, and the codes of the patterns are then
       translated back into items.

    *Pruning.* The bounds are those of EFIM: every extension of :math:`P \cup \{e\}` that contains an item :math:`k`
    has a utility at most the local utility of :math:`k`, and every pattern of the branch started by :math:`k` has a
    utility at most its subtree utility, so that removing items that fail minUtil under these bounds loses no HUI.
    Every such extension :math:`Z` has two or more items, and the denominator of :math:`ur(Z)` is at least
    :math:`U_k`, since it adds the utilities of more items, so that :math:`ur(Z) \leq su / U_k \leq lu / U_k`; an
    item whose bound divided by :math:`U_k` is below ratio therefore cannot complete a reported pattern, and the
    ratio prunes the search as in :class:`~PAMI.relativeHighUtilityPattern.basic.RHUIM.RHUIM`. The primary items of
    the empty prefix are selected by minUtil only, since the single items are reported with the ratio 1. Unlike the CPU search
    of EFIM, the projected databases are not materialised: every level is evaluated against the whole (merged)
    database.

    *Running example* (the database of the Examples, minUtil = 20, ratio = 0.7). The GPU was not available to run
    this example; the numbers below were obtained by running the code with a CPU port of the kernel. The TWUs are
    bread 49, milk 43, butter 31 and jam 13, so jam is removed, and milk and butter are the primary items of level 1,
    whose candidates {milk} (14) and {butter} (16) fail minUtil. Level 2 evaluates {milk, bread} (21),
    {butter, milk} (22) and {butter, bread} (21), which pass both thresholds with the ratios 0.913, 0.733 and 0.84.
    For the candidate {butter, milk}, bread has the subtree utility 13 + 12 = 25, which passes minUtil, but
    :math:`25 / (16 + 14 + 9) = 0.641` is below the ratio, so that bread is not a primary item and
    {butter, milk, bread} is not evaluated. :meth:`getNumberOfCandidates` returns 5, and three patterns are output.

    References
    ----------
    .. [1] R. U. Kiran, P. Pallikila, J. M. Luna, P. Fournier-Viger, M. Toyoda and P. K. Reddy, "Discovering
       relative high utility itemsets in very large transactional databases using null-invariant measure,"
       in *Proc. IEEE International Conference on Big Data (Big Data)*, 2021, pp. 252-262.
       https://doi.org/10.1109/BigData52589.2021.9672064
    .. [2] S. Zida, P. Fournier-Viger, J. C.-W. Lin, C.-W. Wu and V. S. Tseng, "EFIM: a fast and memory efficient
       algorithm for high-utility itemset mining," *Knowledge and Information Systems*, vol. 51, no. 2,
       pp. 595-625, 2017. https://doi.org/10.1007/s10115-016-0986-0

    Examples
    --------
    >>> rows = ["bread milk:5:3 2", "bread butter milk:13:1 8 4", "bread butter:6:2 4",
    ...         "bread milk jam:13:1 2 10", "bread butter milk:12:2 4 6"]
    >>> with open("utilityDatabase.txt", "w") as f:
    ...     _ = f.write("\n".join(rows) + "\n")
    >>> from PAMI.relativeHighUtilityPattern.parallel.cuREFIM import GPUEFIM  # doctest: +SKIP
    >>> miner = GPUEFIM("utilityDatabase.txt", minUtil=20, ratio=0.7, sep=" ")  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Relative High Utility patterns were generated successfully using cuREFIM algorithm
    >>> for pattern, (utility, ratio) in sorted(miner.getPatterns().items()):  # doctest: +SKIP
    ...     print(pattern, int(utility), ratio)
    >>> miner.save("relativeHighUtilityPatterns.txt", fileFormat="txt")  # doctest: +SKIP

    The keys of :meth:`getPatterns` are tuples of items, and each value holds the utility (``numpy.uint32``) and the
    ratio of the pattern. The patterns can also be returned as a data frame with the columns ``Patterns``,
    ``Utility`` and ``UtilityRatio``.

    From a terminal, the program reads ``iFile``, mines it with the integer ``minUtil`` and the float ``ratio``
    and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.relativeHighUtilityPattern.parallel.cuREFIM inputFile outputFile minUtil ratio [sep]
    """


    @_renamedParameters('inputFile')
    def __init__(self, iFile, minUtil, ratio, sep = '\t'):
        self.runtime = None
        self.start = None
        self.memoryUSS = None
        self.memoryRSS = None
        self.numTransactions = None
        self.secondaryLen = None
        self.indexesEnd = None
        self.indexesStart = None
        self.utils = None
        self.items = None
        self.inputFile = iFile
        self.minUtil = minUtil
        self.sep = sep
        self.Patterns = {}
        self.rename = {}
        self.ratio = ratio
        self.storeAll = {}


    # Read input file
    def _readFile(self):
        """
        Read the input file and return the filtered transactions, primary items, and secondary items.

        :Returns:

            filtered_transactions (dict): A dictionary containing the filtered transactions.
            primary (set): A set containing the primary items.
            secondary (set): A set containing the secondary items.
        """
        file_data = []
        twu = {}

        # the columns of a DataFrame are looked up by name, as EFIM looks them up
        with _dbIO.openDatabase(_dbIO.sectionColumns(self.inputFile, 'cuREFIM', 'utility', _dbIO.UTILITY),
                                self.sep) as f_:
            for line in f_:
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
        twu = {k: v for k, v in sorted(twu.items(), key=lambda item_: item_[1], reverse=True)}

        strToInt = {}
        t = len(twu)
        for k in twu.keys():
            strToInt[k] = t
            self.rename[t] = k
            t -= 1

        secondary = set(self.rename.keys())

        # utility of every single item, needed for the utility ratio of the itemsets that contain it
        for col in file_data:
            for x, y in zip(col[0], col[1]):
                if x in strToInt:
                    self.storeAll[strToInt[x]] = self.storeAll.get(strToInt[x], 0) + y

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

        :Attributes:

            collections (list): The collections to search in.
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
                    if len(candidates[i]) == 1:
                      self.Patterns[tuple(candidates[i])] = [costs[i],1]
                    else:
                      tcos = 0
                      for x in candidates[i]:
                        tcos += self.storeAll[x]
                      ratio = costs[i] / tcos
                      if ratio >= self.ratio:
                        self.Patterns[tuple(candidates[i])] = [costs[i],ratio]
                        
                
                newSubtreeUtil = []
                newLocalUtil = []

                # Every extension Z of the candidate X with an item j has u(Z) <= su(X, j) <= lu(X, j), and the
                # denominator of its utility ratio is at least the summed utility of the items of X and j, so that
                # an item whose bound divided by that sum is below ratio cannot complete a reported pattern (all of
                # which have two or more items, since X is not empty): the ratio prunes as well as minUtil.
                prefixUtil = 0
                for x in candidates[i]:
                    prefixUtil += self.storeAll[x]
                for j in range(len(subtreeUtil[i])):
                    if subtreeUtil[i][j] >= self.minUtil and \
                            subtreeUtil[i][j] / (prefixUtil + self.storeAll.get(j, 0)) >= self.ratio:
                        newSubtreeUtil.append(j)
                if len(newSubtreeUtil) > 0:
                    for j in range(len(localUtil[i])):
                        if localUtil[i][j] >= self.minUtil and \
                                localUtil[i][j] / (prefixUtil + self.storeAll.get(j, 0)) >= self.ratio:
                            newLocalUtil.append(1)
                        else:
                            newLocalUtil.append(0)

                    # print(candidates[i], newSubtreeUtil, newLocalUtil)
                    newCollections.append([list(candidates[i]), newSubtreeUtil, newLocalUtil])
                    # print()
                
            collection = newCollections


    def savePatterns(self, outputFile):
        """Write the relative high utility patterns to a text file.

        Parameters
        ----------
        outputFile : str or os.PathLike
            Name of the output file. Each line holds the items joined by a space, followed by ``#UTIL:`` and the value of the pattern.
        """
        with open(outputFile, 'w') as file:
            for key, value in self.Patterns.items():
                joined = " ".join(key) + " #UTIL: " + str(value) + "\n"
                file.write(joined)

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of relative high utility patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self.mine()

    Mine = _deprecatedMethod('mine', 'Mine')

    def mine(self):
        """Mine the complete set of relative high utility patterns from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame`, :meth:`save` or :meth:`savePatterns`.
        """

        self._resetCandidatePatterns()
        ps = psutil.Process(os.getpid())

        self.start = time.time()
        self.Patterns = {}
        self.rename = {}
        self.storeAll = {}
        self.ratio = float(self.ratio)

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
        print("Relative High Utility patterns were generated successfully using cuREFIM algorithm")

    def getPatternsAsDataFrame(self):
        """Return the relative high utility patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space), ``Utility`` and ``UtilityRatio``:

            * ``Utility`` (numpy.uint32) -- utility of the pattern
            * ``UtilityRatio`` (float) -- utility ratio of the pattern
        """
        data = [[" ".join(key), value[0], value[1]] for key, value in self.Patterns.items()]
        return pd.DataFrame(data, columns=['Patterns', 'Utility', 'UtilityRatio'])

    def save(self, outFile, fileFormat="csv"):
        """Write the relative high utility patterns to a file.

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
        self.savePatterns(outFile)

    def getPatterns(self):
        """Return the relative high utility patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern) to the utility and the utility ratio of the pattern (list of a numpy.uint32 and a float).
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
        """Print the number of relative high utility patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of High Utility Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 5 or len(sys.argv) == 6:
        if len(sys.argv) == 6:
            _ap = GPUEFIM(sys.argv[1], int(sys.argv[3]), sys.argv[4], sys.argv[5])
        else:
            _ap = GPUEFIM(sys.argv[1], int(sys.argv[3]), sys.argv[4])
        _ap.mine()
        print("Total number of Relative High Utility Patterns:", len(_ap.getPatterns()))
        _ap.save(sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.relativeHighUtilityPattern.parallel.cuREFIM inputFile outputFile minUtil ratio [sep]")
        sys.exit(1)
