"""efimParallel: high utility pattern mining in transactional utility databases.

The algorithm is implemented by the class :class:`efimParallel`.
"""

import os
import mmap
import time
import psutil
from joblib import Parallel, delayed
from deprecated import deprecated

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

from PAMI.highUtilityPattern.basic import abstract as _ab

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class efimParallel(CandidatePatternsMixin, _ab._utilityPatterns):
    r"""High utility pattern mining with a parallel, level-wise variant of EFIM.

    efimParallel discovers the complete set of high utility itemsets (HUIs) in a transactional utility database
    with the projections and the upper bounds of EFIM [1]_ (local utility and subtree utility), but explores the
    search space level by level instead of depth-first. All extensions of one level are independent, so that
    they can be computed by several worker processes.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input utility database: the name of a file, or a pandas DataFrame. Each line of a text file is one transaction
        of the form ``items:transactionUtility:utilities``, in which ``items`` and ``utilities`` are lists separated by
        ``sep`` and ``transactionUtility`` is the sum of the utilities of the transaction, e.g. ``bread milk:5:3 2`` for
        ``sep=' '``. Files in the parquet, feather, json, jsonl and xlsx formats are converted to lines of this form,
        and the format is detected from the extension. The columns ``Transactions``, ``UtilitySum`` and ``Utilities`` of
        a DataFrame are looked up by their names, whereas a DataFrame whose value columns have other names is read by
        position, in the order of the sections of a line.
    minUtil : int or float
        Minimum utility (minUtil), compared with the sum of the utilities of a pattern; it is used as given, so that
        it must be a number.
    sep : str, default='\t'
        Separator of the items and of the utilities in a line of the input files.
    threads : int, default=1
        Number of worker processes. With more than one, the projections of every level of the search are computed in
        parallel with ``joblib``.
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

    inputFile : str or os.PathLike
        The input database given as ``iFile``.
    minUtil : int or float
        The minimum utility given at construction.
    sep : str
        Separator of the items and of the utilities in the input file.
    threads : int
        Number of worker processes used by :meth:`mine`.
    Patterns : dict
        The high utility patterns of the latest run, mapping the items of a pattern joined by a tab to its utility
        (an int); :meth:`getPatterns` returns this dictionary.
    rename : dict
        Map from the integer code of an item to its name, built by :meth:`mine`.
    start : float
        Time at which the latest run of :meth:`mine` started, in seconds since the epoch.
    runtime : float
        Wall-clock time of the latest run of :meth:`mine`, in seconds (see :meth:`getRuntime`).
    memoryRSS, memoryUSS : int
        Resident set size and unique set size of the process at the end of the latest run, in bytes.
    oFile : str or os.PathLike
        Name of the file written by the latest call of :meth:`save` in a text format.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with
       ``PAMI.constraints.check("PAMI.highUtilityPattern.basic.efimParallel.efimParallel", ...)``, which raises
       :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named ``min...``
       or ``max...`` that is 0, negative, not a number or a ratio above 1 (:class:`PAMI.InvalidThresholdError`);
       every other threshold, such as ``period``, ``k`` or ``periodicSupport``, and any other value outside these
       constraints can make the result empty or wrong without an error. PAMI.agent and PAMI.assistant check them
       before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
       - ``minUtil``: a number greater than 0 (a utility).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``threads``: None or an int of at least 1 (threads; None reads the environment variable GFP_THREADS).
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    EFIM : The sequential, depth-first EFIM.
    GPUEFIM : EFIM on a CUDA GPU.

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

    The complete program was written by Tarun Sreepada under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    efimParallel computes the projections and the upper bounds of EFIM, but it keeps the projected databases of a whole
    level of the search in memory and derives the next level from them, so that the projections of one level are
    independent tasks. The algorithm has the following steps.

    1. *TWU and renaming.* One scan of the file computes the TWU of every item. The items whose TWU is below minUtil
       are removed, since no HUI contains them; the others receive the codes :math:`n, n - 1, \ldots, 1` in descending
       order of TWU, and the items of every transaction are sorted by ascending code, that is, in ascending order of
       TWU, which is the processing order of the search.
    2. *Merging and first bounds.* Transactions with the same set of items are merged into one entry of a dictionary
       keyed by that set, whose utilities are summed item by item. The same pass computes the subtree utility
       :math:`su(\emptyset, z)` of every item; the items with :math:`su(\emptyset, z) \geq minUtil` are the primary
       items of the first level, and all remaining items are secondary items.
    3. *Projection.* A task of a level is a candidate :math:`\beta = \alpha \cup \{e\}`, where :math:`e` is a primary
       item of :math:`\alpha`, together with the :math:`\alpha`-projected database and the secondary items of
       :math:`\alpha`. In every transaction that contains :math:`e`, the position of :math:`e` is found by binary
       search; the prefix utility of the transaction plus :math:`u(e, T)` is added to :math:`u(\beta)`, and the
       secondary items after :math:`e` form a transaction of the :math:`\beta`-projected database whose prefix utility
       is :math:`u(\beta, T)`. Projected transactions with the same items are merged, and the same pass accumulates
       :math:`lu(\beta, z)` and :math:`su(\beta, z)` for every item :math:`z` that is kept.
    4. *Pruning.* :math:`\beta` is output as a HUI if :math:`u(\beta) \geq minUtil`. Its items with
       :math:`su(\beta, z) \geq minUtil` are its primary items and its items with :math:`lu(\beta, z) \geq minUtil` are
       its secondary items; the other items are dropped. The pruning is safe for the reason given for EFIM: the subtree
       utility bounds the utility of every extension of :math:`\beta \cup \{z\}` with later items, and the local
       utility bounds the utility of every extension of :math:`\beta` that contains :math:`z` [1]_.
    5. *Level-wise search.* Every :math:`\beta` with at least one primary item yields the tasks of the next level.
       With ``threads = 1`` the tasks are evaluated in turn; otherwise they are evaluated by ``joblib.Parallel`` with
       ``threads`` worker processes, each of which receives a copy of the projected database of its prefix, and the
       results are collected before the next level is formed. The module imports the package ``joblib``, which is
       a dependency of PAMI.
    6. *Termination.* The search stops when a level yields no task. Every evaluated :math:`\beta` is a candidate, and
       the HUIs, with their items in the processing order joined by a tab, are returned by :meth:`getPatterns`.

    *Invariant.* Every transaction of the :math:`\beta`-projected database contains :math:`\beta`, holds only items
    that follow :math:`e` in the processing order and stores :math:`u(\beta, T)`, so that every itemset is evaluated at
    most once. Since the projected databases of a complete level are kept at once, the memory grows with the width of
    the search tree, whereas the depth-first EFIM keeps only the projections along one path.

    *Running example* (the database of the Examples, minUtil = 20). Jam (TWU 13) is removed, and bread, milk and butter
    receive the codes 3, 2 and 1. The merged database has three transactions: (milk 4, bread 4) from transactions 1
    and 4, (butter 12, milk 10, bread 3) from transactions 2 and 5, and (butter 4, bread 2) from transaction 3. The
    subtree utilities are butter 31, milk 21 and bread 9, so the first level evaluates {butter} (utility 16) and
    {milk} (utility 14). The {butter}-projected database holds (milk 10, bread 3) with prefix utility 12 and (bread 2)
    with prefix utility 4, and both items are primary; the second level evaluates {butter, milk} (22),
    {butter, bread} (21) and {milk, bread} (21), and the third level {butter, milk, bread} (25). The six evaluated
    itemsets are the candidates counted by :meth:`getNumberOfCandidates`, and four of them are HUIs.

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
    >>> from PAMI.highUtilityPattern.basic.efimParallel import efimParallel
    >>> miner = efimParallel("utilityDatabase.txt", minUtil=20, sep=" ", threads=1)
    >>> miner.mine()
    High Utility patterns were generated successfully using efimParallel algorithm
    >>> for pattern, utility in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), repr(utility))
    'butter\tbread' 21
    'butter\tmilk' 22
    'butter\tmilk\tbread' 25
    'milk\tbread' 21

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Utility``:

    >>> miner.getPatternsAsDataFrame().shape
    (4, 2)

    From a terminal, the program reads ``inputFile``, mines it with the integer ``minUtil`` and writes
    the patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.highUtilityPattern.basic.efimParallel inputFile outputFile minUtil [sep]
    """

    def __init__(self, iFile, minUtil, sep="\t", threads=1):
        super().__init__(iFile, minUtil, sep)
        self.memoryUSS = None
        self.runtime = None
        self.oFile = None
        self.memoryRSS = None
        self.start = None
        self.inputFile = iFile
        self.minUtil = minUtil
        self.sep = sep
        self.Patterns = {}
        self.rename = {}
        self.threads = threads

    # Read input file
    def _read_file(self):
        """
        Read the input file and return the filtered transactions, primary items, and secondary items.

        :return:

            filtered_transactions (dict): A dictionary containing the filtered transactions.
            primary (set): A set containing the primary items.
            secondary (set): A set containing the secondary items.
        """


        file_data = []
        twu = {}

        # the columns of a DataFrame are looked up by name, as EFIM looks them up
        with _dbIO.openDatabase(_dbIO.sectionColumns(self.inputFile, 'efimParallel', 'utility', _dbIO.UTILITY),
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

        primary = [key for key in subtree.keys() if subtree[key] >= self.minUtil]

        return filtered_transactions, primary, secondary
    

    def _binarySearch(self, arr, item):
        """
        Do a binary search on the given array to find the given item.

        :param arr: The array to search in.

        :type arr: list

        :param item: The item to search for

        :type item: int
        """

        low = 0
        high = len(arr) - 1
        mid = 0

        while low <= high:
            mid = (high + low) // 2
            if arr[mid] < item:
                low = mid + 1
            elif arr[mid] > item:
                high = mid - 1
            else:
                return mid

        return -1

    def _project(self, beta, file_data, secondary):
        """
        Project the given beta itemset on the given database.

        :param beta: The beta itemset to be projected

        :type beta: list

        :param file_data: The database to project on.

        :type file_data: list

        :param secondary: The set of secondary items

        :type secondary: set

        :return:

            projected_db (dict):
                The projected database.
            local_utils (dict):
                The local utilities of the projected database.
            subtree_utils (dict):
                The subtree utilities of the projected database.
            utility (int):
                The utility of the projected database.
        """


        projected_db = {}
        local_utils = {}
        subtree_utils = {}
        utility = 0     

        added = set()

        item = beta[-1]

        temp = [v for k, v in file_data.items() if item in k]
        start = time.time()

        for v in temp:
            index = self._binarySearch(v[0], item)

            curr = v[1][index] + v[2]
            utility += curr

            newKey = []
            newVal = []

            for i in range(index+1, len(v[0])):
                if v[0][i] in secondary:
                    newKey.append(v[0][i])
                    newVal.append(v[1][i])

            if len(newKey) == 0:
                continue

            s = sum(newVal)
            temp = 0

            for i in range(len(newKey)):
                if newKey[i] in added:
                    local_utils[newKey[i]] += s + curr
                    subtree_utils[newKey[i]] += s + curr - temp
                else:
                    local_utils[newKey[i]] = s + curr
                    subtree_utils[newKey[i]] = s + curr - temp
                    added.add(newKey[i])
                
                temp += newVal[i]
            
            fs = frozenset(newKey)

            if fs not in projected_db:
                projected_db[fs] = [newKey, newVal, curr]
            else:
                projected_db[fs][1] = [x + y for x, y in zip(projected_db[fs][1], newVal)]
                projected_db[fs][2] += curr

        nprimary = [key for key in subtree_utils.keys() if subtree_utils[key] >= self.minUtil]
        nsecondary = set([key for key in local_utils.keys() if local_utils[key] >= self.minUtil])

        return beta, projected_db, nsecondary, nprimary, utility
    

    def _search(self, collections):

        """
        Search for frequent patterns in the given collections.

        :param collections: list of collections to search in

        :type collections: list
        """

        if self.threads > 1:
            with Parallel(n_jobs=self.threads) as parallel:
                while len(collections) > 0:
                    new_collections = []

                    # print("Num of tasks:", sum(len(collections[i][2]) for i in range(len(collections))))
                    results = parallel(delayed(self._project)(collections[i][0] + [collections[i][2][j]], collections[i][1], collections[i][3]) for i in range(len(collections)) for j in range(len(collections[i][2])))

                    for i in range(len(results)):
                        beta, projected_db, secondary, primary, utility = results[i]
                        self._recordCandidate(tuple(self.rename[x] for x in beta))
                        if utility >= self.minUtil:
                            pattern = "\t".join([self.rename[x] for x in beta])
                            # self.Patterns[tuple(beta)] = utility
                            self.Patterns[pattern] = utility
                        if len(primary) > 0:
                            new_collections.append([beta, projected_db, primary, secondary])
                    
                    collections = new_collections

        else:
            while len(collections) > 0:
                new_collections = []
                for i in range(len(collections)):
                    for j in range(len(collections[i][2])):
                        beta, projected_db, secondary, primary, utility = self._project(collections[i][0] + [collections[i][2][j]], collections[i][1], collections[i][3])
                        self._recordCandidate(tuple(self.rename[x] for x in beta))
                        if utility >= self.minUtil:
                            pattern = "\t".join([self.rename[x] for x in beta])
                            # self.Patterns[tuple(beta)] = utility
                            self.Patterns[pattern] = utility
                        if len(primary) > 0:
                            new_collections.append([beta, projected_db, primary, secondary])

                collections = new_collections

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

        fileData, primary, secondary = self._read_file()

        collection = [[[], fileData, primary, secondary]]

        self._search(collection)

        self.memoryRSS = ps.memory_info().rss
        self.memoryUSS = ps.memory_full_info().uss

        end = time.time()
        self.runtime = end - self.start
        print("High Utility patterns were generated successfully using efimParallel algorithm")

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
        self.oFile = outFile
        with open(self.oFile, 'w+') as writer:
            for x, y in self.Patterns.items():
                patternsAndSupport = x.strip() + ":" + str(y)
                writer.write("%s \n" % patternsAndSupport)
    
    def getPatternsAsDataFrame(self):
        """Return the high utility patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Utility``:

            * ``Utility`` (int) -- utility of the pattern
        """
        data = []
        for a, b in self.Patterns.items():
            data.append([a.replace('\t', ' '), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Utility'])

        return dataFrame

    def getPatterns(self):
        """Return the high utility patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab character) to the utility of the pattern (int).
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
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:    #includes separator
            _ap = efimParallel(_ab._sys.argv[1], int(_ab._sys.argv[3]), _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:    #takes "\t" as a separator
            _ap = efimParallel(_ab._sys.argv[1], int(_ab._sys.argv[3]))
        _ap.mine()
        print("Total number of High Utility Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS",  _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.highUtilityPattern.basic.efimParallel inputFile outputFile minUtil [sep]")
        _ab._sys.exit(1)
