"""parallelRHUIM: relative high utility pattern mining in transactional utility databases.

The algorithm is implemented by the class :class:`efimParallel`.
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
import mmap
import time
import psutil
from joblib import Parallel, delayed

from PAMI.relativeHighUtilityPattern.basic import abstract as _ab
import pandas as pd
from deprecated import deprecated

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class efimParallel(CandidatePatternsMixin, _ab._utilityPatterns):
    r"""Relative high utility pattern mining with a parallel, level-wise variant of EFIM.

    The class efimParallel of the module parallelRHUIM is meant to discover the relative high utility itemsets
    (RHUIs) of RHUIM [1]_ with the level-wise search of
    :class:`~PAMI.highUtilityPattern.basic.efimParallel.efimParallel`, which uses the bounds of EFIM [2]_ and can
    compute the projections of a level in parallel with ``joblib``.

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
    ratio : float or str
        Minimum utility ratio, as a fraction in [0, 1] (unlike the percentage minUR of RHUIM). A str is converted
        with ``float``.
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
    inputFile : str or os.PathLike
        The input database, as given by ``iFile``.
    minUtil : int or float
        The minimum utility, as given.
    ratio : float
        The minimum utility ratio, converted with ``float`` by :meth:`mine`.
    sep : str
        The separator of the input file.
    threads : int
        Number of worker processes.
    Patterns : dict
        The patterns of the last call of :meth:`mine`, keyed by the items joined by a tab; each value holds the
        utility and the utility ratio. Read it with :meth:`getPatterns`.
    rename : dict of int to str
        The item of every integer code used by the search.
    allStore : dict of str to int
        The utility :math:`u(\{i\})` of every item of the database.
    runtime : float or None
        Wall-clock time of the last call of :meth:`mine`, in seconds; read it with :meth:`getRuntime`.
    memoryUSS, memoryRSS : int or None
        Unique and resident memory of the process after the last call of :meth:`mine`, in bytes.
    start : float or None
        Start time of the last call of :meth:`mine`, in seconds since the epoch.
    oFile : str or None
        Name of the last output file; None until :meth:`save` is called.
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
       ``PAMI.constraints.check("PAMI.relativeHighUtilityPattern.parallel.parallelRHUIM.efimParallel", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
       - ``minUtil``: a number greater than 0 (a utility).
       - ``ratio``: a number in (0, 1]; a fraction, unlike the percentage minUR of RHUIM.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``threads``: None or an int of at least 1 (threads; None reads the environment variable GFP_THREADS).
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    RHUIM : Relative high utility itemsets, sequential.
    efimParallel : High utility itemsets with the same search (:mod:`PAMI.highUtilityPattern.basic.efimParallel`).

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
    none of the items (it is null-invariant). An itemset is reported if :math:`u(X) \geq minUtil` and, for two or
    more items, :math:`ur(X) \geq ratio`; single items are reported with the ratio 1. The utilities of the single
    items are summed while the database is read, so that the ratio is defined for every itemset.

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

    At minUtil = 20 and ratio = 0.7, the RHUIs are {bread, milk} (ratio 21/23 = 0.913), {bread, butter}
    (21/25 = 0.84) and {butter, milk} (22/30 = 0.733), whereas {bread, butter, milk} (25/39 = 0.641) fails the ratio.

    How it works
    ------------
    The search is the level-wise (breadth-first) variant of EFIM of
    :class:`~PAMI.highUtilityPattern.basic.efimParallel.efimParallel`: every level holds a list of prefixes with
    their projected databases, and the projections of one level are independent tasks that ``joblib`` can run in
    parallel. The algorithm has the following steps.

    1. *First scan.* One scan of the file computes the TWU of every item and the utility :math:`u(\{i\})` of every
       item (``allStore``). The items whose TWU is below minUtil are removed, since no superset of them is a HUI,
       and the others are renamed by integers in ascending order of TWU.
    2. *Initial database.* Every transaction is reduced to the remaining items in this order, and transactions with
       the same items are merged into one entry of a dictionary keyed by their item set, whose utilities are the
       sums of the utilities. The subtree utility of every item is accumulated in the same pass; the items whose
       subtree utility reaches minUtil are the primary items of the empty prefix, and all remaining items are
       secondary.
    3. *Projection.* For a prefix :math:`P` and a primary item :math:`e`, the projection scans the entries that
       contain :math:`e`, adds the utility of :math:`e` and the prefix utility of the entry to
       :math:`u(P \cup \{e\})`, keeps the secondary items after :math:`e`, and merges projected entries with the same
       items. It returns the local and subtree utilities of these items in the projected database. With
       :math:`U_k = \sum_{i \in P \cup \{e, k\}} u(\{i\})`, the new primary items are the items :math:`k` whose subtree
       utility :math:`su` satisfies :math:`su \geq minUtil` and :math:`su / U_k \geq ratio`, and the new secondary
       items those whose local utility satisfies the same two conditions, as in RHUIM.
    4. *Test.* Every projected prefix :math:`P \cup \{e\}` is a candidate. It is output if
       :math:`u(P \cup \{e\}) \geq minUtil` and, for two or more items,
       :math:`u(P \cup \{e\}) / \sum_{i \in P \cup \{e\}} u(\{i\}) \geq ratio`; a single item is output with the ratio
       1. A prefix with at least one primary item enters the next level.
    5. *Termination.* The search stops when a level is empty.

    *Pruning.* The pruning combines the bounds of EFIM with the ratio bounds of RHUIM. An item whose local utility
    in the projection of :math:`P` is below minUtil is removed, since every extension of :math:`P` that contains it
    has a utility at most this local utility, and an item whose subtree utility is below minUtil does not start a
    branch, since every pattern of that branch has a utility at most this subtree utility. Moreover, every such
    extension :math:`Z` contains the items of :math:`P \cup \{e, k\}`, so that the denominator of :math:`ur(Z)` is at
    least :math:`U_k` and :math:`ur(Z)` is at most the bound divided by :math:`U_k`; an item whose ratio bound is
    below ratio therefore cannot complete a reported itemset of two or more items. At the root, an item :math:`k`
    whose TWU divided by :math:`u(\{k\})` is below ratio is not used to extend other items, whereas the single items
    are tested without the ratio, since they are reported with the ratio 1.

    *Running example* (the database of the Examples, minUtil = 20, ratio = 0.7). The TWUs are bread 49, milk 43,
    butter 31 and jam 13, so jam is removed; the single-item utilities are bread 9, milk 14 and butter 16. The
    subtree utilities make milk and butter the primary items of level 1. The projection of {milk} has the primary
    item bread, and that of {butter} has milk and bread, so level 2 tests {milk, bread} (21), {butter, milk} (22) and
    {butter, bread} (21), which pass both thresholds. In the projection of {butter, milk}, bread has the subtree
    utility 25 but the ratio bound :math:`25 / (16 + 14 + 9) = 0.641`, which is below 0.7, so that
    {butter, milk, bread} is pruned without being tested, and the search stops. The candidates are two items and three
    pairs, so :meth:`getNumberOfCandidates` returns 5.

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
    >>> from PAMI.relativeHighUtilityPattern.parallel.parallelRHUIM import efimParallel
    >>> miner = efimParallel("utilityDatabase.txt", minUtil=20, ratio=0.7, sep=" ")
    >>> miner.mine()
    Relative High Utility patterns were generated successfully using parallelRHUIM algorithm
    >>> for pattern, (utility, ratio) in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), utility, round(ratio, 3))
    'butter\tbread' 21 0.84
    'butter\tmilk' 22 0.733
    'milk\tbread' 21 0.913

    The keys of :meth:`getPatterns` are the items joined by a tab, and each value holds the utility and the ratio of the
    pattern. The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``,
    ``Utility`` and ``UtilityRatio``:

    >>> miner.save("relativeHighUtilityPatterns.txt", fileFormat="txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (3, 3)

    From a terminal, the program reads ``inputFile``, mines it with the integer ``minUtil`` and the float ``ratio``
    and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.relativeHighUtilityPattern.parallel.parallelRHUIM inputFile outputFile minUtil ratio [sep]
    """

    def __init__(self, iFile, minUtil, ratio, sep="\t", threads=1):
        super().__init__(iFile, minUtil, ratio, sep)
        self.oFile = None
        self.runtime = None
        self.memoryUSS = None
        self.memoryRSS = None
        self.start = None
        self.inputFile = iFile
        self.minUtil = minUtil
        self.sep = sep
        self.Patterns = {}
        self.rename = {}
        self.threads = threads
        self.ratio = ratio
        self.allStore = {}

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

                # utility of every single item, needed for the utility ratio of the itemsets that contain it
                for k, u in zip(line[0], file_data[-1][1]):
                    self.allStore[k] = self.allStore.get(k, 0) + u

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

        # the bound of the utility ratio of RHUIM, applied with the empty prefix to the items that may extend a
        # pattern: an itemset that contains the item k has a utility of at most TWU(k) and a summed item utility of
        # at least u({k}); the single items themselves are reported without a ratio test, so that the primary items
        # of the root are not restricted by the ratio
        secondary = set(k for k in self.rename.keys() if twu[self.rename[k]] / self.allStore[self.rename[k]] >= self.ratio)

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

        :Attributes:

            arr (list): The array to search in.
            item (int): The item to search for.

        :return:

            mid (int): The index of the item if found, -1 otherwise.
        """

        low = 0
        high = len(arr) - 1
        #mid = 0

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

        :Attributes:

            beta (list): The beta itemset to project.
            file_data (dict): The database to project on.
            secondary (set): The set of secondary items.

        :return:

            projected_db (dict): The projected database.
            local_utils (dict): The local utilities of the projected database.
            subtree_utils (dict): The subtree utilities of the projected database.
            utility (int): The utility of the projected database.

        """


        projected_db = {}
        local_utils = {}
        subtree_utils = {}
        utility = 0     

        added = set()

        item = beta[-1]

        temp = [v for k, v in file_data.items() if item in k]
        #start = time.time()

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

        # the bounds of RHUIM: every extension Z of beta U {k} has u(Z) at most the subtree (local) utility of k,
        # and its summed item utility is at least that of beta U {k}, so that the ratio of Z is at most the bound
        # divided by this sum
        itemUtilitySum = sum(self.allStore[self.rename[x]] for x in beta)
        nprimary = [key for key in subtree_utils.keys() if subtree_utils[key] >= self.minUtil and
                    subtree_utils[key] / (itemUtilitySum + self.allStore[self.rename[key]]) >= self.ratio]
        nsecondary = set([key for key in local_utils.keys() if local_utils[key] >= self.minUtil and
                          local_utils[key] / (itemUtilitySum + self.allStore[self.rename[key]]) >= self.ratio])

        return beta, projected_db, nsecondary, nprimary, utility
    

    def _search(self, collections):

        """
        Search for frequent patterns in the given collections.

        :Attributes:

            collections (list): The collections to search in.
        """

        if self.threads > 1:
            with Parallel(n_jobs=self.threads) as parallel:
                #a = 0
                while len(collections) > 0:
                    new_collections = []

                    # print("Num of tasks:", sum(len(collections[i][2]) for i in range(len(collections))))
                    results = parallel(delayed(self._project)(collections[i][0] + [collections[i][2][j]], collections[i][1], collections[i][3]) for i in range(len(collections)) for j in range(len(collections[i][2])))

                    for i in range(len(results)):
                        beta, projected_db, secondary, primary, utility = results[i]
                        self._recordCandidate(tuple(self.rename[x] for x in beta))
                        pattern = "\t".join([self.rename[x] for x in beta])
                        if utility >= self.minUtil:
                            if len(beta) == 1:
                              self.Patterns[pattern] = [utility, 1.0]
                            else:
                              allutil = 0
                              for x in beta:
                                allutil += self.allStore[self.rename[x]]
                              ratio = utility / allutil
                              if ratio >= self.ratio:
                                self.Patterns[pattern] = [utility, ratio]

                        if len(primary) > 0:
                            new_collections.append([beta, projected_db, primary, secondary])
                    collections = new_collections

        else:
            # print("solo-ing")
            #a = 0
            while len(collections) > 0:
                new_collections = []
                for i in range(len(collections)):
                    for j in range(len(collections[i][2])):
                        beta, projected_db, secondary, primary, utility = self._project(collections[i][0] + [collections[i][2][j]], collections[i][1], collections[i][3])
                        self._recordCandidate(tuple(self.rename[x] for x in beta))
                        pattern = "\t".join([self.rename[x] for x in beta])
                        
                        if utility >= self.minUtil:
                            if len(beta) == 1:
                              # self.Patterns[tuple(beta)] = utility
                              self.Patterns[pattern] = [utility, 1.0]
                            else:
                              allutil = 0
                              for x in beta:
                                allutil += self.allStore[self.rename[x]]
                              ratio = utility / allutil
                              if ratio >= self.ratio:
                                self.Patterns[pattern] = [utility, ratio]
                        if len(primary) > 0:
                            new_collections.append([beta, projected_db, primary, secondary])

                collections = new_collections


    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of relative high utility patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self.mine()

    def Mine(self):
        """Mine the complete set of relative high utility patterns.

        Kept for compatibility; it calls :meth:`mine`.
        """
        self.mine()

    def mine(self):
        """Mine the complete set of relative high utility patterns from the input database.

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
        self.allStore = {}
        self.ratio = float(self.ratio)

        fileData, primary, secondary = self._read_file()

        collection = [[[], fileData, primary, secondary]]

        self._search(collection)

        self.memoryRSS = ps.memory_info().rss
        self.memoryUSS = ps.memory_full_info().uss

        end = time.time()
        self.runtime = end - self.start
        print("Relative High Utility patterns were generated successfully using parallelRHUIM algorithm")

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
        self.oFile = outFile
        writer = open(self.oFile, 'w+')
        for x, y in self.Patterns.items():
            patternsAndSupport = x.strip() + ":" + str(y)
            writer.write("%s \n" % patternsAndSupport)
    
    def getPatternsAsDataFrame(self):
        """Return the relative high utility patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space), ``Utility`` and ``UtilityRatio``:

            * ``Utility`` (int) -- utility of the pattern
            * ``UtilityRatio`` (float) -- utility ratio of the pattern
        """
        dataFrame = {}
        data = []
        for a, b in self.Patterns.items():
            data.append([a.replace('\t', ' '), b[0], b[1]])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Utility', 'UtilityRatio'])

        return dataFrame

    def getPatterns(self):
        """Return the relative high utility patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab character) to the utility and the utility ratio of the pattern (list of an int and a float).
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
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:    #includes separator
            _ap = efimParallel(_ab._sys.argv[1], int(_ab._sys.argv[3]), _ab._sys.argv[4],_ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:    #takes "\t" as a separator
            _ap = efimParallel(_ab._sys.argv[1], int(_ab._sys.argv[3]),_ab._sys.argv[4])
        _ap.mine()
        print("Total number of High Utility Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS",  _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.relativeHighUtilityPattern.parallel.parallelRHUIM inputFile outputFile minUtil ratio [sep]")
        _ab._sys.exit(1)
