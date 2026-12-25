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

from PAMI.relativeHighUtilitytPattern.basic import abstract as _ab
import pandas as pd
from deprecated import deprecated

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class efimParallel(CandidatePatternsMixin, _ab._utilityPatterns):
    r"""Relative high utility pattern mining with a parallel, level-wise variant of EFIM.

    The class efimParallel of the module parallelRHUIM is meant to discover the relative high utility itemsets
    (RHUIs) of RHUIM [1]_ with the level-wise search of
    :class:`~PAMI.highUtilityPattern.basic.efimParallel.efimParallel`, which uses the bounds of EFIM [2]_ and can
    compute the projections of a level in parallel with ``joblib``. The module cannot be used at present (see Notes).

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
    ratio : float
        Minimum utility ratio, as a fraction in [0, 1] (unlike the percentage minUR of RHUIM).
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
    none of the items (it is null-invariant). An itemset is meant to be reported if :math:`u(X) \geq minUtil` and, for two or
    more items, :math:`ur(X) \geq ratio`; single items are reported with the ratio 1.

    The module cannot be imported, since it imports the misspelt package ``PAMI.relativeHighUtilitytPattern``. Even with
    the import corrected, the class cannot be instantiated, because it defines ``Mine`` but not the abstract method
    ``mine`` of its base class, and the utility ratio of an itemset is computed from the utilities of single items that
    were explored, which raises ``KeyError`` when an item of the itemset was not a primary item at the first level (as
    bread in the running example at minUtil = 20). The example below is therefore not run.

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
    >>> from PAMI.relativeHighUtilityPattern.parallel.parallelRHUIM import efimParallel  # doctest: +SKIP
    >>> miner = efimParallel("utilityDatabase.txt", minUtil=20, ratio=0.7, sep=" ")  # doctest: +SKIP
    >>> miner.Mine()  # doctest: +SKIP
    >>> miner.getPatterns()  # doctest: +SKIP

    The keys of :meth:`getPatterns` are the items joined by a tab, and each value holds the utility and the ratio of the
    pattern.

    The command line of the module has the form below; it fails for the reasons given in Notes:

    .. code-block:: console

       $ python -m PAMI.relativeHighUtilityPattern.parallel.parallelRHUIM inputFile outputFile minUtil ratio [sep]
    """

    def __init__(self, iFile, minUtil, ratio, sep="\t", threads=1):
        super().__init__(iFile, minUtil, sep)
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

        with _dbIO.openDatabase(self.inputFile, self.sep) as f:
            for line in f:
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

        nprimary = [key for key in subtree_utils.keys() if subtree_utils[key] >= self.minUtil]
        nsecondary = set([key for key in local_utils.keys() if local_utils[key] >= self.minUtil])

        return beta, projected_db, nsecondary, nprimary, utility
    

    def _search(self, collections):

        """
        Search for frequent patterns in the given collections.

        :Attributes:

            collections (list): The collections to search in.
        """

        self.allStore = {}

        if self.threads > 1:
            print("Im with the lads")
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
                        if len(beta) == 1:
                          self.allStore["\t".join([self.rename[x] for x in beta])] = utility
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
                        if len(beta) == 1:
                          self.allStore["\t".join([self.rename[x] for x in beta])] = utility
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


    @deprecated("It is recommended to use mine() instead of mine() for mining process")
    def startMine(self):
        """Mine the complete set of relative high utility patterns.

        The class defines ``Mine`` (with a capital M) and :meth:`startMine`, which do the same, but no ``mine``.

        .. deprecated:: 2024.1
            Use ``Mine`` instead.
        """

        self._resetCandidatePatterns()
        ps = psutil.Process(os.getpid())

        self.start = time.time()

        fileData, primary, secondary = self._read_file()

        collection = [[[], fileData, primary, secondary]]

        self._search(collection)

        self.memoryRSS = ps.memory_info().rss
        self.memoryUSS = ps.memory_full_info().uss

        end = time.time()
        self.runtime = end - self.start

    def Mine(self):
        """Mine the complete set of relative high utility patterns.

        The class defines ``Mine`` (with a capital M) and :meth:`startMine`, which do the same, but no ``mine``.
        """

        self._resetCandidatePatterns()
        ps = psutil.Process(os.getpid())

        self.start = time.time()

        fileData, primary, secondary = self._read_file()

        collection = [[[], fileData, primary, secondary]]

        self._search(collection)

        self.memoryRSS = ps.memory_info().rss
        self.memoryUSS = ps.memory_full_info().uss

        end = time.time()
        self.runtime = end - self.start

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
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Utility``:

            * ``Utility`` (list of an int and a float) -- utility and utility ratio of the pattern
        """
        dataFrame = {}
        data = []
        for a, b in self.Patterns.items():
            data.append([a.replace('\t', ' '), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Utility'])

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

    # inputFile = 'EFIM/accidents_utility_spmf.txt'
    # minUtil = 28000000

    # # inputFile = 'EFIM/chainstore.txt'
    # # minUtil = 2500000

    # # inputFile = 'test.txt'
    # # minUtil = 5

    # # inputFile = "EFIM/BMS_utility_spmf.txt"
    # # minUtil = 2025000

    # # inputFile = "EFIM/Utility_pumsb.csv"
    # # minUtil = 7500000

    # sep = " "
    # f = efimParallel(inputFile, minUtil, sep, 1)
    # f.mine()
    # print("# of patterns: " + str(len(f.getPatterns())))
    # print("Time taken: " + str(f.getRuntime()))
    # f.save("mine.txt")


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
        _ap = efimParallel('Utility_T10I4D100K.csv', 150000, 0.1, '\t', 10)
        _ap.mine()
        print("Total number of High Utility Patterns:", len(_ap.getPatterns()))
        _ap.save('UPGrowth_output.txt')
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
        print("Error! The number of input parameters do not match the total number of parameters provided")
