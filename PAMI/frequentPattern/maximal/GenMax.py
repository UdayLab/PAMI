"""GenMax: maximal frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`GenMax`.
"""

__copyright__ = """
Copyright (C)  2026 Rage Uday Kiran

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

from PAMI.frequentPattern.maximal import abstract as _ab
from deprecated import deprecated


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI.frequentPattern import _tidsets


class GenMax(CandidatePatternsMixin, _ab._frequentPatterns):
    r"""Maximal frequent pattern mining with the GenMax algorithm.

    GenMax [1]_ discovers the complete set of maximal frequent patterns in a transactional database, the frequent
    patterns that have no frequent proper superset. It is a backtracking depth-first search over the vertical
    layout of the database that prunes a branch as soon as the union of its head and its possible extensions is
    contained in a maximal pattern found earlier, so that the subsets of known maximal patterns are not explored.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame with a column ``Transactions``
        whose values are lists of items (or strings of items separated by ``sep``). A text file holds one
        transaction per line, its items separated by ``sep``. The format of a file (csv, tsv, txt, parquet, feather,
        json, jsonl or xlsx) is detected from its extension; any other extension is read as text.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1) is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of a text file. The items of a pattern in :meth:`getPatterns` are always
        separated by a tab, and by a space in :meth:`getPatternsAsDataFrame`.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    MaxMiner : Maximal patterns with look-ahead superset-frequency pruning.
    MaxFPGrowth : Maximal patterns from an FP-tree.
    CHARM : Closed frequent patterns.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended. A frequent pattern :math:`X` is maximal if no proper superset of :math:`X` is
    frequent. Every frequent pattern is a subset of a maximal frequent pattern, but the supports of the subsets are not
    recoverable from the maximal patterns.

    The frequent items are sorted by increasing support. On a dense database, where the average support of the
    frequent items is at least half the number of transactions, the search runs over diffsets (the transactions that
    contain the prefix but not the extension), and over tid-sets otherwise; large tid-sets are stored as bitsets. For a
    pattern :math:`P` with frequent extensions :math:`E`, the branch is skipped if :math:`P \cup E` is a subset of a
    known maximal pattern, and :math:`P` is added to the set of maximal patterns if :math:`E` is empty and no known
    maximal pattern contains it; the known maximal patterns that it contains are then removed.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] K. Gouda and M. J. Zaki, "GenMax: An efficient algorithm for mining maximal frequent itemsets,"
       *Data Mining and Knowledge Discovery*, vol. 11, no. 3, pp. 223-242, 2005.
       https://doi.org/10.1007/s10618-005-0002-x

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.maximal.GenMax import GenMax
    >>> miner = GenMax(db, minSup=3)
    >>> miner.mine()
    Maximal Frequent patterns were generated successfully using GenMax algorithm
    >>> sorted(miner.getPatterns().items())
    [('bread\tbutter', 3), ('bread\tmilk', 4)]

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("patterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (2, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the
    maximal frequent patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.frequentPattern.maximal.GenMax inputFile outputFile minSup [sep]
    """

    _startTime = float()
    _endTime = float()
    _minSup = str()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _Database = []
    _size = len

    def __init__(self, iFile, minSup, sep="\t"):
        super().__init__(iFile, minSup, sep)

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable.

        The input can be a dataframe, a URL or a file. The format of a file (csv, tsv, txt, parquet, feather, json,
        jsonl or xlsx) is detected from its extension. A file with any other extension is read as a text file.
        """
        self._Database = _dbIO.readTransactionalDatabase(self._iFile, self._sep)

    def _convert(self, value):
        """
        To convert the type of user specified minSup value
        :param value: user specified minSup value
        :type value: int or float or str
        :return: converted type minSup value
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

    def _addToMFI(self, itemset, support, mfi):
        """
        Insert ``itemset`` into the maximal-frequent-itemset antichain ``mfi``, keeping only
        maximal members: skip if already subsumed, else drop any member it subsumes.

        :param itemset: candidate maximal itemset
        :type itemset: frozenset
        :param support: support of the itemset
        :type support: int
        :param mfi: current maximal itemsets (frozenset -> support)
        :type mfi: dict
        """
        for m in mfi:
            if itemset <= m:
                return
        for m in [m for m in mfi if m <= itemset]:
            del mfi[m]
        mfi[itemset] = support

    def _backtrackDiffset(self, prefix, combineSet, mfi):
        """
        Backtracking DFS over the **diffset** lattice (dECLAT) -- used on dense data.

        Each candidate carries its diffset relative to ``prefix``; a child's diffset is
        the set difference of two sibling diffsets, and support drops by the child
        diffset's size. Diffsets stay small on dense data, where tid-set intersection is
        most costly.

        :param combineSet: candidate extensions as (item, support, diffSet) triples
        """
        for i in range(len(combineSet)):
            itemI, supI, diffI = combineSet[i]
            mI = prefix + [itemI]

            newCombine = []
            for j in range(i + 1, len(combineSet)):
                itemJ, supJ, diffJ = combineSet[j]
                diffIJ = diffJ - diffI               # dECLAT diffset recurrence
                self._recordCandidate(frozenset(mI + [itemJ]))
                supIJ = supI - len(diffIJ)
                if supIJ >= self._minSup:
                    newCombine.append((itemJ, supIJ, diffIJ))

            if not newCombine:
                self._addToMFI(frozenset(mI), supI, mfi)
            else:
                hut = frozenset(mI).union(c[0] for c in newCombine)
                if any(hut <= m for m in mfi):
                    continue
                self._backtrackDiffset(mI, newCombine, mfi)

    def _backtrackTidset(self, prefix, combineSet, mfi):
        """
        Backtracking DFS over the **tid-set** lattice (ECLAT) -- used on sparse data,
        where tid-sets are smaller than diffsets, and whenever the tid-sets are bitsets.

        :param combineSet: candidate extensions as (item, tidSet) pairs. A tidSet is either a set
                           of transaction indices or a bitset (see PAMI.frequentPattern._tidsets);
                           ``self._size`` gives the number of transactions in it.
        """
        size = self._size
        minSup = self._minSup
        record = self._recordCandidate
        for i in range(len(combineSet)):
            itemI, tidI = combineSet[i]
            mI = prefix + [itemI]

            newCombine = []
            for j in range(i + 1, len(combineSet)):
                itemJ, tidJ = combineSet[j]
                record(frozenset(mI + [itemJ]))
                inter = tidI & tidJ
                if size(inter) >= minSup:
                    newCombine.append((itemJ, inter))

            if not newCombine:
                self._addToMFI(frozenset(mI), size(tidI), mfi)
            else:
                hut = frozenset(mI).union(c[0] for c in newCombine)
                if any(hut <= m for m in mfi):
                    continue
                self._backtrackTidset(mI, newCombine, mfi)

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
    def startMine(self):
        """Mine the complete set of maximal frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of maximal frequent patterns from the input database.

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
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._minSup is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()
        self._minSup = self._convert(self._minSupInput)
        self._finalPatterns = {}

        # Build the vertical representation: the transactions of every item.
        n = len(self._Database)
        tidLists = _tidsets.tidLists(self._Database)
        self._recordCandidates((item,) for item in tidLists)
        frequent = {item: tids for item, tids in tidLists.items() if len(tids) >= self._minSup}
        del tidLists

        mfi = {}
        supports = [len(tids) for tids in frequent.values()]
        dense = bool(frequent) and (sum(supports) / len(frequent)) >= n / 2
        # The sets that the search would intersect are the diffsets on dense data and the tid-sets otherwise.
        # When they are large, bitsets are faster; the tid-set search then serves the dense data as well,
        # because the cost of a bitset intersection does not depend on the supports.
        bitsets = _tidsets.preferBitsets([n - support for support in supports] if dense else supports, n)
        if dense and not bitsets:
            allTids = set(range(n))
            combineSet = [(item, len(tids), allTids.difference(tids)) for item, tids in frequent.items()]
            combineSet.sort(key=lambda x: x[1])          # increasing support (GenMax ordering)
            self._backtrackDiffset([], combineSet, mfi)
        else:
            frequent, self._size = _tidsets.vertical(frequent, n, bitsets)
            combineSet = sorted(frequent.items(), key=lambda x: self._size(x[1]))
            del frequent
            self._backtrackTidset([], combineSet, mfi)

        for itemset, support in mfi.items():
            key = "\t".join(sorted(itemset))
            self._finalPatterns[key] = support

        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Maximal Frequent patterns were generated successfully using GenMax algorithm")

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
        """Return the maximal frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern separated by spaces) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern
        """
        dataframe = _ab._pd.DataFrame(
            list([[x.replace('\t', ' '), y] for x, y in self._finalPatterns.items()]),
            columns=['Patterns', 'Support'])
        return dataframe

    def save(self, outFile, fileFormat="csv"):
        """Write the maximal frequent patterns to a file.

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
        writer = open(self._oFile, 'w+')
        for x, y in self._finalPatterns.items():
            s1 = x.strip() + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the maximal frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern in lexicographic order, separated by tabs) to the support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of maximal frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print('Total number of Maximal Frequent Patterns: ' + str(len(self.getPatterns())))
        print('Runtime: ' + str(self.getRuntime()))
        print('Memory (RSS): ' + str(self.getMemoryRSS()))
        print('Memory (USS): ' + str(self.getMemoryUSS()))


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = GenMax(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = GenMax(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        _ap.save(_ab._sys.argv[2])
        print("Total number of Maximal Frequent Patterns:", len(_ap.getPatterns()))
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.frequentPattern.maximal.GenMax inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
