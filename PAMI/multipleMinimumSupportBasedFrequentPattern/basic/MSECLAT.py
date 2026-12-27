"""MSECLAT: frequent pattern mining under multiple minimum supports in transactional databases.

The algorithm is implemented by the class :class:`MSECLAT`.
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

from PAMI.multipleMinimumSupportBasedFrequentPattern.basic import abstract as _fp
from typing import List, Dict, Tuple, Union
import pandas as pd
from deprecated import deprecated

_fp._sys.setrecursionlimit(20000)


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class MSECLAT(CandidatePatternsMixin, _fp._frequentPatterns):
    r"""Frequent pattern mining under multiple minimum supports with the ECLAT strategy.

    MSECLAT discovers the complete set of frequent patterns in a transactional database in which every item has its
    own minimum item support (MIS) and a pattern must reach the least MIS of its items [1]_. As ECLAT [2]_ does, it
    stores the tid-set (the set of identifiers of the transactions that contain a pattern) of every pattern and
    searches the prefix equivalence classes depth-first. Since a superset of a pattern can only have a lower
    threshold, a pattern is extended whenever its support reaches the least MIS of all items, and it is reported
    only if its support reaches its own threshold. It returns the same patterns as CFPGrowth.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame. A text file holds one transaction
        per line, the items separated by ``sep``; a data frame holds one transaction per row, as a list of items or
        as a string of items joined by ``sep``. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl
        or xlsx) is detected from its extension.
    MIS : str, os.PathLike or pandas.DataFrame
        Minimum item supports (MIS): the name or URL of a file with one line ``item<sep>MIS`` per item, or a data
        frame with the columns ``items`` and ``MIS``. An int MIS is a number of transactions, and a float a proportion of
        the number of transactions; a str (e.g. a value read from a file) is read as a float if it contains a decimal
        point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of the database file, and of the item and its MIS in a line of the MIS
        file.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("MSECLAT", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``MIS``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    CFPGrowth : Pattern growth over a frequent-pattern tree.
    CFPGrowthPlus : CFP-growth++.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`. Every item :math:`i` has a user-specified minimum item support :math:`MIS(i)`, and the minimum
    support of a pattern is the least MIS of its items, :math:`minSup(X) = \min_{i \in X} MIS(i)`. :math:`X` is a
    frequent pattern if :math:`sup(X) \geq minSup(X)`. A single threshold cannot find the patterns of rare items without
    generating too many patterns of frequent items (the rare item problem); item-specific thresholds avoid it. Since
    :math:`minSup(X)` decreases as items are added, the measure is not anti-monotone, and the search prunes only with the
    least MIS of all items (LMS), below which no pattern can be frequent.

    The tid-set of a pattern :math:`X`, :math:`T(X)`, is the set of identifiers of the transactions that contain
    :math:`X`, so that :math:`sup(X) = |T(X)|` and :math:`T(X \cup Y) = T(X) \cap T(Y)`. A prefix equivalence class is
    a set of patterns that share all items but the last. The items of a pattern key are in ascending order of support.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example

       The running example of the transactional miners: five transactions over the items bread, butter, jam and milk.

    The complete program was written under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    MSECLAT searches the itemset lattice depth-first over the vertical representation of the database, prunes with
    the least MIS of all items, :math:`LMS = \min_{i \in I} MIS(i)`, and tests the item-specific threshold of a
    pattern only when the pattern is output. The algorithm has the following steps.

    1. *Tid-sets of the items.* One scan of the database builds the tid-set of every item. Every item with an MIS
       value is a candidate; the items whose support is below the LMS are removed, and the remaining items are
       ordered by ascending support, ties by item name. An item is output if its support reaches its own MIS.
    2. *Join of a prefix equivalence class.* For every member :math:`X` of a class and every later member
       :math:`Y`, the candidate :math:`Z` is :math:`X` extended with the last item of :math:`Y`, and
       :math:`T(Z) = T(X) \cap T(Y)`. If :math:`|T(Z)| \geq LMS`, :math:`Z` joins the class of the children of
       :math:`X`, and it is output if :math:`|T(Z)| \geq minSup(Z)`.
    3. *Recursion.* A class of children with at least two members is joined recursively; the search ends when no
       class has two members, and the patterns are returned by :meth:`getPatterns`.

    *Pruning.* Since :math:`minSup(Y) \geq LMS` for every pattern :math:`Y` and the support is anti-monotone, no
    superset of a candidate whose support is below the LMS is frequent, which implies that discarding such a
    candidate loses no desired pattern. A candidate below its own threshold but not below the LMS is kept for
    extension, since a superset with an item of lower MIS may be frequent.

    *Invariant.* Every member of a class is stored with its exact tid-set, and every candidate is generated once,
    from the class of its prefix.

    *Running example* (the database and MIS values of the Examples, transactions numbered from 0). The tid-sets are
    bread {0, 1, 2, 3, 4}, milk {0, 1, 3, 4}, butter {1, 2, 4} and jam {3}; the LMS is 2, so jam is removed and the
    order is butter, milk, bread. The class of the items yields (butter, milk) {1, 4}, (butter, bread) {1, 2, 4} and
    (milk, bread) {0, 1, 3, 4}; the class of the children of butter yields (butter, milk, bread) {1, 4}. All seven
    patterns reach their thresholds, and the four items and four joins give eight candidates, so
    :meth:`getNumberOfCandidates` returns 8.

    References
    ----------
    .. [1] B. Liu, W. Hsu and Y. Ma, "Mining association rules with multiple minimum supports," in *Proc. ACM
       SIGKDD*, 1999, pp. 337-341. https://doi.org/10.1145/312129.312274
    .. [2] M. J. Zaki, "Scalable algorithms for association mining," *IEEE Transactions on Knowledge and Data
       Engineering*, vol. 12, no. 3, pp. 372-390, 2000. https://doi.org/10.1109/69.846291

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> mis = pd.DataFrame({"items": ["bread", "milk", "butter", "jam"], "MIS": [4, 4, 2, 2]})
    >>> from PAMI.multipleMinimumSupportBasedFrequentPattern.basic.MSECLAT import MSECLAT
    >>> miner = MSECLAT(db, mis)
    >>> miner.mine()
    Frequent patterns were generated successfully using MSECLAT algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), support)
    'bread' 5
    'butter' 3
    'butter\tbread' 3
    'butter\tmilk' 2
    'butter\tmilk\tbread' 2
    'milk' 4
    'milk\tbread' 4

    The pattern ``butter milk`` (support 2) is frequent because the MIS of butter is 2, whereas jam (support 1) is not;
    the items of a key are joined by tabs. The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns`` and
    ``Support``:

    >>> miner.save("frequentPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (7, 2)

    The MIS values can also be read from a text file with one ``item<sep>MIS`` line per item, e.g.
    ``MSECLAT(db, "MIS.txt")``.

    From a terminal, the arguments are read in the following order:

    .. code-block:: console

       $ python -m PAMI.multipleMinimumSupportBasedFrequentPattern.basic.MSECLAT inputFile outputFile MISFile [sep]
    """

    _startTime = float()
    _endTime = float()
    _MIS = str
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()

    def __init__(self, iFile, MIS, sep='\t') -> None:
        self._finalPatterns = {}
        self._Database = []
        super().__init__(iFile, MIS, sep)
        self._MISValues = {}

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, _fp._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'MSECLAT', 'transactional')
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                self._Database = self._iFile['Transactions'].tolist()
                self._Database = [x.split(self._sep) if isinstance(x, str) else list(x) for x in self._Database]
        if isinstance(self._iFile, str):
            if _fp._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line = line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self._Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line = line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            self._Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _getMISValues(self) -> None:
        """
        Storing the minimum supports given by the user for each item in the database.
        """
        self._MISValues = {}
        if isinstance(self._MIS, _fp._pd.DataFrame):
            _dbIO.checkColumns(self._MIS, 'MSECLAT', 'minimum support', columns=('items', 'MIS'), argument='MIS')
            items, mis = [], []
            i = self._MIS.columns.values.tolist()
            if 'items' in i:
                items = self._MIS['items'].tolist()
            if 'MIS' in i:
                mis = self._MIS['MIS'].tolist()
            for i in range(len(items)):
                self._MISValues[items[i]] = mis[i]
        if isinstance(self._MIS, str):
            if _fp._validators.url(self._MIS):
                data = _dbIO.openUrl(self._MIS, self._sep)
                for line in data:
                    line = line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self._MISValues[temp[0]] = temp[1]
            else:
                try:
                    with _dbIO.openDatabase(self._MIS, self._sep) as f:
                        for line in f:
                            line = line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            self._MISValues[temp[0]] = temp[1]
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def _threshold(self, itemSet: Tuple[str, ...]) -> int:
        """
        The frequency threshold of ``itemSet`` under multiple minimum supports: the minimum MIS among its items.
        """
        return min(self._MISValues[i] for i in itemSet)

    def _recursive(self, members: List[Tuple[Tuple[str, ...], set]], minMIS: int) -> None:
        """
        Depth-first ECLAT over a prefix-equivalence class. Member ``i`` is extended with the last item of each later
        member ``j``; the extension's tidset is the intersection of the two tidsets. An itemset is kept for further
        extension whenever its support reaches ``minMIS`` (below that no superset can be frequent), and it is emitted
        only when its support meets its own multiple-minimum-support threshold.
        """
        for i in range(len(members)):
            children: List[Tuple[Tuple[str, ...], set]] = []
            for j in range(i + 1, len(members)):
                candidate = members[i][0] + (members[j][0][-1],)
                self._recordCandidate(candidate)
                tidset = members[i][1] & members[j][1]
                support = len(tidset)
                if support >= minMIS:
                    children.append((candidate, tidset))
                    if support >= self._threshold(candidate):
                        self._finalPatterns["\t".join(candidate)] = support
            if len(children) > 1:
                self._recursive(children, minMIS)

    def mine(self) -> None:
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
        self._startTime = _fp._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        self._finalPatterns = {}
        self._creatingItemSets()
        self._getMISValues()
        # an MIS is a number of transactions (int) or a proportion of the database (float)
        self._MISValues = {k: _fp._convertMIS(v, len(self._Database)) for k, v in self._MISValues.items()}

        # an empty database (or MIS file) has no patterns; min() fails on an empty sequence
        minMIS = min(self._MISValues.values(), default=0)

        # Vertical representation: tidset of every item.
        tidsets: Dict[str, set] = {}
        for tid, transaction in enumerate(self._Database):
            for item in transaction:
                if item not in tidsets:
                    tidsets[item] = set()
                tidsets[item].add(tid)

        # Least-minimum-support pruning: an item can only appear in a frequent pattern if its support >= minMIS.
        self._recordCandidates((item,) for item in tidsets if item in self._MISValues)
        candidates = {item: len(tid) for item, tid in tidsets.items()
                      if item in self._MISValues and len(tid) >= minMIS}
        # Support-ascending total order (with item tiebreaker) - the ECLAT processing order.
        orderedItems = sorted(candidates.keys(), key=lambda it: (candidates[it], it))

        members: List[Tuple[Tuple[str, ...], set]] = []
        for item in orderedItems:
            if candidates[item] >= self._MISValues[item]:
                self._finalPatterns[item] = candidates[item]
            members.append(((item,), tidsets[item]))
        if len(members) > 1:
            self._recursive(members, minMIS)

        print("Frequent patterns were generated successfully using MSECLAT algorithm")
        self._endTime = _fp._time.time()
        process = _fp._psutil.Process(_fp._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

    def getMemoryUSS(self) -> float:
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """
        return self._memoryUSS

    def getMemoryRSS(self) -> float:
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """
        return self._memoryRSS

    def getRuntime(self) -> float:
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """
        return self._endTime - self._startTime

    def getPatternsAsDataFrame(self) -> pd.DataFrame:
        """Return the frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern separated by spaces) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern
        """
        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b])
        dataframe = _fp._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataframe

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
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
                s1 = x.strip() + ":" + str(y)
                writer.write("%s \n" % s1)

    def getPatterns(self) -> Dict[str, int]:
        """Return the frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by tabs) to the support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_fp._sys.argv) == 4 or len(_fp._sys.argv) == 5:
        if len(_fp._sys.argv) == 5:
            _ap = MSECLAT(_fp._sys.argv[1], _fp._sys.argv[3], _fp._sys.argv[4])
        if len(_fp._sys.argv) == 4:
            _ap = MSECLAT(_fp._sys.argv[1], _fp._sys.argv[3])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_fp._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.multipleMinimumSupportBasedFrequentPattern.basic.MSECLAT inputFile outputFile MISFile [sep]")
        _fp._sys.exit(1)
