"""FFIMiner: fuzzy frequent pattern mining in fuzzy transactional databases.

The algorithm is implemented by the class :class:`FFIMiner`.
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

from PAMI.fuzzyFrequentPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator
from deprecated import deprecated

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


class FFIMiner(CandidatePatternsMixin, _ab._fuzzyFrequentPatterns):
    r"""Fuzzy frequent pattern mining with the FFI-Miner algorithm.

    FFI-Miner [1]_ discovers the complete set of fuzzy frequent patterns in a fuzzy transactional database, in which
    every item of a transaction carries a membership degree for each of its fuzzy regions. A pattern is fuzzy frequent
    if the sum of its degrees (the minimum degree of its fuzzy items in each transaction) reaches minSup. This
    implementation keeps only the ``numRegions`` strongest regions of every item and searches the patterns depth-first over
    vertical lists that map each transaction to the degree of the pattern, unlike :class:`MFFIMiner`, which keeps every
    region. In both miners a pattern contains at most one region of each item.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input fuzzy transactional database, whose membership degrees are given (the miner applies no membership
        function): the name or URL of a file, or a data frame. Each line of a text file is one transaction, written
        as ``labels:degrees``: the fuzzy items (labels ``item.region``, such as ``milk.L``) separated by ``sep``, a
        colon, and their membership degrees in the same order, separated by ``sep``. A data frame has the columns
        ``Transactions`` (lists of labels) and ``fuzzyValues`` (lists of degrees).
    minSup : int, float or str
        Minimum fuzzy support (minSup), a sum of membership degrees. An int is used as it is, and a float is
        multiplied by the number of transactions. A str is read as a float (and multiplied) if it contains a decimal
        point and as an int otherwise.
    sep : str, default='\t'
        Separator of the labels and of the degrees in a line of a text file.
    numRegions : int, default=1
        Number of fuzzy regions kept per item. The label of a fuzzy item is split at its last ``.`` into the item
        and the region, and for every item only the k regions with the largest fuzzy support (scalar cardinality)
        are kept; the other regions are deleted before mining. k=1 keeps the representative region of every item; a
        k smaller than 1 keeps every region.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("FFIMiner", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries a membership in [0, 1].
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``numRegions``: an int of at least 0 (fuzzy regions kept per item; 0 keeps every region).
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``k`` (use ``numRegions``). They are still accepted, with a DeprecationWarning,
       and will be removed in a future version.

    See Also
    --------
    MFFIMiner : Every region kept, at most one region of an item per pattern.
    cuFFIMiner : Level-wise GPU version.
    FCPGrowth : Correlated fuzzy patterns from quantitative data.

    Notes
    -----
    Let :math:`I` be a set of items, each of which is described by a set of fuzzy regions (linguistic terms, such as L,
    M and H for low, middle and high). A fuzzy item :math:`i.R` is an item together with one of its regions. In a fuzzy
    database :math:`FDB` every transaction :math:`T` assigns a membership degree :math:`\mu_{i.R}(T) \in (0, 1]` to each
    of its fuzzy items. A pattern :math:`X` is a set of fuzzy items; it occurs in :math:`T` if all its fuzzy items occur
    in :math:`T`, and its degree in :math:`T` is the minimum of their degrees (the minimum t-norm), :math:`\mu_X(T) =
    \min_{i.R \in X} \mu_{i.R}(T)`. The fuzzy support of :math:`X` is the sum of its degrees over the transactions in
    which it occurs,

    .. math:: fsup(X) = \sum_{T \in FDB,\; X \subseteq T} \mu_X(T).

    Since :math:`\mu_{X \cup Y}(T) \leq \mu_X(T)`, the fuzzy support is anti-monotone: no superset of a pattern whose
    fuzzy support is below minSup can reach minSup.

    The scalar cardinality of a fuzzy item is its fuzzy support. Keeping, for every item, only the region of largest
    scalar cardinality (``k=1``) is the maximum scalar cardinality strategy of the fuzzy-mining literature, which
    represents every item by one region. A label without ``.`` is a fuzzy item of its own.

    The running example of the fuzzy families has five transactions over the items a, b and c with the regions L, M and
    H; it is the fuzzified form of the quantitative database of
    :class:`~PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth.FCPGrowth`. Its fuzzy supports are 2.6 (a.L), 1.4 (a.M), 2.2
    (b.M), 1.8 (b.H), 3.8 (c.L) and 1.2 (c.M).

    The program was written by B.Sai Chitra and revised by Tarun Sreepada under the supervision of Professor Rage Uday
    Kiran.

    How it works
    ------------
    The implementation explores the patterns depth-first over vertical lists, each of which maps the transactions
    that contain a pattern to the degree of the pattern in them, so that the fuzzy support of an extension is
    obtained by joining two lists without a further scan of the database. The algorithm has the following steps.

    1. *Vertical lists of the fuzzy items.* One scan builds, for every fuzzy item, the map from the number of a
       transaction to the degree of the item in it. Every fuzzy item is a candidate.
    2. *Selection of the regions.* The labels are grouped by item (the part before the last ``.``), and for every
       item only the ``numRegions`` regions of largest fuzzy support are kept (every region if ``numRegions`` is below 1).
    3. *First level.* The kept fuzzy items with :math:`fsup \geq minSup` are output and sorted in descending order
       of fuzzy support; since the fuzzy support is anti-monotone, no pattern that contains another fuzzy item can
       reach minSup. In this order, the resting value :math:`rf(x, T)` of a fuzzy item :math:`x` in a transaction
       :math:`T` is the largest degree of the fuzzy items of :math:`T` that follow :math:`x` (0 if none follows).
    4. *Depth-first search.* For every pattern :math:`X` of a level, in order, whose resting values sum to at least
       minSup over the transactions of its list (see *Pruning*), and every later pattern :math:`Y`
       of the same level, both sharing all but their last fuzzy item, the candidate :math:`X \cup Y` is formed
       unless the last fuzzy item of :math:`Y` is a region of an item of :math:`X`. Its list is the intersection of
       the transactions of the two lists with the minimum of the two degrees, so that it holds
       :math:`\mu_{X \cup Y}(T)` for every transaction :math:`T`, and its fuzzy support is the sum of these degrees.
       A candidate with :math:`fsup \geq minSup` is output and joins the next level of :math:`X`, which is searched
       recursively if it has at least two patterns; the others are discarded, which is safe by anti-monotonicity.
    5. *Termination.* A branch ends when a level has fewer than two patterns. The patterns are returned by
       :meth:`getPatterns` as tuples of labels in the order of the search, so that their keys are not sorted.

    *Pruning.* Every fuzzy item of an extension of :math:`X` follows the last fuzzy item :math:`x` of :math:`X`, and
    the degree of a pattern is the minimum of the degrees of its fuzzy items, so that the degree of every extension
    in :math:`T` is at most :math:`rf(x, T)`. If :math:`\sum_{T} rf(x, T) < minSup` over the transactions that contain
    :math:`X`, no extension of :math:`X` is fuzzy frequent and none is formed; this is the pruning by the remaining
    maximal degree (the resting fuzzy value) of the fuzzy-list of FFI-Miner [1]_. The code differs from [1]_ in that
    it keeps ``numRegions`` regions per item instead of one.

    *Invariant.* Every pattern of a level is fuzzy frequent, its list is exact, and it contains at most one region
    of each item; since the patterns of a level are joined only with later patterns, every pattern is generated
    exactly once.

    *Running example* (the database of the Examples, minSup = 1, k = 1). The six fuzzy items are candidates; a.L
    (2.6) is kept instead of a.M (1.4), b.M (2.2) instead of b.H (1.8), and c.L (3.8) instead of c.M (1.2), and the
    order of the first level is c.L, a.L, b.M. The resting values of c.L sum to 3.6 and those of a.L to 1.8, so
    that both are extended, whereas b.M is followed by no fuzzy item and its resting values sum to 0. The class of
    c.L yields (c.L, a.L), whose degrees in the
    transactions 0, 1, 2 and 4 are 0.8, 0.4, 0.6 and 0.4, so that :math:`fsup = 2.2`, and (c.L, b.M) with
    :math:`fsup = 0.6 + 0.2 + 0.4 + 0.8 = 2.0`; their join (c.L, a.L, b.M) has :math:`fsup = 1.2`, and the class
    of a.L yields (a.L, b.M) with :math:`fsup = 1.2`; (c.L, a.L) is extended since the resting values of a.L in its
    transactions sum to 1.8. All four joins reach minSup, so that
    :meth:`getNumberOfCandidates` returns 10 (six fuzzy items and four joins), and seven patterns are found.

    References
    ----------
    .. [1] J. C.-W. Lin, T. Li, P. Fournier-Viger and T.-P. Hong, "A fast algorithm for mining fuzzy frequent itemsets,"
       *Journal of Intelligent & Fuzzy Systems*, vol. 29, no. 6, pp. 2373-2379, 2015. https://doi.org/10.3233/IFS-151936

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({
    ...     "Transactions": [["a.L", "a.M", "b.M", "b.H", "c.L"],
    ...                      ["a.L", "a.M", "b.M", "b.H", "c.L", "c.M"],
    ...                      ["a.L", "a.M", "c.L", "c.M"],
    ...                      ["b.M", "b.H", "c.L"],
    ...                      ["a.L", "a.M", "b.M", "c.L", "c.M"]],
    ...     "fuzzyValues": [[0.8, 0.2, 0.6, 0.4, 1.0],
    ...                     [0.6, 0.4, 0.2, 0.8, 0.4, 0.6],
    ...                     [0.8, 0.2, 0.6, 0.4],
    ...                     [0.4, 0.6, 1.0],
    ...                     [0.4, 0.6, 1.0, 0.8, 0.2]]})
    >>> from PAMI.fuzzyFrequentPattern.basic.FFIMiner import FFIMiner
    >>> miner = FFIMiner(db, minSup=1)
    >>> miner.mine()
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, round(support, 2))
    ('a.L',) 2.6
    ('a.L', 'b.M') 1.2
    ('b.M',) 2.2
    ('c.L',) 3.8
    ('c.L', 'a.L') 2.2
    ('c.L', 'a.L', 'b.M') 1.2
    ('c.L', 'b.M') 2.0

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("fuzzyFrequentPatterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (7, 2)

    From a terminal, the program reads ``inputFile``, mines it and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.fuzzyFrequentPattern.basic.FFIMiner inputFile outputFile minSup [sep]
    """

    _startTime = float()
    _endTime = float()
    _minSup = str()
    _iFile = " "
    _oFile = " "
    _fuzFile = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _sep = "\t"

    @_renamedParameters(k='numRegions')
    def __init__(self, iFile: str, minSup: float, sep: str = "\t", numRegions: int = 1) -> None:
        super().__init__(iFile, minSup, sep)
        self._Database = None
        self._startTime = 0
        self._endTime = 0
        self._dbLen = 0
        self._minSup = minSup
        self._minSupInput = minSup
        self._iFile = iFile
        self._sep = sep
        self._k = numRegions
        self._finalPatterns = {}
        self._memoryUSS = 0
        self._memoryRSS = 0

    def _creatingItemsets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._transactions, self._fuzzyValues, self._Database = [], [], []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'FFIMiner', 'fuzzy')
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                self._transactions = self._iFile['Transactions'].tolist()
            if 'fuzzyValues' in i:
                self._fuzzyValues = self._iFile['fuzzyValues'].tolist()
            # print(self.Database)
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    if not line.strip():
                        continue
                    line = line.decode("utf-8")
                    line = line.split("\n")[0]
                    parts = line.split(":")
                    parts[0] = parts[0].strip()
                    parts[1] = parts[1].strip()
                    items = parts[0].split(self._sep)
                    quantities = parts[1].split(self._sep)
                    self._transactions.append([x for x in items])
                    self._fuzzyValues.append([float(x) for x in quantities])
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            if not line.strip():
                                continue
                            line = line.split("\n")[0]
                            parts = line.split(":")
                            parts[0] = parts[0].strip()
                            parts[1] = parts[1].strip()
                            items = parts[0].split(self._sep)
                            quantities = parts[1].split(self._sep)
                            self._transactions.append([x for x in items])
                            self._fuzzyValues.append([float(x) for x in quantities])
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of fuzzy frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def _convert(self, value) -> Union[int, float]:
        """
        To convert the given user specified value

        :param value: user specified value
        :type value: int or float or str
        :return: converted value
        :rtype: int or float
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (self._dbLen * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (self._dbLen * value)
            else:
                value = int(value)
        return value

    @staticmethod
    def _baseItem(label):
        """Return the item of a fuzzy item label, the part before its last ``.``."""
        return label.rsplit('.', 1)[0] if '.' in label else label

    def dfs(self, cands):
        """Extend each candidate pattern depth-first and record the fuzzy frequent ones."""
        for i in range(len(cands)):
            newCands = []
            cand_i_db = self._Database[cands[i]]
            # remaining-maximum pruning of FFI-Miner: in every transaction, the degree of an extension of the pattern
            # is at most the largest degree of the fuzzy items that follow its last fuzzy item, so that the pattern
            # has no fuzzy frequent extension if these resting values sum to less than minSup
            resting = self._resting[cands[i][-1]]
            if sum(resting.get(t, 0) for t in cand_i_db) < self._threshold.lower:
                continue
            cand_i_keys = cand_i_db.keys()
            baseItems = {self._baseItem(label) for label in cands[i]}
            for j in range(i + 1, len(cands)):
                if self._baseItem(cands[j][-1]) in baseItems:
                    # a pattern holds at most one region of an item
                    continue
                cand_j_db = self._Database[cands[j]]
                self._recordCandidate(cands[i] + (cands[j][-1],))
                keys = cand_i_keys & cand_j_db.keys()
                if not keys:
                    continue
                newCand = cands[i] + (cands[j][-1],)
                newCandItems = {k: cand_i_db[k] if cand_i_db[k] < cand_j_db[k] else cand_j_db[k] for k in keys}
                count, reached = self._threshold.reaches(sum(newCandItems.values()),
                                                         lambda: list(newCandItems.values()))
                if reached:
                    newCands.append(newCand)
                    self._finalPatterns[newCand] = count
                    self._Database[newCand] = newCandItems
            if len(newCands) > 1:
                self.dfs(newCands)
            for cand in newCands:
                del self._Database[cand]

    def mine(self):
        """Mine the complete set of fuzzy frequent patterns from the input database.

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
        items = {}
        self._creatingItemsets()

        self._dbLen = len(self._transactions)
        for lineNo, (transactions, fuzzyValues) in enumerate(zip(self._transactions, self._fuzzyValues)):
            for item, fuzzyValue in zip(transactions, fuzzyValues):
                item = (item,)
                if item not in items:
                    items[item] = {}
                items[item][lineNo] = fuzzyValue

        self._recordCandidates(items)
        def exactSums(labels):
            return {label: _ab._fs.exactSupport(list(items[label].values())) for label in labels}

        sums = {label: sum(degrees.values()) for label, degrees in items.items()}
        if self._k >= 1:
            # the default, 1, keeps the region of maximum scalar cardinality
            regions = _ab._rankedRegions(sums, self._k, self._dbLen, exactSums, lambda label: self._baseItem(label[0]))
            kept = {label for labels in regions.values() for label in labels}
            items = {label: degrees for label, degrees in items.items() if label in kept}

        self._minSup = self._convert(self._minSupInput)
        self._threshold = _ab._ExactMinSup(self._minSupInput, self._minSup, self._dbLen)

        supports = {}
        for label, degrees in items.items():
            support, reached = self._threshold.reaches(sums[label], lambda: list(degrees.values()))
            if reached:
                supports[label] = support
        self._Database = {k:v for k,v in items.items() if k in supports}
        self._Database = {k:v for k,v in sorted(self._Database.items(), key=lambda x: sum(x[1].values()), reverse=True)}

        self._finalPatterns = supports.copy()

        cands = list(self._Database.keys())
        # the resting value of a fuzzy item in a transaction: the largest degree of the fuzzy items of the
        # transaction that follow it in the order of the search (0 if none follows)
        self._resting = {cand[0]: {} for cand in cands}
        position = {cand[0]: index for index, cand in enumerate(cands)}
        for lineNo, (transaction, fuzzyValues) in enumerate(zip(self._transactions, self._fuzzyValues)):
            present = sorted((position[item], fuzzyValue) for item, fuzzyValue in zip(transaction, fuzzyValues)
                             if item in position)
            largest = 0
            for index, fuzzyValue in reversed(present):
                self._resting[cands[index][0]][lineNo] = largest
                largest = max(largest, fuzzyValue)
        self.dfs(cands)

        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss


    def getPatternsAsDataFrame(self) -> _ab._pd.DataFrame:
        """Return the fuzzy frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by ``sep``) and ``Support``:

            * ``Support`` (float) -- fuzzy support of the pattern
        """

        # dataFrame = {}
        # data = []
        # for a, b in self._finalPatterns.items():
        #     data.append([a.replace('\t', ' '), b])
        #     dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        # dataFrame = _fp._pd.DataFrame(list([[" ".join(x), y] for x,y in self._finalPatterns.items()]), columns=['Patterns', 'Support'])
        dataFrame = _ab._pd.DataFrame(list([[self._sep.join(x), y] for x, y in self._finalPatterns.items()]), columns=['Patterns', 'Support'])
        return dataFrame

    def getPatterns(self) -> dict:
        """Return the fuzzy frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the labels of the fuzzy items of the pattern) to the support of the pattern (float).
        """
        return self._finalPatterns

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

    def save(self, outFile, fileFormat="csv") -> None:
        """Write the fuzzy frequent patterns to a file.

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
        # self._oFile = outFile
        # writer = open(self._oFile, 'w+')
        # for x, y in self._finalPatterns.items():
        #     patternsAndSupport = x.strip() + ":" + str(y)
        #     writer.write("%s \n" % patternsAndSupport)
        with open(outFile, 'w') as f:
            for x, y in self._finalPatterns.items():
                x = "\t".join(x)
                f.write(f"{x}:{y}\n")

    def printResults(self) -> None:
        """Print the number of fuzzy frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Fuzzy Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = FFIMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = FFIMiner(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Fuzzy-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.fuzzyFrequentPattern.basic.FFIMiner inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
