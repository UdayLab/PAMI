"""FuzzyCMine: coverage pattern mining in fuzzy transactional databases.

The algorithm is implemented by the class :class:`FuzzyCMine`.
"""

from fractions import Fraction
from time import perf_counter

import pandas as pd
import psutil

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI.coveragePattern.basic.abstract import _coveragePatterns
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


def _degree(value):
    degree = Fraction(str(value))
    if not 0 <= degree <= 1:
        raise ValueError("Memberships and thresholds must be in [0, 1]")
    return degree


class FuzzyCMine(CandidatePatternsMixin, _coveragePatterns):
    r"""Coverage pattern mining in fuzzy transactional databases with FuzzyCMine.

    FuzzyCMine extends the coverage model of CMine [1]_ to transactions in which every item carries a membership degree
    in [0, 1], e.g., the degree to which a quantity is *high*. Counts of transactions are replaced by sums of
    memberships: a transaction is covered by a pattern to the degree of the largest membership of its items, and the
    overlap of an item with a pattern is the sum, over the transactions, of the smaller of the two degrees. With
    memberships 0 and 1 only, the model reduces to that of CMine.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input fuzzy transactional database: the name of a local file, or a data frame with the columns
        ``Transactions`` and ``fuzzyValues``. Each line of a file is ``items:memberships``, with the items and the
        memberships each separated by ``sep``; a cell of a data frame holds a list or a string joined by ``sep``.
        Every membership is a number in [0, 1], one per distinct item of the line, and every line, including an
        empty one, counts as a transaction.
    minRF : float or str
        Minimum relative frequency (minRF), a proportion in (0, 1]: an item is kept if the sum of its memberships is
        at least minRF times the number of transactions.
    minCS : float or str
        Minimum fuzzy coverage support (minCS), a proportion in (0, 1] of the number of transactions.
    maxOR : float or str
        Maximum fuzzy overlap ratio (maxOR), a proportion in (0, 1].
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("FuzzyCMine", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries a membership in [0, 1].
       - ``minRF``: a number in (0, 1]; the sum of the memberships of an item is compared with minRF times the
         transactions.
       - ``minCS``: a number in (0, 1].
       - ``maxOR``: a number in (0, 1].
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    CMine : Coverage patterns over crisp transactions.
    CPPG : Pattern growth over projected databases.

    Notes
    -----
    Let :math:`\mu_t(i) \in [0, 1]` be the membership of an item :math:`i` in a transaction :math:`t` (0 if
    :math:`t` does not contain :math:`i`) and let :math:`n` be the number of transactions. The total membership of
    :math:`i` is :math:`M(i) = \sum_t \mu_t(i)`, and :math:`i` is a coverage item if :math:`M(i) \geq minRF \cdot n`.
    For a pattern :math:`X = \{i_1, \ldots, i_k\}` whose items are sorted by decreasing :math:`M`, let
    :math:`c_t(X) = \max_{j} \mu_t(i_j)`. The fuzzy coverage of :math:`X` is :math:`C(X) = \sum_t c_t(X)` and the
    fuzzy overlap ratio is

    .. math::

       OR(X) = \frac{\sum_t \min(c_t(\{i_1, \ldots, i_{k-1}\}), \mu_t(i_k))}{M(i_k)}.

    :math:`X` is a fuzzy coverage pattern if :math:`C(X) \geq minCS \cdot n` and :math:`OR(X) \leq maxOR`.
    Memberships and thresholds are converted to exact fractions, so that the comparisons are free of rounding errors,
    and a value outside [0, 1] raises :class:`ValueError`. Unlike the other coverage miners, an int threshold is also a proportion
    (0 or 1), not a number of transactions.

    How it works
    ------------
    FuzzyCMine performs the depth-first search of :class:`CMine`, in which the coverage set of a pattern is replaced by
    its fuzzy coverage vector, the map from every transaction :math:`t` to :math:`c_t(X)`. The algorithm has the
    following steps.

    1. *Membership columns.* One scan of the database stores, for every item, the positive memberships per transaction
       (a column) and their sum :math:`M(i)`. The items with :math:`M(i) < minRF \cdot n` are removed, and the remaining
       items are ordered by decreasing :math:`M`, ties broken by their first positive appearance.
    2. *Depth-first extension.* Starting from the empty pattern with the empty coverage vector, a pattern :math:`X` is
       extended by every item :math:`j` that follows its last item; every such extension, including the single items,
       is a candidate. The fuzzy overlap :math:`\sum_t \min(c_t(X), \mu_t(j))` is summed over the column of :math:`j`.
    3. *Pruning and coverage.* If the overlap exceeds :math:`maxOR \cdot M(j)`, the extension and its branch are
       discarded. Otherwise the coverage vector of :math:`X \cup \{j\}` is the elementwise maximum of the vector of
       :math:`X` and the column of :math:`j`; the extension is reported if the sum of this vector reaches
       :math:`minCS \cdot n`, and it is extended recursively with the items after :math:`j`.

    *Pruning.* As in CMine, an extension that violates maxOR is discarded together with its branch, so that every
    reported pattern satisfies maxOR for each of its sorted prefixes. The fuzzy coverage does not decrease when items are
    added, since :math:`c_t` is a maximum, which is why minCS decides only which visited patterns are reported. All
    comparisons are made with exact fractions.

    *Termination.* A branch ends when no later item remains or every extension violates maxOR.

    *Running example* (the database of the Examples, minRF = 0.2, minCS = 0.8, maxOR = 0.5, so that the minimum
    coverage is 4). The total memberships are bread 4.0, milk 2.5, butter 2.5 and jam 1.0, and all four items are kept in
    this order. bread alone has the coverage 4.0 and is reported. (bread, milk) and (bread, butter) have the overlap
    2.0 > :math:`0.5 \cdot 2.5`, whereas (bread, jam) has the overlap 0.5 and the coverage 4.5. (milk, butter) has the
    overlap 1.0 :math:`\leq 1.25` and the coverage 4.0, and its extension by jam overlaps by 1.0 > 0.5. (butter, jam)
    satisfies maxOR but covers only 3.5. The eleven extensions examined are the candidates, so
    :meth:`getNumberOfCandidates` returns 11, and bread, (bread, jam) and (milk, butter) are reported.

    References
    ----------
    .. [1] B. Sripada, P. K. Reddy and R. U. Kiran, "Coverage patterns for efficient banner advertisement placement," in *Proc. 20th International Conference Companion on World Wide Web (WWW)*, 2011,
       pp. 131-132. https://doi.org/10.1145/1963192.1963259

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({
    ...     "Transactions": [["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...                      ["bread", "milk", "jam"], ["bread", "butter", "milk"]],
    ...     "fuzzyValues": [[1.0, 0.5], [0.5, 1.0, 0.5], [1.0, 1.0],
    ...                     [0.5, 1.0, 1.0], [1.0, 0.5, 0.5]]})
    >>> from PAMI.coveragePattern.basic.FuzzyCMine import FuzzyCMine
    >>> miner = FuzzyCMine(db, minRF=0.2, minCS=0.8, maxOR=0.5)
    >>> miner.mine()
    Fuzzy coverage patterns were generated successfully using FuzzyCMine algorithm
    >>> for pattern, coverage in sorted(miner.getPatterns().items()):
    ...     print(pattern, coverage)
    ('bread',) 4.0
    ('bread', 'jam') 4.5
    ('milk', 'butter') 4.0
    >>> miner.getPatternsAsDataFrame().shape
    (3, 2)

    From a terminal, the arguments are read in the following order:

    .. code-block:: console

       $ python -m PAMI.coveragePattern.basic.FuzzyCMine inputFile outputFile minRF minCS maxOR [sep]
    """

    def _rows(self):
        """Yield the items and the memberships of each transaction of the input database."""
        if isinstance(self._iFile, pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'FuzzyCMine', 'fuzzy')
            # a cell holds a list, or a string of labels or memberships joined by sep, as the other miners read it
            for labels, values in self._iFile[['Transactions', 'fuzzyValues']].itertuples(
                index=False, name=None
            ):
                if isinstance(labels, str):
                    labels = [label for label in labels.split(self._sep) if label]
                if isinstance(values, str):
                    values = [value for value in values.split(self._sep) if value]
                yield labels, values
            return
        with _dbIO.openDatabase(self._iFile, self._sep) as source:
            for line in source:
                row = line.rstrip('\r\n')
                if row.strip() in ('', ':'):
                    yield [], []
                    continue
                labels, values = row.split(':')
                yield labels.split(self._sep), values.rstrip().split(self._sep)

    def mine(self):
        """Mine the complete set of fuzzy coverage patterns from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`.


        Raises
        ------
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        start = perf_counter()
        min_rf, min_cs, max_or = map(_degree, (self._minRF, self._minCS, self._maxOR))
        columns = {}
        size = 0
        for size, (labels, values) in enumerate(self._rows(), start=1):
            if len(labels) != len(values) or len(set(labels)) != len(labels):
                raise ValueError(f"Row {size} requires one membership per distinct label")
            for label, value in zip(labels, values):
                if not isinstance(label, str) or not label:
                    raise ValueError(f"Invalid item label on row {size}")
                membership = _degree(value)
                if membership:
                    columns.setdefault(label, {})[size] = membership

        totals = {item: sum(column.values()) for item, column in columns.items()}
        items = sorted((i for i in columns if totals[i] >= min_rf * size),
                       key=totals.get, reverse=True)
        min_mass = min_cs * size
        patterns = {}
        self._resetCandidatePatterns()

        def extend(prefix, covered, start_index):
            for index in range(start_index, len(items)):
                item = items[index]
                candidate = prefix + (item,)
                self._recordCandidate(candidate)
                column = columns[item]
                overlap = sum(min(covered.get(tid, 0), value)
                              for tid, value in column.items())
                if overlap > max_or * totals[item]:
                    continue
                union = covered.copy()
                for tid, value in column.items():
                    union[tid] = max(union.get(tid, 0), value)
                mass = sum(union.values())
                if mass >= min_mass:
                    patterns[candidate] = float(mass)
                extend(candidate, union, index + 1)

        extend((), {}, 0)
        self._finalPatterns = patterns
        self._endTime = perf_counter()
        self._startTime = start
        memory = psutil.Process().memory_full_info()
        self._memoryRSS, self._memoryUSS = memory.rss, memory.uss
        print("Fuzzy coverage patterns were generated successfully using FuzzyCMine algorithm")

    startMine = mine

    def getPatterns(self):
        """Return the fuzzy coverage patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern) to the coverage of the pattern (float).
        """
        return self._finalPatterns

    def getPatternsAsDataFrame(self):
        """Return the fuzzy coverage patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the pattern as a tuple of str) and ``Coverage`` (float), the fuzzy coverage of the
            pattern.
        """
        return pd.DataFrame(self._finalPatterns.items(), columns=['Patterns', 'Coverage'])

    @_renamedParameters('oFile')
    def save(self, outFile, fileFormat="csv"):
        """Write the fuzzy coverage patterns to a file.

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
        with open(outFile, 'w', encoding='utf-8') as output:
            for pattern, coverage in self._finalPatterns.items():
                output.write(f"{self._sep.join(pattern)}:{coverage}\n")

    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """
        return self._endTime - self._startTime

    def getMemoryRSS(self):
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """
        return self._memoryRSS

    def getMemoryUSS(self):
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """
        return self._memoryUSS

    def printResults(self):
        """Print the number of fuzzy coverage patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Fuzzy Coverage Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    import sys as _sys
    if len(_sys.argv) == 6 or len(_sys.argv) == 7:
        if len(_sys.argv) == 7:
            _ap = FuzzyCMine(_sys.argv[1], _sys.argv[3], _sys.argv[4], _sys.argv[5], _sys.argv[6])
        else:
            _ap = FuzzyCMine(_sys.argv[1], _sys.argv[3], _sys.argv[4], _sys.argv[5])
        _ap.mine()
        print("Total number of Fuzzy Coverage Patterns:", len(_ap.getPatterns()))
        _ap.save(_sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.coveragePattern.basic.FuzzyCMine inputFile outputFile minRF minCS maxOR [sep]")
        _sys.exit(1)
