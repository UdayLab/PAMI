"""MFFIMiner: multiple fuzzy frequent pattern mining in fuzzy transactional databases.

The algorithm is implemented by the class :class:`MFFIMiner`.
"""

__copyright__ = """
Copyright (C) 2026 Rage Uday Kiran

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.
"""

import math
from deprecated import deprecated
from PAMI.fuzzyFrequentPattern.basic import abstract as _ab
from PAMI import _databaseIO as _dbIO


class _FuzzyList:
    def __init__(self, pattern, elements):
        self.pattern = pattern
        self.elements = elements
        self.support = math.fsum(element[1] for element in elements)
        self.resting = math.fsum(element[2] for element in elements)


from PAMI._candidatePatterns import CandidatePatternsMixin


class MFFIMiner(CandidatePatternsMixin, _ab._fuzzyFrequentPatterns):
    r"""Multiple fuzzy frequent pattern mining with the MFFI-Miner algorithm.

    MFFI-Miner [1]_ discovers the complete set of multiple fuzzy frequent patterns in a fuzzy transactional database.
    Unlike :class:`FFIMiner`, which keeps one representative region per item, it keeps every fuzzy region of every item,
    so that a pattern may contain, for example, the low region of one item and the high region of another; a pattern
    contains at most one region of each item. The search is depth-first over sparse fuzzy lists and prunes the
    extensions with the resting fuzzy values.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input fuzzy transactional database, whose membership degrees are given: the name or URL of a file, or a data
        frame. Each line of a text file is one transaction, written as ``labels:degrees``: the fuzzy items (labels
        ``item.region``, such as ``milk.L``) separated by ``sep``, a colon, and their membership degrees in the same
        order, separated by ``sep``. A data frame has the columns ``Transactions`` (lists of labels) and
        ``fuzzyValues`` (lists of degrees). Strings in a data frame are split at ``sep``. A degree outside [0, 1],
        two equal labels in a transaction, or a line without exactly one colon raise ValueError.
    minSup : int, float or str
        Minimum fuzzy support (minSup). An int is a sum of membership degrees, and a float in (0, 1] is a proportion
        of the number of transactions. A str is read as a float if it contains ``.`` or ``e`` and as an int
        otherwise. A value that is not positive, or a float greater than 1, raises ValueError.
    sep : str, default='\t'
        Separator of the labels and of the degrees in a line, and of the items of a pattern in the output; an empty
        separator raises ValueError.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    FFIMiner : One representative region per item.
    cuMFFIMiner : Level-wise GPU version.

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
    fuzzy support is below minSup can reach minSup. Every region with a fuzzy support of at least minSup is kept; the
    label of a fuzzy item is split at its last ``.`` into the item and the region, and a pattern never contains two
    regions of one item.

    The fuzzy items that reach minSup are sorted in ascending order of fuzzy support. The fuzzy list of an item holds,
    for every transaction, the degree of the item and its resting value, the largest degree of a later item of the
    transaction. The search is depth-first; the fuzzy list of an extension is the join of two fuzzy lists on the
    transactions, with the minimum degree and the resting value of the appended item. A pattern is extended only if the
    sum of its resting values reaches minSup, since this sum bounds the fuzzy support of every extension. The keys of
    :meth:`getPatterns` are sorted tuples.

    The running example of the fuzzy families has five transactions over the items a, b and c with the regions L, M and
    H; it is the fuzzified form of the quantitative database of
    :class:`~PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth.FCPGrowth`. Its fuzzy supports are 2.6 (a.L), 1.4 (a.M), 2.2
    (b.M), 1.8 (b.H), 3.8 (c.L) and 1.2 (c.M).

    References
    ----------
    .. [1] J. C.-W. Lin, T. Li, P. Fournier-Viger, T.-P. Hong, J. M.-T. Wu and J. Zhan, "Efficient mining of multiple
       fuzzy frequent itemsets," *International Journal of Fuzzy Systems*, vol. 19, no. 4, pp. 1032-1040, 2017.
       https://doi.org/10.1007/s40815-016-0246-1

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
    >>> from PAMI.fuzzyFrequentPattern.basic.MFFIMiner import MFFIMiner
    >>> miner = MFFIMiner(db, minSup=1)
    >>> miner.mine()
    Multiple fuzzy frequent patterns were generated successfully using MFFIMiner algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, round(support, 2))
    ('a.L',) 2.6
    ('a.L', 'b.H') 1.0
    ('a.L', 'b.M') 1.2
    ('a.L', 'b.M', 'c.L') 1.2
    ('a.L', 'c.L') 2.2
    ('a.L', 'c.M') 1.2
    ('a.M',) 1.4
    ('a.M', 'b.M') 1.0
    ('a.M', 'b.M', 'c.L') 1.0
    ('a.M', 'c.L') 1.4
    ('b.H',) 1.8
    ('b.H', 'c.L') 1.4
    ('b.M',) 2.2
    ('b.M', 'c.L') 2.0
    ('c.L',) 3.8
    ('c.M',) 1.2

    >>> miner.getPatternsAsDataFrame().shape
    (16, 2)

    From a terminal, the program reads ``inputFile``, mines it and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.fuzzyFrequentPattern.basic.MFFIMiner inputFile outputFile minSup [sep]
    """

    def __init__(self, iFile, minSup, sep='\t'):
        super().__init__(iFile, minSup, sep)
        if not isinstance(sep, str) or not sep:
            raise ValueError('sep must be a non-empty string')
        self._transactions = []
        self._fuzzyValues = []
        self._dbLen = 0

    def _creatingItemSets(self):
        self._transactions = []
        self._fuzzyValues = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            if not {'Transactions', 'fuzzyValues'}.issubset(self._iFile.columns):
                raise ValueError('DataFrame must contain Transactions and fuzzyValues')
            rows = zip(self._iFile['Transactions'], self._iFile['fuzzyValues'])
            for row, (items, values) in enumerate(rows, 1):
                if isinstance(items, str):
                    items = items.split(self._sep) if items.strip() else []
                if isinstance(values, str):
                    values = values.split(self._sep) if values.strip() else []
                self._addTransaction(items, values, row)
        else:
            source = (_dbIO.openUrl(self._iFile, self._sep) if _ab._validators.url(self._iFile)
                      else _dbIO.openDatabase(self._iFile, self._sep))
            with source:
                for row, line in enumerate(source, 1):
                    if isinstance(line, bytes):
                        line = line.decode('utf-8')
                    if not line.strip():
                        continue
                    parts = line.strip().split(':')
                    if len(parts) != 2:
                        raise ValueError(f'Row {row}: expected items:memberships')
                    items = parts[0].strip().split(self._sep) if parts[0].strip() else []
                    values = parts[1].strip().split(self._sep) if parts[1].strip() else []
                    self._addTransaction(items, values, row)

    def _addTransaction(self, items, values, row):
        items = list(items)
        values = list(values)
        if len(items) != len(values):
            raise ValueError(f'Row {row}: items and memberships must have the same length')
        if any(not isinstance(item, str) or not item.strip() for item in items):
            raise ValueError(f'Row {row}: item labels must be non-empty strings')
        items = [item.strip() for item in items]
        if len(set(items)) != len(items):
            raise ValueError(f'Row {row}: duplicate fuzzy item labels')
        values = [float(value) for value in values]
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
            raise ValueError(f'Row {row}: memberships must be finite values between 0 and 1')
        self._transactions.append(items)
        self._fuzzyValues.append(values)

    def _convert(self, value):
        if isinstance(value, str):
            value = float(value) if any(c in value.lower() for c in '.e') else int(value)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError('minSup must be an integer count or float proportion')
        if not math.isfinite(value) or value <= 0:
            raise ValueError('minSup must be positive and finite')
        if isinstance(value, float):
            if value > 1:
                raise ValueError('A float minSup must be a proportion no greater than 1')
            return value * self._dbLen
        return value

    def _baseItem(self, label):
        return label.rsplit('.', 1)[0] if '.' in label else label

    def _buildFuzzyLists(self, minSup):
        values = {}
        for transaction, memberships in zip(self._transactions, self._fuzzyValues):
            for item, value in zip(transaction, memberships):
                values.setdefault(item, []).append(value)
        self._recordCandidates((item,) for item in values)
        supports = {item: math.fsum(memberships) for item, memberships in values.items()}
        labels = sorted((item for item in supports if supports[item] >= minSup),
                        key=lambda item: (supports[item], item))
        rank = {item: index for index, item in enumerate(labels)}
        elements = {item: [] for item in labels}
        for tid, (transaction, memberships) in enumerate(zip(self._transactions, self._fuzzyValues)):
            entries = sorted(((item, value) for item, value in zip(transaction, memberships)
                              if item in rank and value > 0), key=lambda entry: rank[entry[0]])
            resting = 0.0
            for item, value in reversed(entries):
                elements[item].append((tid, value, resting))
                resting = max(resting, value)
        return [_FuzzyList((item,), elements[item]) for item in labels]

    def _construct(self, left, right):
        if self._baseItem(left.pattern[-1]) == self._baseItem(right.pattern[-1]):
            return None
        elements = []
        i = j = 0
        while i < len(left.elements) and j < len(right.elements):
            tidA, valueA, _ = left.elements[i]
            tidB, valueB, restingB = right.elements[j]
            if tidA < tidB:
                i += 1
            elif tidA > tidB:
                j += 1
            else:
                elements.append((tidA, min(valueA, valueB), restingB))
                i += 1
                j += 1
        self._recordCandidate(tuple(sorted(left.pattern + (right.pattern[-1],))))
        return _FuzzyList(left.pattern + (right.pattern[-1],), elements)

    def _mineFuzzyLists(self, fuzzyLists, minSup):
        for index, current in enumerate(fuzzyLists):
            if current.support < minSup:
                continue
            self._finalPatterns[tuple(sorted(current.pattern))] = current.support
            if current.resting < minSup:
                continue
            extensions = []
            for nextIndex in range(index + 1, len(fuzzyLists)):
                joined = self._construct(current, fuzzyLists[nextIndex])
                if joined is not None and joined.support >= minSup:
                    extensions.append(joined)
            if extensions:
                self._mineFuzzyLists(extensions, minSup)

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()'.")
    def startMine(self):
        """Mine the complete set of fuzzy frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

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
        self._finalPatterns = {}
        self._creatingItemSets()
        self._dbLen = len(self._transactions)
        minSup = self._convert(self._minSup)
        fuzzyLists = self._buildFuzzyLists(minSup)
        self._mineFuzzyLists(fuzzyLists, minSup)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print('Multiple fuzzy frequent patterns were generated successfully using MFFIMiner algorithm')

    def getPatterns(self):
        """Return the fuzzy frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the labels of the fuzzy items of the pattern) to the support of the pattern (float).
        """
        return self._finalPatterns

    def getPatternsAsDataFrame(self):
        """Return the fuzzy frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by ``sep``) and ``Support``:

            * ``Support`` (float) -- fuzzy support of the pattern
        """
        return _ab._pd.DataFrame([(self._sep.join(pattern), support)
                                 for pattern, support in self._finalPatterns.items()],
                                columns=['Patterns', 'Support'])

    def save(self, outFile, fileFormat="csv"):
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
        self._oFile = outFile
        with open(outFile, 'w', encoding='utf-8') as writer:
            for pattern, support in self._finalPatterns.items():
                writer.write(f'{self._sep.join(pattern)}:{support}\n')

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

    def printResults(self):
        """Print the number of fuzzy frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print('Total number of Multiple Fuzzy Frequent Patterns:', len(self.getPatterns()))
        print('Total Memory in USS:', self.getMemoryUSS())
        print('Total Memory in RSS:', self.getMemoryRSS())
        print('Total ExecutionTime in s:', self.getRuntime())


if __name__ == '__main__':
    if len(_ab._sys.argv) in (4, 5):
        sep = _ab._sys.argv[4] if len(_ab._sys.argv) == 5 else '\t'
        obj = MFFIMiner(_ab._sys.argv[1], _ab._sys.argv[3], sep)
        obj.mine()
        obj.save(_ab._sys.argv[2])
        obj.printResults()
    else:
        print('Usage: python -m PAMI.fuzzyFrequentPattern.basic.MFFIMiner inputFile outputFile minSup [sep]')
        _ab._sys.exit(1)
