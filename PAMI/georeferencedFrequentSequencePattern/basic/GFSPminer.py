"""GFSPminer: geo-referenced frequent sequential pattern mining in sequence databases.

The algorithm is implemented by the class :class:`GFSPminer`.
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

from PAMI.georeferencedFrequentSequencePattern.basic import abstract as _ab
import sys
from deprecated import deprecated

sys.setrecursionlimit(10000)


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class GFSPminer(CandidatePatternsMixin, _ab._GeorefarencedFequentialPatterns):
    r"""Geo-referenced frequent sequential pattern mining with the GFSP-Miner algorithm.

    GFSP-Miner [1]_ discovers the complete set of geo-referenced frequent sequential patterns in a sequence
    database whose items are locations: the sequences of itemsets that occur in at least minSup sequences and
    whose distinct items are pairwise neighbours. It extends SPADE, which grows patterns over a vertical layout of
    the database, by extending a pattern only with items that are neighbours of all its items, which removes the
    candidates with non-neighbouring items before their support is counted.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input sequence database: the name or URL of a text file in which every line is a sequence, or a data frame.
        In a line every itemset is closed by ``-1`` and the sequence by ``-2``, and the items of an itemset are
        separated by white space, so that an item cannot contain white space or be the token ``-1`` or ``-2``. A data
        frame has a column ``Transactions``: without a column ``tid`` every row is a sequence (a str in the format of
        a line, or a list of itemsets); with a column ``tid`` every row is one itemset (a list of items or a str of
        items separated by white space), and the rows with the same ``tid`` form a sequence in the order of the rows.
    nFile : str, os.PathLike or pandas.DataFrame
        Neighbourhood file: the name or URL of a text file in which every line holds an item followed by its
        neighbours, separated by ``sep``, or a data frame with the columns ``items`` and ``Neighbours`` (a list of the
        neighbours of the item in every row).
    minSup : int, float or str
        Minimum support (minSup). An int is a number of sequences, and a float in (0, 1] is a proportion of the
        number of sequences. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of the neighbourhood file.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("GFSPminer", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``item<sep>neighbour<sep>...``.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    spatialPrefixSpan : Pattern growth over projected databases.
    FSPGrowth : Geo-referenced frequent patterns in transactional databases.

    Notes
    -----
    Let :math:`I` be a set of items (locations), and let a sequence database :math:`SDB` be a list of sequences, each an
    ordered list of itemsets :math:`\langle s_1, s_2, \dots, s_m \rangle` with :math:`s_j \subseteq I`. A sequence
    :math:`\alpha = \langle a_1, \dots, a_k \rangle` is contained in :math:`s` if there are indices
    :math:`j_1 < j_2 < \dots < j_k` with :math:`a_l \subseteq s_{j_l}` for every :math:`l`. The support of
    :math:`\alpha`, :math:`sup(\alpha)`, is the number of sequences of :math:`SDB` that contain :math:`\alpha`. Given the
    neighbours :math:`N(i)` of every item, :math:`\alpha` is a geo-referenced frequent sequential pattern if
    :math:`sup(\alpha) \geq minSup` and its distinct items are pairwise neighbours.

    Two items are neighbours only if each lists the other in the neighbourhood file (mutual rule), as the definition
    requires. A pattern is stored as the string form of a tuple
    in which every itemset (with its items in sorted order) is followed by ``-1``; for example
    ``"('a', -1, 'c', 'd', -1)"`` is the sequence ``(a)(c d)``.

    The complete program was written by Shota Suzuki under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    The miner performs the depth-first search of SPADE over the vertical layout of the database and restricts every
    extension to the items that keep the distinct items of the pattern pairwise neighbours. The algorithm has the
    following steps.

    1. *Id-lists.* One scan of the database builds the id-list of every item, which maps every sequence that contains
       the item to the positions of the itemsets that contain it. Every distinct item is a candidate; the items that
       occur in at least minSup sequences are the frequent items, which are reported and sorted by name.
    2. *Admissible items.* For a pattern :math:`\alpha` with the set of distinct items :math:`D`, an item :math:`i` is
       admissible if :math:`i \in D` or :math:`i \in N(x)` for every :math:`x \in D`. Only admissible frequent items are
       used for the extensions of :math:`\alpha`.
    3. *Sequence extension.* For every admissible item :math:`i`, the pattern :math:`\alpha` followed by the itemset
       :math:`(i)` is a candidate. In every sequence in which :math:`\alpha` occurs, its end positions are the positions
       of :math:`i` after the first end position of :math:`\alpha`; its support is the number of sequences with at least
       one such position.
    4. *Itemset extension.* For every admissible item :math:`i` that follows the items of the last itemset of
       :math:`\alpha` in sorted order, the pattern whose last itemset is extended by :math:`i` is a candidate; its end
       positions are the end positions of :math:`\alpha` at which :math:`i` also occurs.
    5. *Recursion.* Every candidate whose support reaches minSup is reported and extended recursively with the
       positions computed in step 3 or 4.

    *Pruning.* Since the support of a sequence is anti-monotone with respect to containment, an infrequent candidate has
    no frequent extension, so that its branch is not explored. Since every distinct item of an extension is admissible,
    the distinct items of every generated pattern are pairwise neighbours, and a pattern that violates the neighbourhood
    constraint is never generated, which implies that it is never counted.

    *Invariant.* For every pattern of the search and every sequence that contains it, the stored positions are exactly
    the positions at which an occurrence of the pattern can end; the first of them is the earliest end, which is the
    position after which a sequence extension must occur.

    *Termination.* A branch ends when no admissible extension is frequent.

    *Running example* (the database and neighbourhood of the Examples, minSup = 2). The supports of the items are a 4,
    b 3, c 4 and d 3. From (a), the sequence extensions (a)(c) and (a)(d) are frequent with support 3, whereas (a)(b)
    occurs in one sequence and the itemset extensions (a b) and (a c) in one each. From (b), d is not admissible, since
    b and d are not neighbours; hence (b)(d), which occurs in two sequences, is never generated. The search counts the
    four items and 36 extensions, so :meth:`getNumberOfCandidates` returns 40, and nine patterns are reported.

    References
    ----------
    .. [1] S. Suzuki and R. U. Kiran, "Towards efficient discovery of spatially interesting patterns in
       geo-referenced sequential databases," in *Proc. 35th International Conference on Scientific and
       Statistical Database Management (SSDBM)*, 2023, pp. 1-11. https://doi.org/10.1145/3603719.3603743

    Examples
    --------
    The running example has four sequences over four locations ``a``, ``b``, ``c`` and ``d``; since the items of an
    itemset are separated by white space, the location names of a sequence file cannot contain spaces, and letters
    are used instead of ``Point(x y)``. Every itemset is closed by ``-1`` and every sequence by ``-2``. The locations
    ``b`` and ``d`` are the only pair that are not neighbours, so that ``(b)(d)``, which occurs in two sequences, is
    not a pattern at minSup = 2.

    >>> with open("geoSequences.txt", "w") as f:
    ...     _ = f.write("a -1 b c -1 d -1 -2\n"
    ...                 "a b -1 c -1 -2\n"
    ...                 "a -1 c -1 d -1 -2\n"
    ...                 "b -1 a c -1 d -1 -2\n")
    >>> neighbours = {"a": ["b", "c", "d"], "b": ["a", "c"], "c": ["a", "b", "d"], "d": ["a", "c"]}
    >>> with open("geoSequenceNeighbours.txt", "w") as f:
    ...     for item, near in neighbours.items():
    ...         _ = f.write("\t".join([item] + near) + "\n")
    >>> from PAMI.georeferencedFrequentSequencePattern.basic.GFSPminer import GFSPminer
    >>> miner = GFSPminer("geoSequences.txt", "geoSequenceNeighbours.txt", minSup=2)
    >>> miner.mine()
    Frequent patterns were generated successfully using GFSPMiner algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    ('a', -1) 4
    ('a', -1, 'c', -1) 3
    ('a', -1, 'c', -1, 'd', -1) 2
    ('a', -1, 'd', -1) 3
    ('b', -1) 3
    ('b', -1, 'c', -1) 2
    ('c', -1) 4
    ('c', -1, 'd', -1) 3
    ('d', -1) 3

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("geoSequentialPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (9, 2)

    From a terminal, the program reads ``inputFile`` and ``neighbourFile``, mines them with ``minSup`` and writes the
    patterns to ``outputFile``; the optional ``sep`` is the separator of the neighbourhood file:

    .. code-block:: console

       $ python -m PAMI.georeferencedFrequentSequencePattern.basic.GFSPminer inputFile outputFile neighbourFile minSup [sep]
    """

    _minSup = float()
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _nFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()

    def __init__(self, iFile, nFile, minSup, sep="\t"):
        super().__init__(iFile, nFile, minSup, sep)
        self._minSupInput = minSup  # the user's value, converted again at every call of mine()
        self._Database = []
        self._NeighboursMap = {}
        self._finalPatterns = {}

    @staticmethod
    def _parseSequence(line):
        """
        Parse one line of a sequence file: the itemsets are closed by ``-1`` and the sequence by ``-2``, and the
        items of an itemset are separated by white space.

        :param line: one line of the sequence file
        :type line: str
        :return: the sequence, a list of itemsets (each a sorted list of distinct items)
        :rtype: list
        """
        sequence, itemset = [], []
        for token in line.split():
            if token == '-1':
                if itemset:
                    sequence.append(sorted(set(itemset)))
                itemset = []
            elif token == '-2':
                break
            else:
                itemset.append(token)
        if itemset:
            sequence.append(sorted(set(itemset)))
        return sequence

    @staticmethod
    def _toItemset(value):
        """
        Convert one value of a data frame into an itemset: a str holds items separated by white space.
        """
        if isinstance(value, str):
            return sorted(set(value.split()))
        if isinstance(value, (list, tuple, set, frozenset)):
            return sorted(set(str(x) for x in value))
        return [str(value)]

    def _creatingItemSets(self):
        """
        Storing the complete sequences of the database/input file in a database variable
        """
        self._Database = []

        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, type(self).__name__, 'sequence', columns=(('Transactions', 'Patterns'),))
            if self._iFile.empty:
                print("its empty..")
            columns = self._iFile.columns.values.tolist()
            values = []
            if 'Transactions' in columns:
                values = self._iFile['Transactions'].tolist()
            elif 'Patterns' in columns:
                values = self._iFile['Patterns'].tolist()
            if 'tid' in columns:
                # one row per itemset: the rows with the same tid form a sequence, in the order of the rows
                sequences = {}
                for tid, value in zip(self._iFile['tid'].tolist(), values):
                    itemset = self._toItemset(value)
                    if itemset:
                        sequences.setdefault(tid, []).append(itemset)
                self._Database = list(sequences.values())
            else:
                # one row per sequence: a str in the format of a line of the file, or a list of itemsets
                for value in values:
                    if isinstance(value, str):
                        sequence = self._parseSequence(value)
                    else:
                        sequence = [self._toItemset(x) for x in value]
                        sequence = [x for x in sequence if x]
                    if sequence:
                        self._Database.append(sequence)
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    sequence = self._parseSequence(line.decode("utf-8"))
                    if sequence:
                        self._Database.append(sequence)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            sequence = self._parseSequence(line)
                            if sequence:
                                self._Database.append(sequence)
                except IOError:
                    raise

    def _convert(self, value):
        """
        To convert the user specified minSup value

        :param value: user specified minSup value
        :type value: int or float or str
        :return: converted type
        :rtype: float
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

    def _mapNeighbours(self):
        """
        A function to map items to their Neighbours. Two items are neighbours only if each lists the other, as the
        model requires that the distinct items of a pattern are neighbours of each other.
        """
        listed = {}
        if isinstance(self._nFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._nFile, type(self).__name__, 'neighbourhood',
                               columns=(('items', 'item', 'Items', 'Item'), 'Neighbours'), argument='nFile')
            data, items = [], []
            if self._nFile.empty:
                print("its empty..")
            i = self._nFile.columns.values.tolist()
            itemColumn = next((c for c in ('items', 'item', 'Items', 'Item') if c in i), None)
            if itemColumn is not None:
                items = self._nFile[itemColumn].tolist()
            if 'Neighbours' in i:
                data = self._nFile['Neighbours'].tolist()
            for k in range(min(len(items), len(data))):
                near = data[k].split(self._sep) if isinstance(data[k], str) else data[k]
                listed[str(items[k]).strip()] = {str(x).strip() for x in near if str(x).strip()}
        if isinstance(self._nFile, str):
            if _ab._validators.url(self._nFile):
                lines = [line.decode("utf-8") for line in _dbIO.openUrl(self._nFile, self._sep)]
            else:
                try:
                    with _dbIO.openDatabase(self._nFile, self._sep) as f:
                        lines = list(f)
                except IOError:
                    raise
            for line in lines:
                temp = [i.strip() for i in line.split(self._sep)]
                temp = [x for x in temp if x]
                if temp:
                    listed[temp[0]] = set(temp[1:])
        self._NeighboursMap = {item: {y for y in near if item in listed.get(y, ())} for item, near in listed.items()}

    @staticmethod
    def _flatten(pattern):
        """
        Write a pattern (a tuple of itemsets) as a tuple of its items in which ``-1`` closes every itemset.
        """
        flat = []
        for itemset in pattern:
            flat.extend(itemset)
            flat.append(-1)
        return tuple(flat)

    def _store(self, pattern, support):
        """
        Store a pattern under the string form of its flat tuple, e.g. "('a', -1, 'c', 'd', -1)".
        """
        self._finalPatterns[str(self._flatten(pattern))] = support

    def _extend(self, pattern, items, positions):
        """
        Extend a pattern depth-first by every frequent item that is one of its items or a neighbour of each of them.

        :param pattern: the pattern, a tuple of itemsets (tuples of items in sorted order)
        :type pattern: tuple
        :param items: the distinct items of the pattern
        :type items: set
        :param positions: maps every sequence that contains the pattern to the sorted positions of the itemsets
                          at which an occurrence of the pattern can end
        :type positions: dict
        """
        candidates = [i for i in self._frequentItems
                      if i in items or all(i in self._NeighboursMap.get(x, ()) for x in items)]
        last = pattern[-1]
        for item in candidates:
            # sequence extension: the item in a new itemset after the first end of the pattern
            itemPositions = self._idList[item]
            newPositions = {}
            for sid, ends in positions.items():
                other = itemPositions.get(sid)
                if other:
                    later = [p for p in other if p > ends[0]]
                    if later:
                        newPositions[sid] = later
            newPattern = pattern + ((item,),)
            self._recordCandidate(self._flatten(newPattern))
            if len(newPositions) >= self._minSup:
                self._store(newPattern, len(newPositions))
                self._extend(newPattern, items | {item}, newPositions)
        for item in candidates:
            # itemset extension: the item added to the last itemset (items in sorted order)
            if item <= last[-1]:
                continue
            itemPositions = self._idList[item]
            newPositions = {}
            for sid, ends in positions.items():
                other = itemPositions.get(sid)
                if other:
                    other = set(other)
                    common = [p for p in ends if p in other]
                    if common:
                        newPositions[sid] = common
            newPattern = pattern[:-1] + (last + (item,),)
            self._recordCandidate(self._flatten(newPattern))
            if len(newPositions) >= self._minSup:
                self._store(newPattern, len(newPositions))
                self._extend(newPattern, items | {item}, newPositions)

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of geo-referenced frequent sequential patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of geo-referenced frequent sequential patterns from the input database.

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
        self._Database = []
        self._finalPatterns = {}
        self._startTime = _ab._time.time()
        self._creatingItemSets()
        self._mapNeighbours()
        self._minSup = self._convert(self._minSupInput)
        # vertical layout: every item with the positions of the itemsets that contain it, per sequence
        self._idList = {}
        for sid, sequence in enumerate(self._Database):
            for position, itemset in enumerate(sequence):
                for item in itemset:
                    self._idList.setdefault(item, {}).setdefault(sid, []).append(position)
        self._recordCandidates((item, -1) for item in self._idList)
        self._frequentItems = sorted(i for i in self._idList if len(self._idList[i]) >= self._minSup)
        for item in self._frequentItems:
            self._store(((item,),), len(self._idList[item]))
            self._extend(((item,),), {item}, self._idList[item])
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using GFSPMiner algorithm")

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
        """Return the geo-referenced frequent sequential patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the key of :meth:`getPatterns`) and ``Support``:

            * ``Support`` (int) -- number of sequences that contain the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a, b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Write the geo-referenced frequent sequential patterns to a file.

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
                s1 = x + ":" + str(y)
                writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the geo-referenced frequent sequential patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the string form of a tuple of the items, in which ``-1`` closes each itemset) to the support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of geo-referenced frequent sequential patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = GFSPminer(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = GFSPminer(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        _Patterns = _ap.getPatterns()
        print("Total number of Frequent Patterns:", len(_Patterns))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: GFSPminer.py <inputFile> <outputFile> <neighbourFile> <minSup> [<separator>]")
        _ab._sys.exit(1)
