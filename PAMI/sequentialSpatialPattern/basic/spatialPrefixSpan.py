"""spatialPrefixSpan: geo-referenced frequent sequential pattern mining in sequence databases.

The algorithm is implemented by the class :class:`spatialPrefixSpan`.

Copyright (C)  2021 Rage Uday Kiran

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General
Public License as published by the Free Software Foundation, either version 3 of the License, or (at your
option) any later version. This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
General Public License for more details. You should have received a copy of the GNU General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.
"""

import PAMI.sequentialSpatialPattern.basic.abstract as _ab
import sys
import copy
sys.setrecursionlimit(10000)

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


class spatialPrefixSpan(CandidatePatternsMixin, _ab._sequentialSpatialPatterns):
    r"""Geo-referenced frequent sequential pattern mining with the spatial PrefixSpan algorithm.

    Spatial PrefixSpan discovers the complete set of geo-referenced frequent sequential patterns in a sequence
    database whose items are locations: the sequences of itemsets that occur in at least minSup sequences and whose
    distinct items are pairwise neighbours. It extends PrefixSpan [1]_, which grows the patterns from projected
    databases without generating candidates, by extending a prefix only with an item that is a neighbour of every
    item of the prefix. Optional constraints bound the number of itemsets of a pattern and the gap between them.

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
    maxLength : int or float, default=inf
        Maximum number of itemsets of a pattern.
    maxGap : int or float, default=inf
        Maximum gap: an itemset of a pattern must occur within the next ``maxGap - 1`` itemsets after the itemset
        matched by its predecessor, so that ``maxGap=1`` admits no extension by a new itemset.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("spatialPrefixSpan",
       ...)``, which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a
       parameter named ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``item<sep>neighbour<sep>...``.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``maxLength``: an int of at least 1, or inf (itemsets; inf, the default, sets no limit).
       - ``maxGap``: an int of at least 1, or inf (itemsets; 1 admits no extension by a new itemset; inf, the
         default, sets no limit).
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``maxlen`` (use ``maxLength``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    GFSPminer : Vertical joins in the manner of SPADE.
    FSPGrowth : Geo-referenced frequent patterns.

    Notes
    -----
    Let :math:`I` be a set of items (locations), and let a sequence database :math:`SDB` be a list of sequences, each an
    ordered list of itemsets :math:`\langle s_1, s_2, \dots, s_m \rangle` with :math:`s_j \subseteq I`. A sequence
    :math:`\alpha = \langle a_1, \dots, a_k \rangle` is contained in :math:`s` if there are indices
    :math:`j_1 < j_2 < \dots < j_k` with :math:`a_l \subseteq s_{j_l}` for every :math:`l`. The support of
    :math:`\alpha`, :math:`sup(\alpha)`, is the number of sequences of :math:`SDB` that contain :math:`\alpha`. Given the
    neighbours :math:`N(i)` of every item, :math:`\alpha` is a geo-referenced frequent sequential pattern if
    :math:`sup(\alpha) \geq minSup` and its distinct items are pairwise neighbours.

    Every frequent item is a pattern of length one, whether or not it has neighbours. Two items are neighbours only if
    each lists the other (mutual rule), as the definition requires. The (pseudo-)projected database of a prefix
    :math:`P` maps every sequence that contains :math:`P` to the positions of the itemsets at which an occurrence of
    :math:`P` can end. An extension of :math:`P` by an item :math:`h` is either an S-extension, which appends the
    itemset :math:`(h)`, or an I-extension, which adds :math:`h` to the last itemset of :math:`P`. A pattern is stored as the string form of
    a list in which every itemset (with its items in sorted order) is followed by ``-1``; for example
    ``"['a', -1, 'c', 'd', -1]"`` is the sequence ``(a)(c d)``.

    The complete program was written by Suzuki Shota under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    Spatial PrefixSpan grows the patterns depth-first from their projected databases, as PrefixSpan does, and accepts
    an extension only if its new item is an item of the prefix or a neighbour of every item of the prefix. The
    algorithm has the following steps.

    1. *Projections of the items.* One scan of the database records, for every item, the sequences that contain it
       and the positions of the itemsets that contain it. Every item that occurs in at least minSup sequences is
       output as a pattern of length one and grown in step 2; since every sequence that contains a pattern contains
       each of its items, the other items cannot occur in a frequent pattern.
    2. *Counting the extensions.* For a prefix :math:`P` and its projected database, one pass collects, per
       candidate item :math:`h`, the sequences and the positions of the S-extensions (the items of the itemsets that
       follow an end position, within ``maxGap - 1`` itemsets of it, provided that :math:`P` has fewer than ``maxLength``
       itemsets) and of the I-extensions (the items of the itemset at an end position that follow the last item of
       :math:`P` in sorted order). The positions are kept for every occurrence of :math:`P`, and not only for the
       first, so that the gap constraint is checked for each of them.
    3. *Pruning and recursion.* An extension is kept if it occurs in at least minSup sequences of the projected
       database and its item satisfies the neighbour condition; it is then output and grown recursively from its own
       positions, first the S-extensions and then the I-extensions, each in sorted order of the item. Support is
       anti-monotone and the neighbour condition is inherited by every super-pattern, so that an extension rejected
       for either reason has no desired extension.
    4. *Termination.* A branch ends when no extension is kept, and the patterns, in the string form of the Notes,
       are returned by :meth:`getPatterns` with their supports.

    *Invariant.* For every prefix :math:`P` of the search, the projected database holds exactly the sequences that
    contain :math:`P` under the gap constraint, which implies that the support of an extension is the number of
    sequences in which it is counted, and the distinct items of :math:`P` are pairwise neighbours.

    *Running example* (minSup = 2). The supports of the items are a 4, b 3, c 4 and d 3, so all are frequent. In the
    projected database of (a), the S-extensions by c and d occur in three sequences and the one by b in one, whereas the
    I-extensions by b and c occur once each; (a)(c) and (a)(d) are kept, and (a)(c) is extended to (a)(c)(d) with
    support 2. In the projected database of (b), the S-extensions by c and d both occur in two sequences, but (b)(d) is
    rejected, since b and d are not neighbours. The search outputs the nine patterns of the Examples. Its candidates are
    the four items and the twelve extensions whose support is counted (five of (a), four of (b) and one each of (a)(c),
    (b)(c) and (c)), so that :meth:`getNumberOfCandidates` returns 16.

    References
    ----------
    .. [1] J. Pei, J. Han, B. Mortazavi-Asl, J. Wang, H. Pinto, Q. Chen, U. Dayal and M.-C. Hsu, "Mining sequential
       patterns by pattern-growth: the PrefixSpan approach," *IEEE Transactions on Knowledge and Data
       Engineering*, vol. 16, no. 11, pp. 1424-1440, 2004. https://doi.org/10.1109/TKDE.2004.77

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
    >>> from PAMI.sequentialSpatialPattern.basic.spatialPrefixSpan import spatialPrefixSpan
    >>> miner = spatialPrefixSpan("geoSequences.txt", "geoSequenceNeighbours.txt", minSup=2)
    >>> miner.mine()
    Frequent patterns were generated successfully using spatialPrefixSpan algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    ['a', -1, 'c', -1, 'd', -1] 2
    ['a', -1, 'c', -1] 3
    ['a', -1, 'd', -1] 3
    ['a', -1] 4
    ['b', -1, 'c', -1] 2
    ['b', -1] 3
    ['c', -1, 'd', -1] 3
    ['c', -1] 4
    ['d', -1] 3

    With ``maxGap=2`` the next itemset of a pattern must immediately follow the previous one, which removes
    ``(a)(d)``:

    >>> miner = spatialPrefixSpan("geoSequences.txt", "geoSequenceNeighbours.txt", minSup=2, maxGap=2)
    >>> miner.mine()
    Frequent patterns were generated successfully using spatialPrefixSpan algorithm
    >>> sorted(miner.getPatterns())
    ["['a', -1, 'c', -1, 'd', -1]", "['a', -1, 'c', -1]", "['a', -1]", "['b', -1, 'c', -1]", "['b', -1]", "['c', -1, 'd', -1]", "['c', -1]", "['d', -1]"]

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns`` and
    ``Support``:

    >>> miner.save("geoSequentialPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (8, 2)

    From a terminal, the program reads ``inputFile`` and ``neighbourFile``, mines them with ``minSup`` and writes the
    patterns to ``outputFile``; the optional ``sep``, ``maxLength`` and ``maxGap`` are the separator of the
    neighbourhood file and the two constraints:

    .. code-block:: console

       $ python -m PAMI.sequentialSpatialPattern.basic.spatialPrefixSpan inputFile outputFile neighbourFile minSup [sep [maxLength [maxGap]]]
    """
    @_renamedParameters('maxlen')
    def __init__(self,iFile,nFile, minSup, sep="\t",maxLength=float("inf"),maxGap=float("inf")):
        super().__init__( iFile,nFile, minSup, sep)


        self._startTime = float()
        self._endTime = float()
        self._finalPatterns = {}
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._Database = []
        self._maxLength=maxLength
        self._maxGap=maxGap
        self._NeighboursMap = {}
        self._minSupInput = minSup  # the user's value, converted again at every call of mine()
    def _mapNeighbours(self):
        """
        A function to map items to their Neighbours. Two items are neighbours only if each lists the other, as the
        model requires that the distinct items of a pattern are neighbours of each other.
        """
        listed = {}
        if isinstance(self._nFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._nFile, 'spatialPrefixSpan', 'neighbourhood',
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
            _dbIO.checkColumns(self._iFile, 'spatialPrefixSpan', 'sequence', columns=(('Transactions', 'Patterns'),))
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
        :return: converted type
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

    def _store(self, pattern, support):
        """
        Store a pattern (a tuple of itemsets) under the string form of its list, e.g. "['a', -1, 'c', 'd', -1]".
        """
        flat = []
        for itemset in pattern:
            flat.extend(itemset)
            flat.append(-1)
        self._finalPatterns[str(flat)] = support

    def _grow(self, pattern, items, projection):
        """
        Grow a prefix by every item that is frequent in its projected database and is one of its items or a
        neighbour of each of them.

        :param pattern: the prefix, a tuple of itemsets (tuples of items in sorted order)
        :type pattern: tuple
        :param items: the distinct items of the prefix
        :type items: set
        :param projection: the projected database of the prefix: maps every sequence that contains the prefix to
                           the sorted positions of the itemsets at which an occurrence of the prefix can end
        :type projection: dict
        """
        def allowed(item):
            return item in items or all(item in self._NeighboursMap.get(x, ()) for x in items)

        last = pattern[-1]
        later, same = {}, {}
        for sid, ends in projection.items():
            sequence = self._Database[sid]
            if len(pattern) < self._maxLength:
                # the itemsets that may hold the next itemset of the prefix: after an end, within maxGap
                window = set()
                for p in ends:
                    stop = len(sequence) if self._maxGap == float("inf") else min(len(sequence), p + int(self._maxGap))
                    window.update(range(p + 1, stop))
                for q in sorted(window):
                    for item in sequence[q]:
                        later.setdefault(item, {}).setdefault(sid, []).append(q)
            for p in ends:
                for item in sequence[p]:
                    if item > last[-1]:
                        same.setdefault(item, {}).setdefault(sid, []).append(p)
        # the support of every item of the projected database is computed and tested: each is a candidate
        store = self._candidatePatterns
        if store.patterns is None:
            store.count += len(later) + len(same)
        else:
            self._recordCandidates(pattern + ((item,),) for item in later)
            self._recordCandidates(pattern[:-1] + (last + (item,),) for item in same)
        for item in sorted(later):
            if len(later[item]) >= self._minSup and allowed(item):
                newPattern = pattern + ((item,),)
                self._store(newPattern, len(later[item]))
                self._grow(newPattern, items | {item}, later[item])
        for item in sorted(same):
            if len(same[item]) >= self._minSup and allowed(item):
                newPattern = pattern[:-1] + (last + (item,),)
                self._store(newPattern, len(same[item]))
                self._grow(newPattern, items | {item}, same[item])

    def startMine(self) -> None:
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
        self._minSup = self._convert(self._minSupInput)
        self._mapNeighbours()
        # the projected database of every item: the positions of the itemsets that contain it, per sequence
        projections = {}
        for sid, sequence in enumerate(self._Database):
            for position, itemset in enumerate(sequence):
                for item in itemset:
                    projections.setdefault(item, {}).setdefault(sid, []).append(position)
        self._recordCandidates(((item,),) for item in projections)
        for item in sorted(projections):
            if len(projections[item]) >= self._minSup:
                self._store(((item,),), len(projections[item]))
                self._grow(((item,),), {item}, projections[item])
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using spatialPrefixSpan algorithm")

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
            Maps each pattern (str, the string form of a list of the items, in which ``-1`` closes each itemset) to the support of the pattern (int).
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
    if 5 <= len(_ab._sys.argv) <= 8:
        # inputFile outputFile neighbourFile minSup [sep [maxLength [maxGap]]]; the numbers are read from str
        _args = [_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4]]
        if len(_ab._sys.argv) >= 6:
            _args.append(_ab._sys.argv[5])
        for _value in _ab._sys.argv[6:8]:
            _args.append(float(_value) if _value.lower() in ("inf", "infinity") else int(_value))
        _ap = spatialPrefixSpan(*_args)
        _ap.mine()
        _Patterns = _ap.getPatterns()
        print("Total number of Frequent Patterns:", len(_Patterns))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: spatialPrefixSpan.py <inputFile> <outputFile> <neighbourFile> <minSup> [<separator> [<maxLength> [<maxGap>]]]")
        _ab._sys.exit(1)
