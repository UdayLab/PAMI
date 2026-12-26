"""SpatialECLAT: geo-referenced frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`SpatialECLAT`.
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

from PAMI.georeferencedFrequentPattern.basic import abstract as _ab
from deprecated import deprecated


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class SpatialECLAT(CandidatePatternsMixin, _ab._spatialFrequentPatterns):
    r"""Geo-referenced frequent pattern mining with the Spatial ECLAT algorithm.

    Spatial ECLAT discovers the complete set of geo-referenced frequent patterns (GFPs) [1]_, the sets of pairwise
    neighbouring items whose support reaches minSup, by extending ECLAT (Equivalence CLAss Transformation). It
    searches the itemset lattice depth-first over the vertical layout of the database, in which every item is
    stored with its tid-set (the set of identifiers of the transactions that contain it), and joins two members
    of an equivalence class only if the added item is a neighbour of every item of the pattern. Unlike FSP-growth,
    it keeps the patterns as tuples.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame. In a file every line is a
        transaction whose items are separated by ``sep``; the format (csv, tsv, txt, parquet, feather, json, jsonl
        or xlsx) is detected from the extension. A data frame has a column ``Transactions`` (or ``Patterns``) whose
        rows are lists of items.
    nFile : str, os.PathLike or pandas.DataFrame
        Neighbourhood file: the name or URL of a file in which every line holds an item followed by its neighbours,
        separated by ``sep``, or a data frame with the columns ``items`` and ``Neighbours`` (a list of the
        neighbours of the item in every row).
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1] is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("SpatialECLAT", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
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
    FSPGrowth : Pattern growth over an FP-tree.
    GFPTidDFS : Vertical mining over tid-lists (GeoVert).

    Notes
    -----
    Let :math:`I` be a set of items (spatial objects such as the locations ``Point(x y)``), let a transactional
    database :math:`TDB` be a list of transactions, each a subset of :math:`I`, and let :math:`N(i) \subseteq I` be
    the neighbours of item :math:`i` given by the neighbourhood file. The support of a pattern :math:`X \subseteq I`,
    :math:`sup(X)`, is the number of transactions that contain :math:`X`. :math:`X` is a geo-referenced frequent
    pattern (GFP) if :math:`sup(X) \geq minSup` and its items are pairwise neighbours, that is,
    :math:`j \in N(i)` for every two distinct items :math:`i, j \in X`; a single item is a GFP if it is frequent,
    whether or not it has neighbours. Since both conditions are anti-monotone, no superset of a pattern that
    violates either of them is examined.

    The tid-set of a pattern :math:`X`, :math:`T(X)`, is the set of the identifiers of the transactions that contain
    :math:`X`, so that :math:`sup(X) = |T(X)|` and :math:`T(X \cup Y) = T(X) \cap T(Y)`. The common neighbours of
    :math:`X` are :math:`C(X) = \bigcap_{i \in X} (N(i) \cup \{i\})`. An equivalence class is a list of patterns
    that share all items but the last. A candidate is a pattern whose support the algorithm computes and compares
    with minSup. Two items are neighbours only if each lists the other (mutual rule), as the definition requires,
    so that the patterns equal those of FSPGrowth also for an asymmetric neighbourhood file.

    The complete program was written by B.Sai Chitra under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    Spatial ECLAT searches the itemset lattice depth-first over tid-sets and restricts every extension to the
    common neighbours of the pattern being extended. The algorithm has the following steps.

    1. *Input.* The transactions are read, and the neighbourhood file is reduced to the pairs of mutual neighbours;
       every item is its own neighbour.
    2. *Tid-sets of the items.* One scan builds the tid-set of every item as a Python set. Every item is a
       candidate; the frequent items, sorted by name, are output and form the first equivalence class.
    3. *Depth-first search.* For every member :math:`X` of a class, :math:`C(X)` is computed, and :math:`X` is
       joined with every later member :math:`Y` of the class whose last item :math:`y` belongs to :math:`C(X)`. The
       join :math:`X \cup \{y\}` is a candidate whose tid-set is :math:`T(X) \cap T(Y)`; if its size reaches minSup,
       it is output and added to the class of :math:`X`, which is searched recursively before the next member.
    4. *Termination.* A branch ends when a class is empty; :meth:`getPatterns` returns the patterns as tuples of
       item names with their supports.

    *Pruning.* A join below minSup is not extended, which is safe since :math:`T(X \cup \{y, z\}) \subseteq
    T(X \cup \{y\})` implies that every superset of an infrequent pattern is infrequent. A later member whose last
    item is outside :math:`C(X)` is skipped, since a pattern with two items that are not neighbours is not a GFP.

    *Invariant.* Every member of a class is a GFP, and the members of a class share all items but the last, which
    are in increasing order of name; every GFP is therefore generated exactly once.

    *Running example* (the database of the Examples, minSup = 3, transactions :math:`t_1, \dots, t_7`). The five
    items are frequent and form the first class in the order Point(0 0), Point(0 1), Point(1 0), Point(2 0),
    Point(5 5). Since :math:`C(\{\text{Point(0 0)}\}) = \{\text{Point(0 0), Point(0 1), Point(1 0)}\}`, Point(0 0)
    is joined with Point(0 1) and Point(1 0) only, both with support 4, and their class gives
    {Point(0 0), Point(0 1), Point(1 0)} with :math:`T = \{t_1, t_2, t_7\}` and support 3. Point(0 1) gives
    {Point(0 1), Point(1 0)} with support 4, and the candidate {Point(1 0), Point(2 0)} has
    :math:`T = \{t_1, t_4\}` and is pruned. With the five items, ten candidates are tested, which
    :meth:`getNumberOfCandidates` returns, and nine GFPs are found.

    References
    ----------
    .. [1] R. U. Kiran, S. Shrivastava, P. Fournier-Viger, K. Zettsu, M. Toyoda and M. Kitsuregawa, "Discovering
       frequent spatial patterns in very large spatiotemporal databases," in *Proc. 28th International
       Conference on Advances in Geographic Information Systems (SIGSPATIAL)*, 2020, pp. 445-448.
       https://doi.org/10.1145/3397536.3422206

    Examples
    --------
    The running example of the geo-referenced frequent-pattern miners has seven transactions over five locations.
    Two locations are neighbours when their Euclidean distance is at most 1.5, so that ``Point(0 0)``,
    ``Point(0 1)`` and ``Point(1 0)`` are pairwise neighbours, ``Point(2 0)`` is a neighbour of ``Point(1 0)`` only, and
    ``Point(5 5)`` has no neighbour. Although ``{Point(0 0), Point(2 0)}`` occurs in four transactions, it is not a
    GFP, since its items are not neighbours.

    >>> import pandas as pd
    >>> A, B, C, F, D = "Point(0 0)", "Point(0 1)", "Point(1 0)", "Point(2 0)", "Point(5 5)"
    >>> db = pd.DataFrame({"Transactions": [
    ...     [A, B, C, F], [A, B, C], [A, B, F], [A, C, F, D], [B, C, D], [A, F, D], [A, B, C]]})
    >>> nb = pd.DataFrame({"items": [A, B, C, F, D],
    ...                    "Neighbours": [[B, C], [A, C], [A, B, F], [C], []]})
    >>> from PAMI.georeferencedFrequentPattern.basic.SpatialECLAT import SpatialECLAT
    >>> miner = SpatialECLAT(db, nb, minSup=3)
    >>> miner.mine()
    Spatial Frequent patterns were generated successfully using SpatialECLAT algorithm
    >>> patterns = {tuple(sorted(p)): s for p, s in miner.getPatterns().items()}
    >>> for pattern, support in sorted(patterns.items()):
    ...     print(pattern, support)
    ('Point(0 0)',) 6
    ('Point(0 0)', 'Point(0 1)') 4
    ('Point(0 0)', 'Point(0 1)', 'Point(1 0)') 3
    ('Point(0 0)', 'Point(1 0)') 4
    ('Point(0 1)',) 5
    ('Point(0 1)', 'Point(1 0)') 4
    ('Point(1 0)',) 5
    ('Point(2 0)',) 4
    ('Point(5 5)',) 3

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("geoFrequentPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (9, 2)

    From a terminal, the program reads ``inputFile`` and ``neighbourFile``, mines them with ``minSup``
    and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.georeferencedFrequentPattern.basic.SpatialECLAT inputFile outputFile neighbourFile minSup [sep]
    """

    _minSup = float()
    _startTime = float()
    _endTime = float()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _nFile = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _Database = []
    _sep = "\t"

    def __init__(self, iFile, nFile, minSup, sep="\t"):
        super().__init__(iFile, nFile, minSup, sep)
        self._NeighboursMap = {}
        self._finalPatterns = {}

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'SpatialECLAT', 'transactional', columns=(('Transactions', 'Patterns'),))
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                self._Database = self._iFile['Transactions'].tolist()
            if 'Patterns' in i:
                self._Database = self._iFile['Patterns'].tolist()

        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if temp:
                        self._Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                self._Database.append(temp)
                except IOError:
                    raise

    def _convert(self, value):
        """
        To convert the given user specified value

        :param value: user specified value
        :type value: int or float or str
        :return: converted value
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
        A function to map items to their Neighbours; only the pairs of mutual neighbours are kept, as the model
        requires.
        """
        self._readNeighbours()
        self._NeighboursMap = _ab._mutualNeighbours(self._NeighboursMap)

    def _readNeighbours(self):
        """
        Read the neighbourhood file into self._NeighboursMap (item -> set of its neighbours and itself).
        """
        self._NeighboursMap = {}
        if isinstance(self._nFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._nFile, 'SpatialECLAT', 'neighbourhood', argument='nFile')
            data, items = [], []
            if self._nFile.empty:
                print("its empty..")
            i = self._nFile.columns.values.tolist()
            if 'items' in i:
                items = self._nFile['items'].tolist()
            if 'Neighbours' in i:
                data = self._nFile['Neighbours'].tolist()
            for k in range(len(items)):
                item = items[k]
                neighbours = set(data[k])
                neighbours.add(item)
                self._NeighboursMap[item] = neighbours

        if isinstance(self._nFile, str):
            if _ab._validators.url(self._nFile):
                data = _dbIO.openUrl(self._nFile, self._sep)
                for line in data:
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if not temp:
                        continue
                    neighbours = set(temp[1:])
                    neighbours.add(temp[0])
                    self._NeighboursMap[temp[0]] = neighbours
            else:
                try:
                    with _dbIO.openDatabase(self._nFile, self._sep) as f:
                        for line in f:
                            parts = [i.rstrip() for i in line.strip().split(self._sep)]
                            parts = [x for x in parts if x]
                            if not parts:
                                continue
                            item = parts[0]
                            neighbours = set(parts[1:])
                            neighbours.add(item)
                            self._NeighboursMap[item] = neighbours
                except IOError:
                    raise

    def _getNeighbourItems(self, pattern):
        """
        A function to get common neighbours of a itemSet

        :param pattern: current pattern
        :type pattern: tuple
        :return: set of common neighbour items
        :rtype: set
        """
        if not pattern:
            return set()
        common = self._NeighboursMap.get(pattern[0], set())
        for i in range(1, len(pattern)):
            common = common.intersection(self._NeighboursMap.get(pattern[i], set()))
            if not common:
                break
        return common

    @deprecated(
        "'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
        """Mine the complete set of geo-referenced frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of geo-referenced frequent patterns from the input database.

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

        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")

        self._creatingItemSets()
        self._minSup = self._convert(self._minSupInput)
        self._mapNeighbours()

        tid_list = {}
        for r_idx, trans in enumerate(self._Database):
            for item in trans:
                if item not in tid_list:
                    tid_list[item] = set()
                tid_list[item].add(r_idx)

        self._recordCandidates((item,) for item in tid_list)
        frequent_items = []
        for item in sorted(tid_list):
            tids = tid_list[item]
            if len(tids) >= self._minSup:
                self._finalPatterns[(item,)] = len(tids)
                frequent_items.append(((item,), tids))

        self._dfs(frequent_items)

        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Spatial Frequent patterns were generated successfully using SpatialECLAT algorithm")

    def _dfs(self, siblings):
        """
        Recursive depth-first search.
        """
        for i in range(len(siblings)):
            pattern_a, tids_a = siblings[i]

            valid_neighbours = self._getNeighbourItems(pattern_a)

            children = []
            for j in range(i + 1, len(siblings)):
                pattern_b, tids_b = siblings[j]
                item_b = pattern_b[-1]

                if item_b not in valid_neighbours:
                    continue

                self._recordCandidate(pattern_a + (item_b,))
                intersection = tids_a.intersection(tids_b)
                support = len(intersection)
                if support >= self._minSup:
                    new_pattern = pattern_a + (item_b,)
                    self._finalPatterns[new_pattern] = support
                    children.append((new_pattern, intersection))

            if children:
                self._dfs(children)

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
        """Return the geo-referenced frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern
        """
        data = []
        for a, b in self._finalPatterns.items():
            if isinstance(a, str):
                pat = a
            elif isinstance(a, (tuple, list)):
                pat = " ".join(str(x) for x in a)
            else:
                pat = str(a)
            data.append([pat.strip(), b])
        return _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])

    def save(self, outFile, fileFormat="csv"):
        """Write the geo-referenced frequent patterns to a file.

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
        with open(self._oFile, 'w+', encoding='utf-8') as writer:
            for x, y in self._finalPatterns.items():
                if isinstance(x, str):
                    pat = x
                elif isinstance(x, (tuple, list)):
                    pat = "\t".join(str(i) for i in x)
                else:
                    pat = str(x)
                writer.write("%s:%s \n" % (pat.strip(), str(y)))

    def getPatterns(self):
        """Return the geo-referenced frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern) to the support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of geo-referenced frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Spatial Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = SpatialECLAT(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = SpatialECLAT(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Spatial Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: SpatialECLAT.py <inputFile> <outputFile> <neighbourFile> <minSup> [<separator>]")
        _ab._sys.exit(1)
