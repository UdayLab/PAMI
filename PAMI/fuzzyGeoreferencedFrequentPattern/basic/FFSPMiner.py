"""FFSPMiner: fuzzy frequent spatial pattern mining in fuzzy geo-referenced transactional databases.

The algorithm is implemented by the class :class:`FFSPMiner`.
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

from PAMI.fuzzyGeoreferencedFrequentPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters
from PAMI.fuzzyFrequentPattern.basic import abstract as _fuzzy


def _baseItem(label: str) -> str:
    """The item without its fuzzy label: 'Point(47.75 -15.75).M' -> 'Point(47.75 -15.75)'"""
    return label.rsplit('.', 1)[0] if '.' in label else label


class _FFList:
    """
    A class represent a Fuzzy List of an element

    :Attributes:

         item : int
             the item name
         sumIUtil : float
             the sum of utilities of a fuzzy item in database
         sumRUtil : float
             the sum of resting values of a fuzzy item in database
         elements : list
             a list of elements contain tid,Utility and resting values of element in each transaction

    :Methods:

        addElement(element)
            Method to add an element to this fuzzy list and update the sums at the same time.
        printElement(e)
            Method to print elements

    """

    def __init__(self, itemName: str) -> None:
        self.item = itemName
        self.sumIUtil = 0.0
        self.sumRUtil = 0.0
        self.elements = []

    def addElement(self, element) -> None:
        """
        A Method that add a new element to FFList

        :param element: an element to be added to FFList
        :param element: Element
        :return: None
        """
        self.sumIUtil += element.iUtils
        self.sumRUtil += element.rUtils
        self.elements.append(element)

    def printElement(self) -> None:
        """
        A Method to Print elements in the FFList
        """
        for ele in self.elements:
            print(ele.tid, ele.iUtils, ele.rUtils)


class _Element:
    """
    A class represents an Element of a fuzzy list

    :Attributes:

        tid : int
            keep tact of transaction id
        iUtils : float
            the utility of a fuzzy item in the transaction
        rUtils : float
            the neighbourhood resting value of a fuzzy item in the transaction
    """

    def __init__(self, tid: int, iUtil: float, rUtil: float) -> None:
        self.tid = tid
        self.iUtils = iUtil
        self.rUtils = rUtil


class _Pair:
    """
    A class to store item and it's quantity together
    """

    def __init__(self) -> None:
        self.item = 0
        self.quantity = 0


from PAMI._candidatePatterns import CandidatePatternsMixin


class FFSPMiner(CandidatePatternsMixin, _ab._fuzzySpatialFrequentPatterns):
    r"""Fuzzy frequent spatial pattern mining with the FFSP-Miner algorithm.

    FFSP-Miner [1]_ discovers the fuzzy frequent spatial patterns of a fuzzy geo-referenced transactional database: the
    patterns whose fuzzy items are spatial neighbours of one another and whose fuzzy support reaches minSup. The
    neighbourhood restricts both the candidate extensions and the resting values used for pruning, so that items that
    are far apart are never combined.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input fuzzy geo-referenced transactional database, whose membership degrees are given: the name or URL of a
        file, or a data frame. Each line of a text file is one transaction, written as ``labels:degrees``: the fuzzy
        items (labels ``item.region``, such as ``milk.L``) separated by ``sep``, a colon, and their membership
        degrees in the same order, separated by ``sep``. A data frame has the columns ``Transactions`` (lists of
        labels) and ``fuzzyValues`` (lists of degrees). The items may be point names such as ``Point(47.75
        -15.75)``.
    nFile : str, os.PathLike or pandas.DataFrame
        Neighbourhood of the items: the name or URL of a text file, or a data frame. Each line of a file is
        ``item<sep>neighbour<sep>neighbour...``, where the items are the base items without the region (``a``, not
        ``a.L``); a data frame has the columns ``items`` and ``Neighbours`` (lists of base items). An item is never
        its own neighbour.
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
    oFile : str or None
        Name of the file written by :meth:`save`; None before the first call.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("FFSPMiner", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries a membership in [0, 1].
       - ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``item<sep>neighbour<sep>...``.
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
    FGPFPMiner : Fuzzy geo-referenced periodic-frequent patterns.
    FFIMiner : Fuzzy frequent patterns without neighbourhood.
    cuFFSPMiner : Level-wise GPU version.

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

    Two items are neighbours if one is listed in the neighbourhood of the other. The patterns are grown in the order of
    the search, and a fuzzy item is appended to a pattern only if its item (the label without the region) is in the
    neighbourhood of every item already in the pattern; with a symmetric neighbourhood every two items of a pattern are
    neighbours. Since an item is not its own neighbour, a pattern never contains two regions of one item. Patterns of
    one fuzzy item need no neighbour. Before mining, the label of every fuzzy item is split at its last ``.`` into the
    item and the region, and only the ``numRegions`` regions of each item with the largest fuzzy support are kept (``k=1`` is the
    maximum scalar cardinality strategy of the fuzzy-mining literature: one representative region per item).

    The fuzzy list of a pattern stores, for every transaction in which it occurs, its degree and a resting value, the sum
    of the degrees of the later fuzzy items of the transaction whose items are neighbours of the last item of the
    pattern. The supports in :meth:`getPatterns` are strings.

    In the running example of this class, a is a neighbour of b, and b of c.

    The program was written by B.Sai Chitra under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    FFSP-Miner traverses the set-enumeration tree of the fuzzy items depth-first, represents every pattern by its fuzzy
    list, and restricts every extension to the spatial neighbours of the pattern. The algorithm has the following steps.

    1. *Fuzzy supports of the items.* One scan of the database sums the degrees of every fuzzy item. When ``numRegions`` is at
       least 1, only the ``numRegions`` regions of every item with the largest fuzzy support are kept. The fuzzy items with
       :math:`fsup < minSup` are removed, and the remaining ones are sorted in ascending order of fuzzy support (ties in
       order of label).
    2. *Fuzzy lists.* A second scan reduces every transaction to its remaining fuzzy items with a positive degree,
       sorted in the order of step 1, and appends to the fuzzy list of every item an element with the transaction
       identifier, the degree and the resting value, which is computed by scanning the transaction from its end.
    3. *Depth-first search.* For every fuzzy list :math:`X` of the current level, the pattern is a candidate. If
       :math:`fsup(X) < minSup`, it is neither reported nor extended; otherwise it is reported, and, if the sum of its
       resting values reaches minSup, it is joined with every later list :math:`Y` of the level whose item belongs to
       the common neighbourhood of the items of :math:`X`. The join keeps the transactions common to both lists, with
       the minimum of the two degrees and the resting value of :math:`Y`, and the joined lists form the next level,
       whose common neighbourhood is that of :math:`X` intersected with the neighbourhood of its last item.

    *Pruning.* Since the fuzzy support is anti-monotone, a pattern below minSup has no frequent superset. Moreover, the
    degree of every extension :math:`X \cup \{Z\}` in a transaction is at most :math:`\mu_Z(T)`, where :math:`Z` is a later
    neighbour of the last item of :math:`X`, and therefore at most the resting value of :math:`X` in :math:`T`; the sum of
    the resting values is thus an upper bound of the fuzzy support of every extension, and a pattern whose bound is below
    minSup is not extended.

    *Termination.* A branch ends when its level is empty. The reported patterns are returned by :meth:`getPatterns`.

    *Running example* (the database and neighbourhood of the Examples, minSup = 1, k = 1). The representative regions
    are a.L (2.6, against 1.4 for a.M), b.M (2.2, against 1.8 for b.H) and c.L (3.8, against 1.2 for c.M), which are
    sorted as b.M, a.L, c.L. The resting value of b.M sums the degrees of a.L and c.L, both neighbours, to 5.0, whereas
    a.L has the resting value 0, since c is not a neighbour of a. The level of b.M therefore holds (b.M, a.L) with 1.2
    and (b.M, c.L) with 2.0. The five fuzzy lists examined are the candidates, so :meth:`getNumberOfCandidates`
    returns 5, and five patterns are reported.

    References
    ----------
    .. [1] P. Veena, B. S. Chithra, R. U. Kiran, S. Agarwal and K. Zettsu, "Discovering fuzzy frequent spatial patterns
       in large quantitative spatiotemporal databases," in *Proc. IEEE International Conference on Fuzzy Systems
       (FUZZ-IEEE)*, 2021, pp. 1-8. https://doi.org/10.1109/FUZZ45933.2021.9494594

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
    >>> neighbours = pd.DataFrame({"items": ["a", "b", "c"],
    ...                            "Neighbours": [["b"], ["a", "c"], ["b"]]})
    >>> from PAMI.fuzzyGeoreferencedFrequentPattern.basic.FFSPMiner import FFSPMiner
    >>> miner = FFSPMiner(db, neighbours, minSup=1)
    >>> miner.mine()
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern.split("\t"), round(float(support), 2))
    ['a.L'] 2.6
    ['b.M'] 2.2
    ['b.M', 'a.L'] 1.2
    ['b.M', 'c.L'] 2.0
    ['c.L'] 3.8

    The pattern ``{a.L, c.L}``, whose fuzzy support is 2.2, is not reported, since a and c are not neighbours.

    >>> miner.getPatternsAsDataFrame().shape
    (5, 2)

    From a terminal, the program reads ``inputFile``, mines it and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.fuzzyGeoreferencedFrequentPattern.basic.FFSPMiner inputFile outputFile neighbourFile minSup [sep]
    """

    _minSup = str()
    _iFile = " "
    _nFile = " "
    _sep = "\t"

    @_renamedParameters(k='numRegions')
    def __init__(self, iFile: str, nFile: str, minSup: float, sep: str = "\t", numRegions: int = 1) -> None:
        super().__init__(iFile, nFile, minSup, sep)
        self.oFile = None
        self._mapItemNeighbours = {}
        self._startTime = 0
        self._endTime = 0
        self._mapItemSum = {}
        self._k = numRegions
        self._joinsCnt = 0
        self._BufferSize = 200
        self._itemSetBuffer = []
        self._finalPatterns = {}
        self._dbLen = 0
        self._itemsCnt = 0

    def _compareItems(self, o1, o2) -> int:
        """
        A Function that sort all ffi-list in ascending order of Support

        :param o1: First FFI-list
        :type o1: _FFList
        :param o2: Second FFI-list
        :type o2: _FFList
        :return: Comparision Value
        :rtype: int
        """
        compare = self._mapItemSum[o1.item] - self._mapItemSum[o2.item]
        if compare == 0:
            return (o1.item > o2.item) - (o1.item < o2.item)   # same order in every transaction
        else:
            return compare

    def _convert(self, value) -> float:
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
            value = (self._dbLen * value)
        if type(value) is str:
            if '.' in value:
                value = (self._dbLen * float(value))
            else:
                value = int(value)
        return value

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable

        :return: None
        """
        self._transactions, self._fuzzyValues = [], []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'FFSPMiner', 'fuzzy')
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                self._transactions = self._iFile['Transactions'].tolist()
            if 'fuzzyValues' in i:
                self._fuzzyValues = self._iFile['fuzzyValues'].tolist()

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

    def _mapNeighbours(self) -> None:
        self._mapItemNeighbours = {}
        if isinstance(self._nFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._nFile, 'FFSPMiner', 'neighbourhood', argument='nFile')
            data, items = [], []
            if self._nFile.empty:
                print("its empty..")
            i = self._nFile.columns.values.tolist()
            if 'items' in i:
                items = self._nFile['items'].tolist()
            if 'Neighbours' in i:
                data = self._nFile['Neighbours'].tolist()
            for k in range(len(items)):
                self._mapItemNeighbours[items[k]] = data[k]

        if isinstance(self._nFile, str):
            if _ab._validators.url(self._nFile):
                data = _dbIO.openUrl(self._nFile, self._sep)
                for line in data:
                    line = line.decode("utf-8")
                    line = line.split("\n")[0]
                    parts = [i.rstrip() for i in line.split(self._sep)]
                    parts = [x for x in parts]
                    item = parts[0]
                    neigh1 = []
                    for i in range(1, len(parts)):
                        neigh1.append(parts[i])
                    self._mapItemNeighbours[item] = neigh1
            else:
                try:
                    with _dbIO.openDatabase(self._nFile, self._sep) as f:
                        for line in f:
                            line = line.split("\n")[0]
                            parts = [i.rstrip() for i in line.split(self._sep)]
                            parts = [x for x in parts]
                            item = parts[0]
                            neigh1 = []
                            for i in range(1, len(parts)):
                                neigh1.append(parts[i])
                            self._mapItemNeighbours[item] = neigh1
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of fuzzy frequent spatial patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of fuzzy frequent spatial patterns from the input database.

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
        self._creatingItemSets()
        self._finalPatterns = {}
        self._mapItemSum, self._itemSetBuffer, self._dbLen = {}, [], 0
        self._mapNeighbours()
        self._mapItemNeighbours = {item: set(n) - {item} for item, n in self._mapItemNeighbours.items()}
        for line in range(len(self._transactions)):
            items = self._transactions[line]
            quantities = self._fuzzyValues[line]
            self._dbLen += 1
            for i in range(0, len(items)):
                item = items[i]
                if item in self._mapItemSum:
                    self._mapItemSum[item] += quantities[i]
                else:
                    self._mapItemSum[item] = quantities[i]

        exactSums = _fuzzy._exactLabelSums(self._transactions, self._fuzzyValues)
        if self._k >= 1:
            # the default, 1, keeps the region of maximum scalar cardinality
            kept = _fuzzy._rankedRegions(self._mapItemSum, self._k, self._dbLen, exactSums).values()
            kept = {label for labels in kept for label in labels}
            self._mapItemSum = {label: support for label, support in self._mapItemSum.items() if label in kept}

        listOfFFList = []
        mapItemsToFFLIST = {}
        # the resting values are sums of the degrees of a transaction
        width = max(map(len, self._transactions), default=0)
        minSup = _fuzzy._ExactMinSup(self._minSup, self._convert(self._minSup), self._dbLen, width)
        for item in minSup.frequentLabels(self._mapItemSum, exactSums):
            fuList = _FFList(item)
            mapItemsToFFLIST[item] = fuList
            listOfFFList.append(fuList)
        listOfFFList.sort(key=_ab._functools.cmp_to_key(self._compareItems))
        tid = 0
        for line in range(len(self._transactions)):
            items = self._transactions[line]
            quantities = self._fuzzyValues[line]
            revisedTransaction = []
            for i in range(0, len(items)):
                pair = _Pair()
                pair.item = items[i]
                pair.quantity = quantities[i]
                item = pair.item
                if item in mapItemsToFFLIST:
                    if pair.quantity > 0:
                        revisedTransaction.append(pair)
            revisedTransaction.sort(key=_ab._functools.cmp_to_key(self._compareItems))
            later = {}   # item without label -> sum of the memberships that come later in the order
            for i in range(len(revisedTransaction) - 1, -1, -1):
                pair = revisedTransaction[i]
                base = _baseItem(pair.item)
                remainingUtility = sum(later[n] for n in self._mapItemNeighbours.get(base, ()) if n in later)
                later[base] = later.get(base, 0) + pair.quantity
                if mapItemsToFFLIST.get(pair.item) is not None:
                    FFListOfItem = mapItemsToFFLIST[pair.item]
                    element = _Element(tid, pair.quantity, remainingUtility)
                    FFListOfItem.addElement(element)
            tid += 1
        itemNeighbours = set().union(*self._mapItemNeighbours.values())
        self._FSFIMining(self._itemSetBuffer, 0, listOfFFList, minSup, itemNeighbours)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

    def _FSFIMining(self, prefix: List, prefixLen: int, FSFIM: List, minSup: _fuzzy._ExactMinSup,
                    itemNeighbours: List):
        """
        Generates FFSPMiner from prefix

        :param prefix: the prefix patterns of FFSPMiner
        :type prefix: len
        :param prefixLen: the length of prefix
        :type prefixLen: int
        :param FSFIM: the Fuzzy list of prefix itemSets
        :type FSFIM: list
        :param minSup: the comparison with the minimum support
        :type minSup: _ExactMinSup
        :param itemNeighbours: the set of common neighbours of prefix
        :type itemNeighbours: list or set
        """
        for i in range(0, len(FSFIM)):
            X = FSFIM[i]
            self._recordCandidate(tuple(prefix[:prefixLen]) + (X.item,))
            support, reached = minSup.reaches(X.sumIUtil, lambda: [e.iUtils for e in X.elements])
            if not reached:
                continue   # no superset can be frequent
            self._WriteOut(prefix, prefixLen, X.item, support)
            if X.sumRUtil >= minSup.lower:
                newNeighbours = self._Intersection(self._mapItemNeighbours.get(_baseItem(X.item)), itemNeighbours)
                exULs = []
                for j in range(i + 1, len(FSFIM)):
                    Y = FSFIM[j]
                    if _baseItem(Y.item) in newNeighbours:
                        exULs.append(self._construct(X, Y))
                        self._joinsCnt += 1
                self._itemSetBuffer[prefixLen:] = [X.item]
                self._FSFIMining(self._itemSetBuffer, prefixLen + 1, exULs, minSup, newNeighbours)

    def _Intersection(self, neighbourX: List, neighbourY: List) -> List:
        """
        A function to get common neighbours from 2 itemSets

        :param neighbourX: the set of neighbours of itemSet 1
        :type neighbourX: set or list
        :param neighbourY: the set of neighbours of itemSet 2
        :type neighbourY: set or list
        :return: set of common neighbours of 2 itemSets
        :rtype: set
        """
        if neighbourX is None or neighbourY is None:
            return set()
        return neighbourX & neighbourY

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

    def _construct(self, px: _FFList, py: _FFList) -> _FFList:
        """
        A function to construct a new Fuzzy itemSet from 2 fuzzy itemSets

        :param px: the itemSet px
        :type px: FFI-List
        :param py: itemSet py
        :type py: FFI-List
        :return: the itemSet of pxy(px and py)
        :rtype: FFI-List
        """
        pxyUL = _FFList(py.item)
        for ex in px.elements:
            ey = self._findElementWithTID(py, ex.tid)
            if ey is None:
                continue
            eXY = _Element(ex.tid, min([ex.iUtils, ey.iUtils], key=lambda x: float(x)), ey.rUtils)
            pxyUL.addElement(eXY)
        return pxyUL

    def _findElementWithTID(self, uList: _FFList, tid: int) -> _Element:
        """
        To find element with same tid as given

        :param uList: fuzzyList
        :type uList: FFI-List
        :param tid: transaction id
        :type tid: int
        :return: element tid as given
        :rtype: element if exist or None
        """
        List_ = uList.elements
        first = 0
        last = len(List_) - 1
        while first <= last:
            mid = (first + last) >> 1
            if List_[mid].tid < tid:
                first = mid + 1
            elif List_[mid].tid > tid:
                last = mid - 1
            else:
                return List_[mid]
        return None

    def _WriteOut(self, prefix: List, prefixLen: int, item: int, sumIUtil: float) -> None:
        """
        To Store the patten

        :param prefix: prefix of itemSet
        :type prefix: list
        :param prefixLen: length of prefix
        :type prefixLen: int
        :param item: the last item
        :type item: int
        :param sumIUtil: sum of utility of itemSet
        :type sumIUtil: float
        :return: None
        """
        self._itemsCnt += 1
        res = ""
        for i in range(0, prefixLen):
            res += str(prefix[i]) + "\t"
        res += str(item)
        res1 = str(sumIUtil)
        self._finalPatterns[res] = res1

    def getPatternsAsDataFrame(self) -> _ab._pd.DataFrame:
        """Return the fuzzy frequent spatial patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the fuzzy items of the pattern joined by a space) and ``Support``:

            * ``Support`` (str) -- fuzzy support of the pattern, as a string
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataFrame

    def getPatterns(self) -> Dict[str, str]:
        """Return the fuzzy frequent spatial patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the labels of the fuzzy items of the pattern joined by a tab) to the fuzzy support of the pattern (str).
        """
        return self._finalPatterns

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the fuzzy frequent spatial patterns to a file.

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
        for x, y in self._finalPatterns.items():
            patternsAndSupport = x.strip() + ":" + str(y)
            writer.write("%s \n" % patternsAndSupport)

    def printResults(self) -> None:
        """Print the number of fuzzy frequent spatial patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Spatial Fuzzy Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _a = _ab._sys.argv
    if len(_a) in (5, 6):
        _ap = FFSPMiner(_a[1], _a[3], _a[4], _a[5] if len(_a) == 6 else "\t")
        _ap.mine()
        _ap.save(_a[2])
        _ap.printResults()
    else:
        print("Usage: python -m PAMI.fuzzyGeoreferencedFrequentPattern.basic.FFSPMiner "
              "inputFile outputFile neighbourFile minSup [sep]")
        _ab._sys.exit(1)
