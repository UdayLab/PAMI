"""FGPFPMiner: fuzzy geo-referenced periodic-frequent pattern mining in fuzzy geo-referenced temporal databases.

The algorithm is implemented by the class :class:`FGPFPMiner`.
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


import PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.abstract as _ab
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

    def __init__(self, itemName):
        self.item = itemName
        self.isPeriodic = False
        self.sumIUtil = 0.0
        self.sumRUtil = 0.0
        self.elements = []

    def addElement(self, element):
        """
        A Method that add a new element to FFList

        :param element: an element to be added to FFList
        :type element: Element
        """
        self.sumIUtil += element.iUtils
        self.sumRUtil += element.rUtils
        self.elements.append(element)

    def printElement(self):
        """
        A Method to Print elements in the FFList object
        """
        for ele in self.elements:
            print(ele.tid, ele.iUtils, ele.rUtils)


class _Element:
    """
    A class represents an Element of a fuzzy list

    :Attributes:

        tid : int
            number of the transaction, in ascending order of timestamp (transactions that share a timestamp keep
            the order of the input)
        ts : int
            timestamp of the transaction
        iUtils : float
            the utility of a fuzzy item in the transaction
        rUtils : float
            the neighbourhood resting value of a fuzzy item in the transaction
    """

    def __init__(self, tid, iUtil, rUtil, ts=None):
        self.tid = tid
        self.ts = tid if ts is None else ts
        self.iUtils = iUtil
        self.rUtils = rUtil


class _Pair:
    """
    A class to store item and it's quantity together
    """

    def __init__(self):
        self.item = 0
        self.quantity = 0


from PAMI._candidatePatterns import CandidatePatternsMixin


class FGPFPMiner(CandidatePatternsMixin, _ab._fuzzySpatialFrequentPatterns):
    r"""Fuzzy geo-referenced periodic-frequent pattern mining with the FGPFP-Miner algorithm.

    FGPFP-Miner [1]_ discovers the fuzzy geo-referenced periodic-frequent patterns of a fuzzy geo-referenced temporal
    database: the patterns of neighbouring fuzzy items whose fuzzy support reaches minSup and whose largest period does
    not exceed maxPer. It extends the spatial search of
    :class:`~PAMI.fuzzyGeoreferencedFrequentPattern.basic.FFSPMiner.FFSPMiner` with the periodicity of
    :class:`~PAMI.fuzzyPeriodicFrequentPattern.basic.FPFPMiner.FPFPMiner`.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input fuzzy geo-referenced temporal database, whose membership degrees are given: the name or URL of a file,
        or a data frame. Each line of a text file is one transaction, written as ``ts<sep>labels:degrees``: an
        integer timestamp, the fuzzy items (labels ``item.region``, such as ``milk.L``) separated by ``sep``, a
        colon, and their membership degrees in the same order. A data frame has the columns ``TS`` (integer
        timestamps), ``Transactions`` (lists of labels) and ``fuzzyValues`` (lists of degrees). The transactions
        need not be sorted by timestamp, and several may share a timestamp.
    nFile : str, os.PathLike or pandas.DataFrame
        Neighbourhood of the items: the name or URL of a text file, or a data frame. Each line of a file is
        ``item<sep>neighbour<sep>neighbour...``, where the items are the base items without the region (``a``, not
        ``a.L``); a data frame has the columns ``items`` and ``Neighbours`` (lists of base items). An item is never
        its own neighbour.
    minSup : int, float or str
        Minimum fuzzy support (minSup), a sum of membership degrees. An int is used as it is, and a float is
        multiplied by the number of transactions. A str is read as a float (and multiplied) if it contains a decimal
        point and as an int otherwise.
    maxPer : int, float or str
        Maximum periodicity (maxPer), in the unit of the timestamps. An int is used as it is, and a float is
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("FGPFPMiner", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries a membership in [0, 1]; every line starts with an int timestamp, and the
         timestamps should not decrease from one line to the next.
       - ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line is ``item<sep>neighbour<sep>...``.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``numRegions``: an int of at least 0 (fuzzy regions kept per item; 0 keeps every region).
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``k`` (use ``numRegions``). They are still accepted, with a DeprecationWarning,
       and will be removed in a future version.

    See Also
    --------
    FFSPMiner : Fuzzy frequent spatial patterns without time.
    FPFPMiner : Fuzzy periodic-frequent patterns without neighbourhood.
    cuFGPFPMiner : Level-wise GPU version.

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

    Let :math:`ts_1 \leq ts_2 \leq \dots \leq ts_m` be the timestamps of the transactions in which a pattern
    :math:`X` occurs (two transactions with the same timestamp give a period of 0), and let :math:`ts_{max}` be the
    largest timestamp of the database. The periods of :math:`X` are :math:`ts_1 - 0`,
    the inter-arrival times :math:`ts_{j+1} - ts_j`, and :math:`ts_{max} - ts_m`; the periodicity :math:`per(X)` is the
    largest of them. Since a superset of :math:`X` occurs at a subset of these timestamps, its periodicity is not
    smaller, so that the periodicity is monotone and a pattern with :math:`per(X) > maxPer` is not extended. :math:`X`
    is a fuzzy geo-referenced periodic-frequent pattern if :math:`fsup(X) \geq minSup`, :math:`per(X) \leq maxPer` and
    its items are neighbours.

    Two items are neighbours if one is listed in the neighbourhood of the other. The patterns are grown in the order of
    the search, and a fuzzy item is appended to a pattern only if its item (the label without the region) is in the
    neighbourhood of every item already in the pattern; with a symmetric neighbourhood every two items of a pattern are
    neighbours. Since an item is not its own neighbour, a pattern never contains two regions of one item. Patterns of
    one fuzzy item need no neighbour. Before mining, the label of every fuzzy item is split at its last ``.`` into the
    item and the region, and only the ``numRegions`` regions of each item with the largest fuzzy support are kept (``k=1`` is the
    maximum scalar cardinality strategy of the fuzzy-mining literature: one representative region per item). As for
    longer patterns, the periodicity of a single fuzzy item is computed from the transactions in which its degree is
    positive.

    The fuzzy list of a pattern :math:`X` holds one element per transaction :math:`T` in which :math:`X` occurs, with
    the number and the timestamp of :math:`T`, the degree :math:`\mu_X(T)` and the remaining degree of :math:`T`, the sum of the
    degrees of the later fuzzy items of :math:`T` whose items are neighbours of the last item of :math:`X`. A candidate
    is a pattern whose fuzzy support and periodicity the algorithm computes and compares with minSup and maxPer. The
    supports in :meth:`getPatterns` are strings. The running example of
    this class adds the timestamps 1, 2, 3, 5 and 6 to the running example of the fuzzy families; a is a neighbour of b,
    and b of c.

    The program was written by B.Sai Chitra under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    FGPFP-Miner performs a depth-first search over the fuzzy lists of the patterns, as FFSP-Miner does, in which a
    pattern is extended only by fuzzy items whose items are neighbours of all its items, and the periodicity is
    computed together with the fuzzy support. The algorithm has the following steps.

    1. *Fuzzy support and periods of the fuzzy items.* The transactions are numbered in ascending order of timestamp
       (a stable sort, so that transactions with the same timestamp keep the order of the input). One scan of the
       database in this order sums the degrees of every fuzzy item into its fuzzy support and records, for every
       fuzzy item with a positive degree, the differences between its consecutive timestamps, together with the first timestamp and the gap to the last timestamp of the
       database.
    2. *Selection of the regions.* For every item only the k regions of largest fuzzy support are kept (with
       :math:`k \geq 1`). The fuzzy items whose fuzzy support is below minSup are removed, since by the
       anti-monotonicity of fuzzy support no pattern that contains them is frequent; the others are marked periodic
       if their periodicity does not exceed maxPer, and they are sorted in ascending order of fuzzy support (ties by
       name).
    3. *Fuzzy lists.* A second scan builds the fuzzy list of every remaining fuzzy item; the remaining degree of an
       element is accumulated from the end of the sorted transaction over the later fuzzy items whose items are
       neighbours of the current item.
    4. *Depth-first search.* For every pattern :math:`X` of a list, which is a candidate, :math:`X` is skipped if
       :math:`fsup(X) < minSup` or :math:`per(X) > maxPer`, since by the anti-monotonicity of fuzzy support and the
       monotonicity of periodicity no superset of :math:`X` is a desired pattern; otherwise it is output. If the sum
       of its remaining degrees is at least minSup, :math:`X` is joined with every later fuzzy item :math:`y` of the
       list whose item lies in the common neighbourhood of the items of :math:`X`. The join intersects the two
       lists by the number of the transaction (binary search), takes the minimum of the two degrees, and computes the periods of
       :math:`X \cup \{y\}` from the common timestamps, including the gap to the last timestamp of the database.
    5. *Termination.* A branch ends when its list is empty, and the patterns, their fuzzy items separated by a tab,
       are returned by :meth:`getPatterns` with their fuzzy supports.

    *Pruning bound.* Every extension :math:`X \cup \{y\}` of the subtree of :math:`X` adds a later fuzzy item whose
    item neighbours the last item of :math:`X`, and :math:`\mu_{X \cup \{y\}}(T) \leq \mu_y(T)`, which is at most the
    remaining degree of :math:`T` in the list of :math:`X`. The sum of the remaining degrees therefore bounds the
    fuzzy support of every extension, so that no desired pattern is lost when it is below minSup.

    *Running example* (minSup = 1, maxPer = 3, k = 1). The first scan keeps the representative regions a.L (2.6),
    b.M (2.2) and c.L (3.8), whereas a.M (1.4), b.H (1.8) and c.M (1.2) are deleted, and the order is b.M, a.L, c.L.
    All three are periodic, and the remaining degree of b.M is 1.8 + 1.0 + 1.0 + 1.2 = 5.0, so b.M is joined with
    its neighbours a.L and c.L. The pattern {b.M, a.L} occurs at the timestamps 1, 2 and 6, so that its period
    6 - 2 = 4 exceeds maxPer and it is rejected, whereas {b.M, c.L} (2.0, timestamps 1, 2, 5 and 6) is output.
    a.L and c.L have no later neighbour, so the search ends after five candidates, which is the value of
    :meth:`getNumberOfCandidates`, and four patterns are found.

    References
    ----------
    .. [1] P. Veena, P. Ravikumar, K. Kwangwari, R. U. Kiran, K. Goda, Y. Watanobe and K. Zettsu, "Discovering fuzzy
       geo-referenced periodic-frequent patterns in geo-referenced time series databases," in *Proc. IEEE International
       Conference on Fuzzy Systems (FUZZ-IEEE)*, 2022, pp. 1-8. https://doi.org/10.1109/FUZZ-IEEE55066.2022.9882785

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({
    ...     "TS": [1, 2, 3, 5, 6],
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
    >>> from PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner import FGPFPMiner
    >>> miner = FGPFPMiner(db, neighbours, minSup=1, maxPer=3)
    >>> miner.mine()
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern.split("\t"), round(float(support), 2))
    ['a.L'] 2.6
    ['b.M'] 2.2
    ['b.M', 'c.L'] 2.0
    ['c.L'] 3.8

    >>> miner.getPatternsAsDataFrame().shape
    (4, 2)

    From a terminal, the program reads ``inputFile``, mines it and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner inputFile outputFile neighbourFile minSup maxPer [sep]
    """

    _minSup = str()
    _maxPer = float()
    _iFile = " "
    _nFile = " "
    _sep = "\t"


    @_renamedParameters(k='numRegions')
    def __init__(self, iFile, nFile, minSup, maxPer, sep="\t", numRegions=1):
        super().__init__(iFile, nFile, minSup, maxPer, sep)
        self.oFile = None
        self._mapItemNeighbours = {}
        self._startTime = 0
        self._endTime = 0
        self._itemsCnt = 0
        self._k = numRegions
        self._minSupInput = minSup
        self._maxPerInput = maxPer
        self._itemSupData = {}
        self._mapItemSum = {}
        self._joinsCnt = 0
        self._BufferSize = 200
        self._itemSetBuffer = []
        self._finalPatterns = {}
        self._finalPeriodicPatterns = {}
        self._tidList = {}
        self._dbLen = 0

    @staticmethod
    def _itemKey(item):
        """
        A key that orders the names of the items: numbers first, by their value, then the other names as text

        :param item: name of an item
        :return: the key of the item
        :rtype: tuple
        """
        try:
            return 0, int(item), ''
        except (TypeError, ValueError):
            return 1, 0, str(item)

    def _compareItems(self, o1, o2) -> int:
        """
        A Function that sort all FFI-list in ascending order of Support

        :param o1: First FFI-list
        :type o1: _FFList
        :param o2: Second FFI-list
        :type o2: _FFList
        :return: Comparison Value
        :rtype: int
        """
        compare = self._mapItemSum[o1.item] - self._mapItemSum[o2.item]
        if compare == 0:
            key1, key2 = self._itemKey(o1.item), self._itemKey(o2.item)
            return (key1 > key2) - (key1 < key2)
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

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._transactionsDB, self._fuzzyValuesDB, self._ts = [], [], []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'FGPFPMiner', 'fuzzy temporal')
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'TS' in i:
                self._ts = [int(x) for x in self._iFile['TS'].tolist()]
            if 'Transactions' in i:
                self._transactionsDB = self._iFile['Transactions'].tolist()
            if 'fuzzyValues' in i:
                self._fuzzyValuesDB = self._iFile['fuzzyValues'].tolist()

        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    if not line.strip():
                        continue
                    line = line.decode("utf-8")
                    line = line.split("\n")[0]
                    parts = line.split(":")
                    items = parts[0].split(self._sep)
                    quantities = parts[1].split(self._sep)
                    self._ts.append(int(items[0]))
                    self._transactionsDB.append([x for x in items[1:]])
                    self._fuzzyValuesDB.append([float(x) for x in quantities])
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
                            self._ts.append(int(items[0]))
                            self._transactionsDB.append([x for x in items[1:]])
                            self._fuzzyValuesDB.append([float(x) for x in quantities])
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _mapNeighbours(self):
        """
        A function to map items to their Neighbours
        """
        self._mapItemNeighbours = {}
        if isinstance(self._nFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._nFile, 'FGPFPMiner', 'neighbourhood', argument='nFile')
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
    def startMine(self):
        """Mine the complete set of fuzzy geo-referenced periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of fuzzy geo-referenced periodic-frequent patterns from the input database.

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
        self._mapNeighbours()
        self._creatingItemSets()
        self._finalPatterns, self._finalPeriodicPatterns = {}, {}
        self._itemSupData, self._mapItemSum, self._tidList, self._itemSetBuffer, self._dbLen = {}, {}, {}, [], 0
        self._mapItemNeighbours = {item: set(n) - {item} for item, n in self._mapItemNeighbours.items()}
        self._lastTS = max(self._ts, default=0)
        recent_occur = {}
        # the transactions are visited in ascending order of timestamp (a stable sort), so that the periods are the
        # gaps between consecutive occurrences whatever the order of the input, and the fuzzy lists are identified by
        # the position of the transaction in this order, so that transactions that share a timestamp stay apart
        self._order = sorted(range(len(self._transactionsDB)), key=lambda line: self._ts[line])
        for line in self._order:
            item_list = self._transactionsDB[line]
            fuzzyValues_list = self._fuzzyValuesDB[line]
            ts = self._ts[line]
            self._dbLen += 1
            """
            The section below is for:
            1.Finding the support of each item's region in the entire database
            2.Finding the periodic patterns of the data
            3.Trimming off the patterns whose support is less than minSupport
            """
            for i in range(0, len(item_list)):
                item = item_list[i]
                fuzzy_ref = fuzzyValues_list[i]
                # the periods count only the transactions in which the degree is positive
                if fuzzy_ref > 0:
                    if item in self._tidList:
                        self._tidList[item].append(ts - recent_occur[item][-1])
                        recent_occur[item].append(ts)
                    else:
                        self._tidList[item] = [ts]
                        recent_occur[item] = [ts]
                if item in self._itemSupData:
                    self._itemSupData[item] += fuzzy_ref
                else:
                    self._itemSupData[item] = fuzzy_ref
        for item in self._tidList.keys():
            self._tidList[item].append(self._lastTS - recent_occur[item][-1])
        del recent_occur
        """
        Using Maximum Scalar Cardinality Value strategy to narrow down search space and generate candidate fuzzy periodic-frequent items. 
        Step1. Identify the regional representative (region with max support). This is the representative that will be tested to see if its greater than given minSup
        Step2. prune out all items whose regional support is less than the given minSup
        Step3. At the end, sort the list of stored Candidate Frequent-Periodic Patterns in ascending order
        """

        exactSums = _fuzzy._exactLabelSums(self._transactionsDB, self._fuzzyValuesDB)
        if self._k >= 1:
            # the default, 1, keeps the region of maximum scalar cardinality
            kept = _fuzzy._rankedRegions(self._itemSupData, self._k, self._dbLen, exactSums).values()
            kept = {label for labels in kept for label in labels}
            self._itemSupData = {label: support for label, support in self._itemSupData.items() if label in kept}

        listOfFFList = []
        mapItemsToFFLIST = {}
        self._minSup = self._convert(self._minSupInput)
        self._maxPer = self._convert(self._maxPerInput)
        # the resting values are sums of the degrees of a transaction
        width = max(map(len, self._transactionsDB), default=0)
        minSup = _fuzzy._ExactMinSup(self._minSupInput, self._minSup, self._dbLen, width)
        for item in minSup.frequentLabels(self._itemSupData, exactSums):
            self._mapItemSum[item] = self._itemSupData[item]
            fuList = _FFList(item)
            if self._tidList.get(item) and self._maxPer >= max(self._tidList[item]):
                fuList.isPeriodic = True
            mapItemsToFFLIST[item] = fuList
            listOfFFList.append(fuList)
        del self._itemSupData
        del self._tidList
        listOfFFList.sort(key=_ab._functools.cmp_to_key(self._compareItems))
        for tid, j in enumerate(self._order):
            ts = self._ts[j]
            revisedTransaction = []
            for item, fuzzy_ref in zip(self._transactionsDB[j], self._fuzzyValuesDB[j]):
                if item in self._mapItemSum and fuzzy_ref > 0:
                    pair = _Pair()
                    pair.item = item
                    pair.quantity = fuzzy_ref
                    revisedTransaction.append(pair)
            revisedTransaction.sort(key=_ab._functools.cmp_to_key(self._compareItems))
            qaunt = {}
            for i in range(len(revisedTransaction) - 1, -1, -1):
                pair = revisedTransaction[i]
                base = _baseItem(pair.item)
                remainingUtility = sum(qaunt[n] for n in self._mapItemNeighbours.get(base, ()) if n in qaunt)
                qaunt[base] = qaunt.get(base, 0) + pair.quantity
                FFListObject = mapItemsToFFLIST[pair.item]
                element = _Element(tid, pair.quantity, remainingUtility, ts)
                FFListObject.addElement(element)
            del qaunt
        itemNeighbours = set().union(*self._mapItemNeighbours.values())
        self._FSFIMining(self._itemSetBuffer, 0, listOfFFList, minSup, itemNeighbours)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

    def _FSFIMining(self, prefix, prefixLen, FSFIM, minSup, itemNeighbours):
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
            _FFListObject1 = FSFIM[i]
            self._recordCandidate(tuple(prefix[:prefixLen]) + (_FFListObject1.item,))
            if not _FFListObject1.isPeriodic:
                continue   # no superset can be periodic
            support, reached = minSup.reaches(_FFListObject1.sumIUtil,
                                              lambda: [e.iUtils for e in _FFListObject1.elements])
            if not reached:
                continue   # no superset can be frequent
            self._WriteOut(prefix, prefixLen, _FFListObject1, support)
            if _FFListObject1.sumRUtil >= minSup.lower:
                newNeighbourList = self._Intersection(self._mapItemNeighbours.get(_baseItem(_FFListObject1.item)), itemNeighbours)
                exULs = []
                for j in range(i + 1, len(FSFIM)):
                    _FFListObject2 = FSFIM[j]
                    if _baseItem(_FFListObject2.item) in newNeighbourList:
                        exULs.append(self._construct(_FFListObject1, _FFListObject2))
                        self._joinsCnt += 1
                self._itemSetBuffer[prefixLen:] = [_FFListObject1.item]
                self._FSFIMining(self._itemSetBuffer, prefixLen + 1, exULs, minSup, newNeighbourList)

    def _Intersection(self, neighbourX, neighbourY):
        """
        A function to get common neighbours from 2 itemSets

        :param neighbourX: the set of neighbours of itemSet 1
        :type neighbourX: set or list
        :param neighbourY: the set of neighbours of itemSet 2
        :type neighbourY: set or list
        :return : set of common neighbours of 2 itemSets
        :rtype :set
        """
        if neighbourX is None or neighbourY is None:
            return set()
        return neighbourX & neighbourY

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

    def _construct(self, _FFListObject1, _FFListObject2):
        """
        A function to construct a new Fuzzy itemSet from 2 fuzzy itemSets

        :param _FFListObject1:the itemSet px
        :type _FFListObject1:FFI-List
        :param _FFListObject2:itemSet py
        :type _FFListObject2:FFI-List
        :return :the itemSet of pxy(px and py)
        :rtype :FFI-List
        """
        recent_occur, first_occur, tid = 0, 0, 0
        periodlist = []
        _newFFListObject = _FFList(_FFListObject2.item)
        for Ob1Element in _FFListObject1.elements:
            Ob2Element = self._findElementWithTID(_FFListObject2, Ob1Element.tid)
            if Ob2Element is None:
                continue
            tid = Ob1Element.ts
            if len(periodlist) == 0:
                periodlist.append(abs(first_occur - tid))
                recent_occur = tid
            else:
                periodlist.append(tid - recent_occur)
                recent_occur = tid
            newElement = _Element(Ob1Element.tid, min([Ob1Element.iUtils, Ob2Element.iUtils], key=lambda x: float(x)),
                                  Ob2Element.rUtils, Ob1Element.ts)
            _newFFListObject.addElement(newElement)

        if periodlist:
            periodlist.append(self._lastTS - recent_occur)   # from the last occurrence to the end of the database
        if periodlist and self._maxPer >= max(periodlist):
            _newFFListObject.isPeriodic = True
        else:
            _newFFListObject.isPeriodic = False
        return _newFFListObject

    def _findElementWithTID(self, uList, tid):
        """
        To find element with same tid as given

        :param uList:fuzzyList
        :type uList:FFI-List
        :param tid: number of the transaction (see _Element)
        :type tid:int
        :return:element tid as given
        :rtype: element if exist or None
        """
        List = uList.elements
        first = 0
        last = len(List) - 1
        while first <= last:
            mid = (first + last) >> 1
            if List[mid].tid < tid:
                first = mid + 1
            elif List[mid].tid > tid:
                last = mid - 1
            else:
                return List[mid]
        return None

    def _WriteOut(self, prefix, prefixLen, _FFListObject, sumIUtil):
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
        """
        item = _FFListObject.item
        self._itemsCnt += 1
        res = ""
        for i in range(0, prefixLen):
            res += str(prefix[i]) + "\t"
        res += str(item)
        res1 = str(sumIUtil)
        self._finalPatterns[res] = res1

        if _FFListObject.isPeriodic:
            self._finalPeriodicPatterns[res] = res1

    def getPatternsAsDataFrame(self):
        """Return the fuzzy geo-referenced periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the fuzzy items of the pattern joined by a space) and ``Support``:

            * ``Support`` (str) -- fuzzy support of the pattern, as a string
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPeriodicPatterns.items():
            data.append([a.replace('\t', ' '), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataFrame

    def getPatterns(self):
        """Return the fuzzy geo-referenced periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the labels of the fuzzy items of the pattern joined by a tab) to the fuzzy support of the pattern (str).
        """
        return self._finalPeriodicPatterns

    def save(self, outFile, fileFormat="csv"):
        """Write the fuzzy geo-referenced periodic-frequent patterns to a file.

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
        keylist = (self._finalPatterns.keys())
        writer = open(self.oFile, 'w+')
        for x in keylist:
            patternsAndSupport = x.strip() + ":" + str(self._finalPatterns[x])
            writer.write("%s \n" % patternsAndSupport)

    def printResults(self):
        """Print the number of fuzzy geo-referenced periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Spatial Fuzzy Periodic-Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _a = _ab._sys.argv
    if len(_a) in (6, 7):
        _ap = FGPFPMiner(_a[1], _a[3], _a[4], _a[5], _a[6] if len(_a) == 7 else "\t")
        _ap.mine()
        _ap.save(_a[2])
        _ap.printResults()
    else:
        print("Usage: python -m PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner "
              "inputFile outputFile neighbourFile minSup maxPer [sep]")
        _ab._sys.exit(1)
