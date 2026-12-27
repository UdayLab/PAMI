"""cuFGPFPMiner: fuzzy geo-referenced periodic-frequent pattern mining on a GPU.

The algorithm is implemented by the class :class:`cuFGPFPMiner`.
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
"""

from deprecated import deprecated
from PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.cuda import abstract as _ab
# import abstract as _ab


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI._aprioriJoin import aprioriJoin as _aprioriJoin
from PAMI import _databaseIO as _dbIO
from PAMI import _fuzzySupport as _fs
from PAMI._parameterNames import renamedParameters as _renamedParameters
from PAMI.fuzzyFrequentPattern.basic import abstract as _fuzzy


class cuFGPFPMiner(CandidatePatternsMixin, _ab._fuzzySpatialFrequentPatterns):
    r"""Fuzzy geo-referenced periodic-frequent pattern mining on a GPU with the cuFGPFPMiner algorithm.

    cuFGPFPMiner discovers fuzzy geo-referenced periodic-frequent patterns [1]_ with the level-wise GPU search of
    :class:`~PAMI.fuzzyGeoreferencedFrequentPattern.cuda.cuFFSPMiner.cuFFSPMiner` [2]_, to which it adds a CUDA kernel
    that computes the largest period of every candidate.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input fuzzy geo-referenced temporal database, whose membership degrees are given: the name or URL of a file,
        or a data frame. Each line of a text file is one transaction, written as ``ts<sep>labels:degrees``: an
        integer timestamp, the fuzzy items (labels ``item.region``, such as ``milk.L``) separated by ``sep``, a
        colon, and their membership degrees in the same order. A data frame has the columns ``TS`` (integer
        timestamps), ``Transactions`` (lists of labels) and ``fuzzyValues`` (lists of degrees). The transactions
        must be sorted by timestamp.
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
    numRegions : int or None, default=0
        Number of fuzzy regions kept per item, as in FGPFPMiner: the label of a fuzzy item is split at its last
        ``.`` into the item and the region, and for every item only the k regions with the largest fuzzy support
        (scalar cardinality) are kept, ties in the order of first occurrence; the other regions are removed before
        mining. k=1 keeps the representative region of every item (the default of FGPFPMiner); None or a k smaller
        than 1 keeps every region, which is the default here.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("cuFGPFPMiner", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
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
       - ``numRegions``: None or an int of at least 0 (fuzzy regions kept per item; None or 0, the default, keeps
         every region).
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``k`` (use ``numRegions``). They are still accepted, with a DeprecationWarning,
       and will be removed in a future version.

    See Also
    --------
    FGPFPMiner : Depth-first CPU version.
    cuFPFPMiner : GPU fuzzy periodic-frequent patterns.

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

    Two items are neighbours if one is listed in the neighbourhood of the other. The fuzzy items of a pattern are kept
    in ascending order of their labels, and a fuzzy item follows the others only if its item (the label without the
    region) is in the neighbourhood of the item of every fuzzy item before it; with a symmetric neighbourhood every two
    items of a pattern are neighbours. Since an item is not its own neighbour, a pattern never contains two regions of
    one item. Patterns of one fuzzy item need no neighbour.

    Let :math:`ts_1 \leq ts_2 \leq \dots \leq ts_m` be the timestamps of the transactions at which the degree of a
    pattern :math:`X` is positive, and let :math:`ts_{max}` be the largest timestamp of the database. As in
    :class:`~PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner.FGPFPMiner`, the periods of :math:`X` are
    :math:`ts_1 - 0`, the inter-arrival times :math:`ts_{j+1} - ts_j`, and :math:`ts_{max} - ts_m`, and the periodicity
    is the largest of them, and :math:`X` is a fuzzy geo-referenced periodic-frequent pattern if :math:`fsup(X) \geq
    minSup`, its periodicity does not exceed maxPer and its items are neighbours. A candidate is a pattern whose fuzzy
    support the algorithm computes and compares with minSup. The keys of :meth:`getPatterns` are sorted tuples, and the
    values are fuzzy supports only.

    The degree vectors and the fuzzy supports are in double precision (float64). Since the GPU adds the degrees in
    another order than a sequential sum, and minSup is rounded when a proportion is multiplied by the number of
    transactions, a fuzzy support within the bound of these rounding errors of minSup (a few units in the last place
    per transaction) is recomputed on the CPU with exact rational arithmetic, from the decimal values of the
    degrees, and compared with the exact minSup; a support equal to minSup by definition, such as
    :math:`0.1 + 0.2 + 0.3` at minSup = 0.2 with three transactions, therefore reaches minSup (see
    :mod:`PAMI._fuzzySupport`). The vectors take :math:`8 |FDB|` bytes of device memory per fuzzy item, twice as
    much as in single precision.
    The periods are computed in double precision as well, so that integer timestamps below :math:`2^{53}` are exact.

    The transactions are ordered by timestamp after reading, stably, so that transactions with one timestamp keep
    their input order; the degree vectors are indexed in this order. Transactions with one timestamp count
    separately in the fuzzy support, and the period between them is 0, as in the CPU miner.

    The class needs an NVIDIA GPU and the package ``cupy``; it uses device 0. Without ``cupy`` the module cannot be
    imported, so that the example below is not run by the tests. Its output was obtained by compiling the CUDA C
    source of the kernels with g++ and running it on the CPU, one call per thread of the launch grid.

    The program was written by Mithun Thangaraj under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    cuFGPFPMiner performs a level-wise (breadth-first) search in which every pattern is represented by a dense vector
    of its degrees in the transactions, so that the fuzzy supports and the periods of all candidates of a level are
    computed by CUDA kernels in parallel. The algorithm has the following steps.

    1. *Degree vectors of the fuzzy items.* One pass over the transactions builds, for every fuzzy item, a vector of
       length :math:`|FDB|` that holds its degree in every transaction (0 where it is absent). With ``k >= 1`` only
       the k regions of every item with the largest fuzzy support are kept, as in FGPFPMiner; by default every
       region is used. Every fuzzy item kept is a candidate.
    2. *Periodic-frequent fuzzy items.* The fuzzy support of an item is the sum of its vector, and its periodicity
       is computed from the timestamps of its positive entries. The items that reach minSup and maxPer are output
       and kept on the GPU, together with the neighbourhood of their item, as the first level.
    3. *Candidate generation.* The patterns of a level, sorted tuples of labels, are joined as in Apriori: two
       patterns that share all but their last fuzzy item are joined if the item of the last fuzzy item of the second
       is in the common neighbourhood of the items of the first, and the union is discarded before its fuzzy support
       is computed unless every subset with one fuzzy item less is a pattern of the level (the prune step). Every
       remaining union is a candidate.
    4. *Support and period kernels.* For every candidate a thread block sums the element-wise minimum of the two
       vectors, which is the fuzzy support under the minimum t-norm, in double precision; a support within its
       rounding error of minSup is recomputed exactly on the CPU. The candidates below minSup are discarded, since by
       the anti-monotonicity of fuzzy support no superset of them is frequent. For the others the minimum vector is
       materialised, a second kernel computes its periodicity (the largest gap between consecutive positive entries,
       including the gap from 0 to the first and from the last to the largest timestamp of the database), and the
       candidate is output if it does not exceed maxPer.
    5. *Next level and termination.* Every output candidate forms the next level with the intersection of the
       neighbourhoods as its common neighbourhood; as in FGPFPMiner, a pattern whose periodicity exceeds maxPer is
       not extended. The search ends when a level is empty.

    *Pruning and completeness.* The fuzzy support is anti-monotone and the periodicity is monotone (a superset
    occurs at a subset of the timestamps, so that each of its periods is a sum of periods of the pattern), and every
    subset of a pattern satisfies the neighbourhood condition when the pattern does. Hence a pattern below minSup or
    above maxPer has no reported superset, and the prune step loses no pattern; a reported pattern with
    :math:`l + 1` fuzzy items is the join of its two subsets that omit one of its last two fuzzy items, which are
    reported, so that it is generated exactly once.

    *Invariant.* Every pattern of a level :math:`l` has :math:`l` fuzzy items, a fuzzy support of at least minSup, a
    periodicity of at most maxPer, and items that are neighbours of the items before them.

    *Running example* (minSup = 2, maxPer = 3; computed by running the CUDA C source of the kernels on the CPU, since
    no GPU is available here). The six fuzzy items are candidates; a.L (2.6), b.M (2.2) and c.L (3.8) reach minSup and
    are periodic, with periodicities 3, 3 and 2, whereas a.M (1.4), b.H (1.8) and c.M (1.2) are discarded. The joins of
    the first level produce {a.L, b.M}, whose fuzzy support 0.6 + 0.2 + 0.4 = 1.2 is below minSup, and {b.M, c.L}, whose
    fuzzy support 0.6 + 0.2 + 0.4 + 0.8 = 2.0 reaches minSup and whose periodicity is 3, whereas {a.L, c.L} is not
    generated, since a and c are not neighbours. The third level is empty, so that :meth:`getNumberOfCandidates` returns
    8 and four patterns are found.

    References
    ----------
    .. [1] P. Veena, P. Ravikumar, K. Kwangwari, R. U. Kiran, K. Goda, Y. Watanobe and K. Zettsu, "Discovering fuzzy
       geo-referenced periodic-frequent patterns in geo-referenced time series databases," in *Proc. IEEE International
       Conference on Fuzzy Systems (FUZZ-IEEE)*, 2022, pp. 1-8. https://doi.org/10.1109/FUZZ-IEEE55066.2022.9882785
    .. [2] P. Veena, B. S. Chithra, R. U. Kiran, S. Agarwal and K. Zettsu, "Discovering fuzzy frequent spatial patterns
       in large quantitative spatiotemporal databases," in *Proc. IEEE International Conference on Fuzzy Systems
       (FUZZ-IEEE)*, 2021, pp. 1-8. https://doi.org/10.1109/FUZZ45933.2021.9494594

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
    >>> from PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.cuda.cuFGPFPMiner import cuFGPFPMiner  # doctest: +SKIP
    >>> miner = cuFGPFPMiner(db, neighbours, minSup=2, maxPer=3)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Fuzzy spatial periodic frequent patterns were generated successfully using cuFGPFPMiner algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):  # doctest: +SKIP
    ...     print(pattern, round(support, 2))
    ('a.L',) 2.6
    ('b.M',) 2.2
    ('b.M', 'c.L') 2.0
    ('c.L',) 3.8

    From a terminal, the program reads ``inputFile``, mines it and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.cuda.cuFGPFPMiner inputFile outputFile neighbourFile minSup maxPer [sep]
    """

    _minSup = float()
    _maxPer = float()
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _nFile = " "
    _oFile = " "
    _sep = "\t"
    _memoryUSS = float()
    _memoryRSS = float()
    _dbLen = 0

    @_renamedParameters(k='numRegions')
    def __init__(self, iFile, nFile, minSup, maxPer, sep="\t", numRegions=0):
        self._finalPatterns = {}
        self._transactions = []
        self._fuzzyValues = []
        self._ts = []
        self._mapItemNeighbours = {}
        super().__init__(iFile, nFile, minSup, maxPer, sep)
        self._k = numRegions

    # double-precision fuzzy supports; see PAMI._fuzzySupport
    _supportKernel = _ab._cp.RawKernel(_fs.SUPPORT_KERNEL, 'supportKernel')

    _periodKernel = _ab._cp.RawKernel(r'''

    extern "C" __global__

    void periodKernel(const double *matrix, const double *ts, double *maxPeriods,
                      unsigned int numElements, unsigned int numRows, double lastTs)
    {
        unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
        if (r >= numRows) return;
        const double *row = matrix + (unsigned long long)r * numElements;
        double prev = 0.0;
        double maxGap = 0.0;
        for (unsigned int t = 0; t < numElements; t++)
        {
            if (row[t] > 0.0)
            {
                double gap = ts[t] - prev;
                if (gap > maxGap) maxGap = gap;
                prev = ts[t];
            }
        }
        if (lastTs - prev > maxGap) maxGap = lastTs - prev;
        maxPeriods[r] = maxGap;
    }

    ''', 'periodKernel')

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable.
        Items are read as pre-fuzzified `item.region` labels, each paired with its fuzzy membership value.
        The first token of every line is the timestamp of that transaction.
        """
        self._transactions, self._fuzzyValues, self._ts = [], [], []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'cuFGPFPMiner', 'fuzzy temporal')
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'TS' in i:
                self._ts = self._iFile['TS'].tolist()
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
                    items = [x for x in parts[0].split(self._sep) if x]
                    quantities = [float(x) for x in parts[1].split(self._sep) if x]
                    self._ts.append(int(items[0]))
                    self._transactions.append(items[1:])
                    self._fuzzyValues.append(quantities)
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
                            items = [x for x in parts[0].split(self._sep) if x]
                            quantities = [float(x) for x in parts[1].split(self._sep) if x]
                            self._ts.append(int(items[0]))
                            self._transactions.append(items[1:])
                            self._fuzzyValues.append(quantities)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _mapNeighbours(self):
        """
        Storing the spatial neighbours of every base item from the neighbourhood file.
        """
        self._mapItemNeighbours = {}
        if isinstance(self._nFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._nFile, 'cuFGPFPMiner', 'neighbourhood', argument='nFile')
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
                    item = parts[0]
                    self._mapItemNeighbours[item] = parts[1:]
            else:
                try:
                    with _dbIO.openDatabase(self._nFile, self._sep) as f:
                        for line in f:
                            line = line.split("\n")[0]
                            parts = [i.rstrip() for i in line.split(self._sep)]
                            item = parts[0]
                            self._mapItemNeighbours[item] = parts[1:]
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _convert(self, value):
        """

        To convert the user specified maxPer value

        :param value: user specified maxPer value

        :type value: int or float or str

        :return: converted type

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

    def arraysAndItems(self, minSup=None, maxPer=None):
        """Build the degree vector of every fuzzy item and return those of the items that reach minSup."""
        if minSup is None:
            minSup = self._convert(self._minSup)
        # the exact minSup, for the supports that are too close to minSup for a comparison of doubles
        self._minSupExact = _fs.exactThreshold(self._minSup, minSup, self._dbLen)
        if maxPer is None:
            maxPer = self._convert(self._maxPer)
        ArraysAndItems = {}
        labelSupport = {}

        for i in range(self._dbLen):
            for item, fuzzyValue in zip(self._transactions[i], self._fuzzyValues[i]):
                j = (item,)
                if j not in ArraysAndItems:
                    ArraysAndItems[j] = _ab._np.zeros(self._dbLen, dtype=_ab._np.float64)
                    labelSupport[item] = 0
                ArraysAndItems[j][i] = fuzzyValue
                labelSupport[item] += fuzzyValue

        if self._k is not None and self._k >= 1:
            # keep the k regions of every item with the largest fuzzy support (scalar cardinality), compared exactly
            # when they are within their rounding errors, ties in the order of first occurrence, as FGPFPMiner does
            regions = _fuzzy._rankedRegions(labelSupport, self._k, self._dbLen, lambda labels: {
                label: _fs.exactSupport(ArraysAndItems[(label,)]) for label in labels})
            kept = {label for labels in regions.values() for label in labels}
            ArraysAndItems = {k: v for k, v in ArraysAndItems.items() if k[0] in kept}

        lastTs = max(self._ts, default=0)
        # the degree vectors on the CPU, for the exact supports of candidates close to minSup
        self._hostVectors = ArraysAndItems
        self._commonNeighbours = {}
        newArraysAndItems = {}

        self._recordCandidates(ArraysAndItems)
        for k, v in ArraysAndItems.items():
            # minSup is compared exactly when the support is within its rounding error of minSup
            supports, reached = _fs.decide(float(v.sum()), self._dbLen, minSup, self._minSupExact, lambda p: v)
            support = float(supports[0])
            if reached[0]:
                # periods: from 0 to the first occurrence, between occurrences, and to the end of the database
                maxPeriod = 0
                prev = 0
                for idx in _ab._np.nonzero(v)[0]:
                    t = self._ts[idx]
                    maxPeriod = max(maxPeriod, t - prev)
                    prev = t
                maxPeriod = max(maxPeriod, lastTs - prev)
                if maxPeriod <= maxPer:
                    # a periodicity above maxPer only grows in a superset, so that only the
                    # periodic-frequent fuzzy items are extended
                    self._finalPatterns[k] = support
                    baseItem = self._baseItem(k[0])
                    self._commonNeighbours[k] = set(self._mapItemNeighbours.get(baseItem, []))
                    newArraysAndItems[k] = _ab._cp.array(v)

        return newArraysAndItems

    def _maxPeriods(self, matrix):
        """
        Computes the maximum periodicity of every row of a fuzzy value matrix on the GPU.
        A row's periods are the gaps between the timestamps of its consecutive non-zero
        entries, including the gap from time 0 to the first occurrence and the gap from the
        last occurrence to the last timestamp of the database.

        :param matrix: cupy matrix of fuzzy values, one candidate pattern per row
        :return: numpy array with the maximum period of each row
        """
        numRows = matrix.shape[0]
        tsArr = _ab._cp.asarray(self._ts, dtype=_ab._cp.float64)
        maxPeriods = _ab._cp.zeros(numRows, dtype=_ab._cp.float64)
        threads = 256
        blocks = (numRows + threads - 1) // threads
        self._periodKernel((blocks,), (threads,),
                           (matrix, tsArr, maxPeriods,
                            _ab._np.uint32(self._dbLen), _ab._np.uint32(numRows),
                            _ab._np.float64(max(self._ts, default=0))))
        return maxPeriods.get()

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
        _ab._cp.cuda.Device(0).use()
        self._startTime = _ab._time.time()
        self._creatingItemSets()
        # the transactions in the order of their timestamps (stable, so that transactions with one timestamp keep
        # their input order): the degree vectors are indexed by this order, and the periods are the differences of
        # the timestamps of consecutive non-zero entries, 0 for two transactions with one timestamp
        order = sorted(range(len(self._ts)), key=lambda line: int(self._ts[line]))
        self._ts = [int(self._ts[line]) for line in order]
        self._transactions = [self._transactions[line] for line in order]
        self._fuzzyValues = [self._fuzzyValues[line] for line in order]
        self._mapNeighbours()
        # an item is never its own neighbour
        self._mapItemNeighbours = {item: set(n) - {item} for item, n in self._mapItemNeighbours.items()}
        self._dbLen = len(self._transactions)
        self._finalPatterns = {}
        minSup = self._convert(self._minSup)
        maxPer = self._convert(self._maxPer)

        ArraysAndItems = self.arraysAndItems(minSup, maxPer)

        while len(ArraysAndItems) > 0:
            newArraysAndItems = {}
            newCommonNeighbours = {}
            keys = list(ArraysAndItems.keys())

            # join the patterns that share all fuzzy items but the last (in ascending order) when the
            # item of the last fuzzy item of keys[j] is a common neighbour of the items of keys[i], and
            # prune the unions with a subset that is not a pattern of the level (Apriori-gen)
            pairsA, pairsB, unions, newItemOf = [], [], [], {}
            for i, j, union in _aprioriJoin(keys):
                newItem = union[-1]
                if self._baseItem(newItem) not in self._commonNeighbours[keys[i]]:
                    continue
                pairsA.append(i)
                pairsB.append(j)
                unions.append(union)
                self._recordCandidate(union)
                newItemOf[union] = newItem

            if len(pairsA) > 0:
                numPairs = len(pairsA)
                matrix = _ab._cp.stack(list(ArraysAndItems.values()))
                pairsA = _ab._np.asarray(pairsA, dtype=_ab._np.uint32)
                pairsB = _ab._np.asarray(pairsB, dtype=_ab._np.uint32)
                supports = _ab._cp.zeros(numPairs, dtype=_ab._cp.float64)
                self._supportKernel((numPairs,), (256,),
                                    (matrix, _ab._cp.array(pairsA), _ab._cp.array(pairsB), supports,
                                     _ab._np.uint32(self._dbLen), _ab._np.uint32(numPairs)))
                # a support within its rounding error of minSup is recomputed exactly on the CPU
                supports, reached = _fs.decide(supports.get(), self._dbLen, minSup, self._minSupExact,
                                               lambda p: _fs.degreesOf(
                                                   self._hostVectors[(label,)] for label in unions[p]))

                survivors = _ab._np.flatnonzero(reached)
                if len(survivors) > 0:
                    survA = _ab._cp.array(pairsA[survivors])
                    survB = _ab._cp.array(pairsB[survivors])
                    newMatrix = _ab._cp.minimum(matrix[survA], matrix[survB])
                    maxPeriods = self._maxPeriods(newMatrix)
                    for row, idx in enumerate(survivors):
                        union = unions[idx]
                        keyA = keys[pairsA[idx]]
                        newItem = newItemOf[union]
                        newCommonNeighbours[union] = self._commonNeighbours[keyA] & set(
                            self._mapItemNeighbours.get(self._baseItem(newItem), []))
                        if maxPeriods[row] <= maxPer:
                            self._finalPatterns[union] = float(supports[idx])
                            newArraysAndItems[union] = newMatrix[row]

            ArraysAndItems = newArraysAndItems
            self._commonNeighbours = newCommonNeighbours

        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Fuzzy spatial periodic frequent patterns were generated successfully using cuFGPFPMiner algorithm ")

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
        """Return the fuzzy geo-referenced periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the labels of the fuzzy items of the pattern joined by a tab) and ``Support``:

            * ``Support`` (float) -- fuzzy support of the pattern
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append(["\t".join(a), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataFrame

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
        self._oFile = outFile
        writer = open(self._oFile, 'w+')
        for x, y in self._finalPatterns.items():
            s1 = "\t".join(x) + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the fuzzy geo-referenced periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the labels of the fuzzy items of the pattern, sorted) to the support of the pattern (float).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of fuzzy geo-referenced periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Fuzzy Spatial Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in s:", self.getRuntime())

if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 6 or len(_ab._sys.argv) == 7:
        if len(_ab._sys.argv) == 7:
            _ap = cuFGPFPMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5], _ab._sys.argv[6])
        if len(_ab._sys.argv) == 6:
            _ap = cuFGPFPMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        _ap.mine()
        print("Total number of Fuzzy Spatial Periodic Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in s:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.cuda.cuFGPFPMiner "
              "inputFile outputFile neighbourFile minSup maxPer [sep]")
        _ab._sys.exit(1)
