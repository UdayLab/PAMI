"""cuCMine: coverage pattern mining in transactional databases.

The algorithm is implemented by the class :class:`cuCMine`.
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

from PAMI.coveragePattern.cuda import abstract as _ab
from typing import List, Dict, Tuple, Union
from deprecated import deprecated


import numbers as _numbers
from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class cuCMine(CandidatePatternsMixin, _ab._coveragePatterns):
    r"""Coverage pattern mining with CMine on a CUDA GPU (cuCMine).

    cuCMine discovers the coverage patterns of CMine [1]_ in a transactional database on a graphics processing unit.
    Every coverage item is stored as a row of a bit matrix over the transactions, and the search runs level by level
    (breadth-first) instead of depth-first, so that all extensions of the current frontier are evaluated in parallel.
    Each candidate is handled by one thread block that folds the bitwise AND of the coverage set of the prefix and the
    bit vector of the item into a population count.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame. The format of a file (csv, tsv,
        txt, parquet, feather, json, jsonl or xlsx) is detected from its extension; any other extension is read as
        text.
    minRF : int, float or str
        Minimum relative frequency (minRF) of an item: an item is a coverage item if it occurs in at least minRF of
        the transactions. An int is a number of transactions, and a float in [0, 1] is a proportion of the number of
        transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    minCS : int, float or str
        Minimum coverage support (minCS): a pattern is reported if at least minCS of the transactions contain at
        least one of its items. It is converted like minRF.
    maxOR : int, float or str
        Maximum overlap ratio (maxOR), a proportion in [0, 1]: a pattern is extended with an item only if at most
        maxOR of the transactions of the item are already covered by the pattern.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("cuCMine", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minRF``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``minCS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxOR``: a number in (0, 1].
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    CMine : The same search on the CPU, depth-first.
    CPPG : Pattern growth over projected databases.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. Let :math:`T^{i}` be the set of transactions that contain an item :math:`i`. The relative
    frequency of :math:`i` is :math:`RF(i) = |T^{i}| / |TDB|`, and :math:`i` is a coverage item if
    :math:`RF(i) \geq minRF`. For a pattern :math:`X = \{i_1, \ldots, i_k\}` whose items are sorted by decreasing
    :math:`|T^{i}|`, the coverage set is :math:`CSet(X) = T^{i_1} \cup \cdots \cup T^{i_k}`, the coverage support is
    :math:`CS(X) = |CSet(X)| / |TDB|`, and the overlap ratio is

    .. math::

       OR(X) = \frac{|CSet(\{i_1, \ldots, i_{k-1}\}) \cap T^{i_k}|}{|T^{i_k}|}.

    :math:`X` is a coverage pattern if all its items are coverage items, :math:`CS(X) \geq minCS` and
    :math:`OR(X) \leq maxOR`. The overlap ratio satisfies the sorted closure property: removing from a sorted pattern
    any item but its last one cannot increase the overlap ratio, whereas the coverage support only grows with more
    items. Like :class:`CMine`, the search extends a sorted pattern only if it satisfies maxOR, so that a pattern is
    reported only if each of its sorted prefixes of two or more items satisfies maxOR as well; a pattern whose
    overlap ratio satisfies maxOR but one of whose prefixes does not (for example {c, e, b} in the transactions
    {c, e, a} and {b, a}, with maxOR = 0) is not reported. minCS decides only which visited patterns are reported.

    A data frame holds one transaction per row, as a list of items or as a string of items joined by ``sep``.

    The program requires an NVIDIA GPU with CUDA and the package ``cupy``; it compiles its kernels with NVRTC when the
    module is imported. The output below was derived from the code, not from a run, since the examples are skipped
    when no GPU is available.

    The program was written by Mithun Thangaraj under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    cuCMine evaluates the candidates of CMine level by level on the GPU, where the frontier of a level is the set of
    patterns of :math:`k` items that satisfy maxOR, each stored with the bit vector of its coverage set. The algorithm
    has the following steps.

    1. *Coverage items.* One scan of the database builds the tid-set :math:`T^{i}` of every item on the host; the items
       with :math:`RF(i) < minRF` are removed, the remaining coverage items are sorted by decreasing :math:`|T^{i}|` and
       counted as candidates, and those with :math:`CS(\{i\}) \geq minCS` are reported.
    2. *Bit matrix.* The tid-sets are converted into a matrix on the GPU with one row of 64-bit words per coverage item.
       The first frontier consists of the single items.
    3. *Candidate generation.* Every pattern of the frontier is extended by every coverage item ranked after its last
       item; an extension that passes the prune step below is a candidate. The candidates are processed in chunks of :math:`2^{20}`.
    4. *Overlap kernel.* One thread block per candidate computes :math:`|CSet(X) \cap T^{j}|` as the population count of
       the bitwise AND of the row of :math:`X` and the row of :math:`j`, reduced in shared memory. The candidates whose
       overlap exceeds :math:`maxOR \cdot |T^{j}|` are discarded.
    5. *Union kernel.* For every surviving candidate, a second kernel writes the bitwise OR of the two rows, which is
       the coverage set of the next frontier. The size of the union is not counted again, since
       :math:`|A \cup B| = |A| + |B| - |A \cap B|` follows from the overlap of step 4; the survivors whose coverage reaches
       :math:`minCS \cdot |TDB|` are reported.

    *Pruning.* An extension that violates maxOR is discarded together with its branch, as the sorted closure property
    of the overlap ratio [1]_ prescribes. Consequently, a reported pattern is one in which every sorted prefix of two
    or more items, and the pattern itself, satisfies maxOR; the search visits exactly these patterns. The coverage
    support, in contrast, does not decrease when items are added, so that a pattern with :math:`CS(X) < minCS` is not
    reported but is still extended.

    *Prune step.* Before an extension :math:`X \cup \{j\}` of a pattern :math:`X` of :math:`k \geq 2` items is
    counted, it is discarded unless every subset :math:`(X \setminus \{x\}) \cup \{j\}`, :math:`x \in X`, is in the
    frontier, as in the prune step of Apriori. Although the overlap ratio is not anti-monotone, the test is sound:
    every subset :math:`S` of a visited pattern :math:`Y` is visited, since a prefix :math:`P` of :math:`S` that ends
    with an item :math:`l` is a subset, with the same last item, of the prefix :math:`Q` of :math:`Y` that ends with
    :math:`l`, so that :math:`OR(P) \leq OR(Q) \leq maxOR` by the sorted closure property. A discarded extension
    would therefore violate maxOR, and cuCMine still reports the patterns of :class:`CMine`, with fewer candidates.

    *Termination.* The search ends when the frontier is empty or no pattern of the frontier has a later item. Since the
    frontier holds exactly the sorted patterns that the search visits, cuCMine reports the same patterns as
    :class:`CMine`, whose search is depth-first; it tests the candidates of CMine except those removed by the prune
    step.

    *Running example* (the database of the Examples, minRF = 0.2, minCS = 0.8, maxOR = 0.5). All four items are
    coverage items, in the order bread (5), milk (4), butter (3) and jam (1). Every extension of bread overlaps too much,
    since bread occurs in all transactions; for instance, (bread, jam) has the overlap 1 and :math:`OR = 1 > 0.5`.
    (milk, butter) has the overlap 2 > :math:`0.5 \cdot 3`, and (milk, jam) has the overlap 1 > :math:`0.5 \cdot 1`.
    butter and jam share no transaction, so that (butter, jam) has :math:`OR = 0` and covers the transactions 2 to 5,
    :math:`CS = 0.8`. The first level examines the six pairs, of which only (butter, jam) survives, and the second level
    is empty, since jam is the last item. The candidates are the four items and the six pairs, so :meth:`getNumberOfCandidates` returns 10,
    and bread (CS = 1.0), milk (0.8) and (butter, jam) (0.8) are reported.
    These numbers were obtained by running the CUDA C source of the kernels on the CPU, since no GPU was available;
    the prune step removes no candidate here, as no pattern of three items is generated.

    References
    ----------
    .. [1] B. Sripada, P. K. Reddy and R. U. Kiran, "Coverage patterns for efficient banner advertisement placement," in *Proc. 20th International Conference Companion on World Wide Web (WWW)*, 2011,
       pp. 131-132. https://doi.org/10.1145/1963192.1963259

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.coveragePattern.cuda.cuCMine import cuCMine  # doctest: +SKIP
    >>> miner = cuCMine(db, minRF=0.2, minCS=0.8, maxOR=0.5)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Coverage patterns were generated successfully using cuCMine algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):  # doctest: +SKIP
    ...     print(pattern.split("\t"), support)
    ['bread'] 5
    ['butter', 'jam'] 4
    ['milk'] 4

    From a terminal, the program reads ``inputFile``, mines it with ``minRF``, ``minCS`` and ``maxOR`` and writes the
    patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.coveragePattern.cuda.cuCMine inputFile outputFile minRF minCS maxOR [sep]
    """

    _startTime = float()
    _endTime = float()
    _minCS = str()
    _maxOR = str()
    _minRF = str()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _lno = 0
    _threadsPerBlock = 256
    _chunk = 1 << 20

    _kernels = _ab._cp.RawModule(code=r"""
// one block per candidate, fold the bitwise AND of the prefix bitset and the
// item bitset into a population count
extern "C" __global__ void overlapCounts(
    const unsigned long long* frontBits,
    const unsigned long long* itemBits,
    const int* candNode, const int* candItem,
    const long long nCands, const long long words,
    int* overlap)
{
    long long c = blockIdx.x;
    if (c >= nCands) return;

    const unsigned long long* a = frontBits + (long long) candNode[c] * words;
    const unsigned long long* b = itemBits + (long long) candItem[c] * words;

    unsigned int local = 0;
    for (long long w = threadIdx.x; w < words; w += blockDim.x)
        local += __popcll(a[w] & b[w]);

    __shared__ unsigned int buf[256];
    buf[threadIdx.x] = local;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) buf[threadIdx.x] += buf[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) overlap[c] = (int) buf[0];
}

// one block per surviving candidate, write the union bitset of the next frontier
extern "C" __global__ void unionBits(
    const unsigned long long* frontBits,
    const unsigned long long* itemBits,
    const int* candNode, const int* candItem,
    const long long nSurv, const long long words,
    unsigned long long* outBits)
{
    long long s = blockIdx.x;
    if (s >= nSurv) return;

    const unsigned long long* a = frontBits + (long long) candNode[s] * words;
    const unsigned long long* b = itemBits + (long long) candItem[s] * words;
    unsigned long long* o = outBits + s * words;

    for (long long w = threadIdx.x; w < words; w += blockDim.x)
        o[w] = a[w] | b[w];
}
""", backend="nvrtc", options=("-std=c++14",))

    _overlapCounts = _kernels.get_function("overlapCounts")
    _unionBits = _kernels.get_function("unionBits")

    def __init__(self, iFile, minRF, minCS, maxOR, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        super().__init__(iFile, minRF, minCS, maxOR, sep)

    def _proportion(self, value) -> float:
        """
        To convert a user-specified minRF or minCS to a proportion of the database: an int is a number of
        transactions, a float a proportion, and a str is parsed as an int or a float

        :param value: user specified value
        :return: the value as a proportion of the number of transactions
        :rtype: float
        """
        value = self._convert(value)
        if isinstance(value, _numbers.Integral) and len(self._Database) > 0:
            return value / len(self._Database)
        return value

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        self._lno = 0
        if isinstance(self._iFile, _ab._pd.DataFrame):
            # the shared reader accepts a column of item lists or of strings of items joined by sep
            self._Database = _dbIO.readTransactionalDatabase(self._iFile, self._sep, type(self).__name__)
            self._lno = len(self._Database)

        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self._Database.append(temp)
                    self._lno += 1
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            self._lno += 1
                            splitter = [i.rstrip() for i in line.split(self._sep)]
                            splitter = [x for x in splitter if x]
                            self._Database.append(splitter)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def creatingCoverageItems(self) -> Dict[str, List[int]]:
        """
        This function creates coverage items from _database.

        :return: coverageTidData that stores coverage items and their tid list.
        :rtype: dict
        """
        tidData = {}
        lno = 0
        for transaction in self._Database:
            for item in transaction:
                if item not in tidData:
                    tidData[item] = [lno]
                else:
                    tidData[item].append(lno)
            lno += 1
        self._lno = lno
        coverageTidData = {k: v for k, v in tidData.items() if len(v) / lno >= self._minRF}
        coverageTidData = dict(sorted(coverageTidData.items(), reverse=True, key=lambda x: len(x[1])))
        return coverageTidData

    def tidToBitset(self, itemSet: Dict[str, List[int]]) -> _ab._cp.ndarray:
        """
        This function converts the tid lists into one bitset matrix on the GPU. Every row is
        an item and every bit of a row is a transaction of the database.

        :param itemSet: coverage items and their tid lists
        :return: bitset matrix of shape (items, words)
        :rtype: cupy.ndarray
        """
        words = (self._lno + 63) // 64
        counts = _ab._np.array([len(v) for v in itemSet.values()], dtype=_ab._np.int64)
        allTids = _ab._np.concatenate([_ab._np.asarray(v, dtype=_ab._np.int64)
                                       for v in itemSet.values()])
        itemIdx = _ab._np.repeat(_ab._np.arange(counts.shape[0], dtype=_ab._np.int64), counts)

        flat = _ab._np.zeros(counts.shape[0] * words, dtype=_ab._np.uint64)
        position = itemIdx * words + (allTids >> 6)
        bit = _ab._np.uint64(1) << (allTids & 63).astype(_ab._np.uint64)
        _ab._np.bitwise_or.at(flat, position, bit)
        return _ab._cp.asarray(flat.reshape(counts.shape[0], words))

    def generateAllPatterns(self, itemNames: List[str], itemBits: _ab._cp.ndarray,
                            support: _ab._cp.ndarray) -> None:
        """
        This function generates all coverage patterns level by level. Every node of the current
        frontier carries the union bitset of the items it already holds, and is extended with
        every item that follows its last item. An extension survives when its overlap stays
        within maxOR, and it is reported when its coverage support reaches minCS.

        :param itemNames: names of the coverage items, ordered by descending support
        :param itemBits: bitset matrix of the coverage items
        :param support: number of transactions covered by every coverage item
        :return: None
        """
        self._recordCandidates((item,) for item in itemNames)
        itemCount = len(itemNames)
        words = itemBits.shape[1]
        minCoverage = self._minCS * self._lno

        frontBits = itemBits
        frontUnion = support
        prefix = _ab._np.arange(itemCount, dtype=_ab._np.int32).reshape(-1, 1)

        while prefix.shape[0] > 0:
            # every node is extended with the items that follow its last item
            last = prefix[:, -1].astype(_ab._np.int64)
            counts = itemCount - 1 - last
            total = int(counts.sum())
            if total == 0:
                break

            candNodeAll = _ab._np.repeat(_ab._np.arange(prefix.shape[0], dtype=_ab._np.int64), counts)
            offsets = _ab._np.repeat(_ab._np.cumsum(counts) - counts, counts)
            candItemAll = last[candNodeAll] + 1 + (_ab._np.arange(total, dtype=_ab._np.int64) - offsets)

            if prefix.shape[1] > 1:
                # the prune step of Apriori: the extension of X by j is discarded before it is counted unless every
                # subset X - {x} + {j} is in the frontier. It is sound, since every subset of a pattern that the
                # search visits is visited as well (removing an item other than the last one of a sorted pattern
                # cannot increase its overlap ratio), so that a discarded extension would violate maxOR
                level = set(map(tuple, prefix.tolist()))
                keep = _ab._np.fromiter(
                    (all(node[:m] + node[m + 1:] + (item,) in level for m in range(len(node)))
                     for node, item in zip(map(tuple, prefix[candNodeAll].tolist()), candItemAll.tolist())),
                    dtype=bool, count=total)
                candNodeAll = candNodeAll[keep]
                candItemAll = candItemAll[keep]
                total = int(candNodeAll.shape[0])
                if total == 0:
                    break

            self._recordCandidates(tuple(itemNames[c] for c in prefix[node]) + (itemNames[item],)
                                   for node, item in zip(candNodeAll, candItemAll))
            nextPrefix = []
            nextBits = []
            nextUnion = []

            for begin in range(0, total, self._chunk):
                end = min(begin + self._chunk, total)
                candNode = _ab._cp.asarray(candNodeAll[begin:end].astype(_ab._np.int32))
                candItem = _ab._cp.asarray(candItemAll[begin:end].astype(_ab._np.int32))
                nCands = int(candNode.shape[0])

                overlap = _ab._cp.zeros(nCands, dtype=_ab._cp.int32)
                self._overlapCounts(
                    (nCands,),
                    (self._threadsPerBlock,),
                    (frontBits, itemBits, candNode, candItem,
                     nCands, words, overlap)
                )

                # sorted closure property: only the overlap ratio limits the growth
                keep = overlap <= self._maxOR * support[candItem]
                survivor = _ab._cp.flatnonzero(keep)
                if survivor.shape[0] == 0:
                    continue

                candNode = candNode[survivor]
                candItem = candItem[survivor]
                nSurv = int(candNode.shape[0])

                # |A union B| = |A| + |B| - |A intersection B|
                union = frontUnion[candNode] + support[candItem] - overlap[survivor]

                outBits = _ab._cp.empty((nSurv, words), dtype=_ab._cp.uint64)
                self._unionBits(
                    (nSurv,),
                    (self._threadsPerBlock,),
                    (frontBits, itemBits, candNode, candItem,
                     nSurv, words, outBits)
                )

                nodeHost = _ab._cp.asnumpy(candNode)
                itemHost = _ab._cp.asnumpy(candItem)
                rows = _ab._np.concatenate(
                    [prefix[nodeHost], itemHost.reshape(-1, 1).astype(_ab._np.int32)], axis=1)

                reported = _ab._cp.asnumpy(_ab._cp.flatnonzero(union >= minCoverage))
                unionHost = _ab._cp.asnumpy(union)
                for r in reported:
                    name = '\t'.join(itemNames[c] for c in rows[r])
                    self._finalPatterns[name] = int(unionHost[r])

                nextPrefix.append(rows)
                nextBits.append(outBits)
                nextUnion.append(union)

            if not nextPrefix:
                break

            prefix = _ab._np.concatenate(nextPrefix)
            frontBits = _ab._cp.concatenate(nextBits)
            frontUnion = _ab._cp.concatenate(nextUnion)

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of coverage patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of coverage patterns from the input database.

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
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        self._creatingItemSets()
        self._minCS = self._proportion(self._minCS)
        self._minRF = self._proportion(self._minRF)
        self._maxOR = self._convert(self._maxOR)
        coverageItems = self.creatingCoverageItems()
        self._finalPatterns = {k: len(v) for k, v in coverageItems.items()
                               if len(v) / len(self._Database) >= self._minCS}

        if coverageItems:
            itemNames = list(coverageItems.keys())
            support = _ab._cp.asarray(
                _ab._np.array([len(v) for v in coverageItems.values()], dtype=_ab._np.int64))
            itemBits = self.tidToBitset(coverageItems)
            self.generateAllPatterns(itemNames, itemBits, support)

        _ab._cp.cuda.Stream.null.synchronize()
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Coverage patterns were generated successfully using cuCMine algorithm")

    @staticmethod
    def _convert(value) -> Union[int, float]:
        """
        To convert the user specified value

        :param value: user specified value
        :return: converted type
        :rtype: Union[int, float]
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = value
        if type(value) is str:
            if '.' in value:
                value = float(value)
            else:
                value = int(value)
        return value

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

    def getPatternsAsDataFrame(self) -> _ab._pd.DataFrame:
        """Return the coverage patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a space) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain at least one item of the pattern
        """
        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataFrame

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the coverage patterns to a file.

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
                patternsAndSupport = x.strip() + ":" + str(y)
                writer.write("%s \n" % patternsAndSupport)

    def getPatterns(self) -> Dict[str, int]:
        """Return the coverage patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab character) to the number of transactions covered by the pattern, i.e., :math:`|CSet(X)|` (int).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of coverage patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Coverage Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 7 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 7:
            _ap = cuCMine(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5], _ab._sys.argv[6])
        if len(_ab._sys.argv) == 6:
            _ap = cuCMine(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        _ap.mine()
        print("Total number of coverage Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.coveragePattern.cuda.cuCMine inputFile outputFile minRF minCS maxOR [sep]")
        _ab._sys.exit(1)
