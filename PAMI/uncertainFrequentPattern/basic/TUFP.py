"""TUFP: top-k frequent pattern mining in uncertain transactional databases.

The algorithm is implemented by the class :class:`TUFP`.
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

from PAMI.uncertainFrequentPattern.basic import abstract as _ab
from typing import List, Dict, Union
import pandas as pd
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO

import heapq as _heapq


class _Item:
    """
    A class used to represent the item with probability in transaction of dataset

    :Attributes:

        item : int or word
          Represents the name of the item

        probability : float
          Represent the existential probability(likelihood presence) of an item
    """

    def __init__(self, item, probability) -> None:
        self.item = item
        self.probability = probability


from PAMI._candidatePatterns import CandidatePatternsMixin


class TUFP(CandidatePatternsMixin, _ab._frequentPatterns):
    r"""Top-k frequent pattern mining in uncertain transactional databases with the TUFP algorithm.

    TUFP [1]_ discovers the k patterns with the highest expected support in an uncertain transactional database,
    so that no minimum expected support has to be chosen. It stores each pattern with its CUP-list (the
    probabilities of the pattern in the transactions that contain it), extends patterns depth-first by
    joining CUP-lists, and raises an internal threshold to the k-th largest expected support found so far.
    In PAMI the number k is given as ``minSup``.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input uncertain transactional database: the name or URL of a file, or a data frame. In a text file every line is one
        transaction, ``item(probability)<sep>item(probability)...``, e.g. ``a(0.9)\tb(0.8)``. The format of a file
        (csv, tsv, txt, parquet, feather, json, jsonl or xlsx) is detected from its extension; any other extension
        is read as text. A data frame needs a column ``Transactions`` with the items of each transaction written
        ``item(probability)``, or a column ``Transactions`` with the items and a column ``uncertain`` with their
        probabilities.
    minSup : int or str
        Number k of patterns to keep. A str is converted to an int.
    sep : str, default='\t'
        Separator of the items, and of the probabilities, in a line of a text file.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("TUFP", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not
         occur.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    CUFPTree : All frequent patterns at a minimum expected support, same file format.
    UVEclat : All frequent patterns by a search over tid-lists.

    Notes
    -----
    Let :math:`I` be a set of items. An uncertain transactional database :math:`UDB` is a list of transactions,
    in which every transaction :math:`t_k` gives each of its items :math:`i` an existential probability
    :math:`p(i, t_k) \in (0, 1]`. Assuming that items occur independently, the probability that a pattern
    :math:`X \subseteq I` occurs in :math:`t_k` is :math:`P(X, t_k) = \prod_{i \in X} p(i, t_k)`, and the expected
    support of :math:`X` is

    .. math::

       expSup(X) = \sum_{t_k \in UDB,\ X \subseteq t_k} P(X, t_k).

    :math:`X` is a frequent pattern if :math:`expSup(X) \geq minSup`. Since :math:`P(X \cup \{i\}, t_k) \leq P(X, t_k)`,
    the expected support is anti-monotone, so that no superset of an infrequent pattern is frequent.

    The running example of the uncertain miners has six transactions over the items a, b and c:

    ====  ==========================
     tid   items (probability)
    ====  ==========================
     1     a (0.9), b (0.8), c (0.6)
     2     a (0.8), b (0.9)
     3     a (0.7), b (0.9), c (0.8)
     4     a (0.9), c (0.7)
     5     b (0.8), c (0.9)
     6     a (1.0), b (0.7)
    ====  ==========================

    The exact expected supports are :math:`expSup(a) = 4.3`, :math:`expSup(b) = 4.1`, :math:`expSup(c) = 3.0`,
    :math:`expSup(ab) = 2.77`, :math:`expSup(bc) = 1.92`, :math:`expSup(ac) = 1.73` and :math:`expSup(abc) = 0.936`, so
    that a, b, c and ab are frequent at minSup = 2.

    The top-k frequent patterns are the k patterns with the highest expected support (fewer if the database has
    fewer distinct patterns; among patterns of equal expected support at the k-th place, those found first are
    kept). The CUP-list of a pattern :math:`X` maps every transaction :math:`t_k` that contains :math:`X` to
    :math:`P(X, t_k)`, so that :math:`expSup(X)` is the sum of its values.

    The keys of :meth:`getPatterns` are the items of a pattern, joined by a space, in descending order of
    the expected support of the items, and the patterns are listed in descending order of expected support.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    TUFP searches the itemset lattice depth-first and replaces the user-specified minSup by an internal threshold,
    the k-th largest expected support found so far, which rises during the search. The algorithm has the following
    steps.

    1. *CUP-lists of the items.* One scan of the database builds the CUP-list of every item, a dictionary from the
       transaction identifiers to the existential probabilities, and sorts the items in descending order of expected
       support (ties in order of name). No item is removed at this stage, since no threshold is known yet.
    2. *Depth-first extension.* Starting from the empty pattern, whose CUP-list gives the probability 1 to every
       transaction, a pattern :math:`X` is extended by every item :math:`j` that follows its last item in the order of
       step 1. The CUP-list of :math:`X \cup \{j\}` is the join of the CUP-list of :math:`X` with that of :math:`j`,
       which keeps the common transactions and multiplies their probabilities; every such extension is a candidate.
    3. *Heap of the k best patterns.* The k best patterns found so far are kept in a min-heap ordered by expected
       support. Let :math:`\theta` be the smallest expected support in the heap when it holds k patterns, and 0
       otherwise. An extension with :math:`expSup(X \cup \{j\}) > \theta` is pushed into the heap, replacing its
       smallest entry when the heap is full, and is extended recursively; otherwise it is neither kept nor extended.
    4. *Output.* When the search ends, the patterns of the heap are listed in descending order of expected support.

    *Pruning.* Since the expected support is anti-monotone, every superset of an extension with
    :math:`expSup \leq \theta` has an expected support of at most :math:`\theta`, and since :math:`\theta` never
    decreases, such a superset can never enter the final heap; hence pruning the branch loses no top-k pattern
    (apart from ties at the k-th place, which are resolved in favour of the patterns found first).

    *Invariant.* After every insertion the heap holds the (at most) k patterns of highest expected support among the
    extensions examined so far, so that :math:`\theta` is a lower bound of the k-th largest expected support of the
    database.

    *Running example* (the database of the Notes, k = 5). The items are ordered a (4.3), b (4.1), c (3.0). The branch
    of a examines a, (a, b) with 2.77, (a, b, c) with 0.936 and (a, c) with 1.73, and the heap holds these four
    patterns. The item b (4.1) fills the heap, so that :math:`\theta = 0.936`; (b, c) with 1.92 then replaces
    (a, b, c), so that :math:`\theta = 1.73`, and c with 3.0 replaces (a, c), so that :math:`\theta = 1.92`. Seven
    candidates are examined, so :meth:`getNumberOfCandidates` returns 7, and the result is a, b, c, (a, b) and (b, c).

    References
    ----------
    .. [1] T. Le, B. Vo, V.-N. Huynh, N. T. Nguyen and S. W. Baik, "Mining top-k frequent patterns from uncertain databases," *Applied Intelligence*,
       vol. 50, no. 5, pp. 1487-1497, 2020. https://doi.org/10.1007/s10489-019-01622-1

    Examples
    --------
    >>> _ = open("uncertainDB.txt", "w").write(
    ...     "a(0.9)\tb(0.8)\tc(0.6)\na(0.8)\tb(0.9)\na(0.7)\tb(0.9)\tc(0.8)\n"
    ...     "a(0.9)\tc(0.7)\nb(0.8)\tc(0.9)\na(1.0)\tb(0.7)\n")
    >>> from PAMI.uncertainFrequentPattern.basic.TUFP import TUFP
    >>> miner = TUFP("uncertainDB.txt", minSup=5)
    >>> miner.mine()
    Top-K Frequent patterns were generated from uncertain databases successfully using TUFP algorithm
    >>> for pattern, support in miner.getPatterns().items():
    ...     print(repr(pattern), round(support, 2))
    'a' 4.3
    'b' 4.1
    'c' 3.0
    'a b' 2.77
    'b c' 1.92

    With k = 5 the result holds the five patterns of highest expected support; ``a c`` (1.73) is the sixth.

    >>> miner.getPatternsAsDataFrame().shape
    (5, 2)

    From a terminal, the program reads ``inputFile``, mines the top-``k`` patterns and writes them to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.uncertainFrequentPattern.basic.TUFP inputFile outputFile k [sep]
    """

    _startTime = float()
    _endTime = float()
    _minSup = str()
    _iFile = " "
    oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()


    def __init__(self, iFile, minSup, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._cupList = {}
        super().__init__(iFile, minSup, sep)

    def _creatingItemSets(self) -> None:
        """
        Scans the dataset
        """
        self._Database = [[_Item(item, probability) for item, probability in transaction]
                          for transaction in _ab._readUncertainDatabase(self._iFile, self._sep, bracketFormat=True,
                                                                        algorithm=type(self).__name__)]

    def _frequentOneItem(self) -> List[str]:
        """
        Build the CUP-list of every item, which maps the transactions that contain the item to its probability, and
        return the items in descending order of expected support
        """
        self._cupList = {}
        for tid, transaction in enumerate(self._Database):
            for j in transaction:
                self._cupList.setdefault(j.item, {})[tid] = j.probability
        support = {item: sum(cupList.values()) for item, cupList in self._cupList.items()}
        return [item for item, _ in sorted(support.items(), key=lambda x_: (-x_[1], x_[0]))]

    @staticmethod
    def _convert(value: Union[int, float, str]) -> int:
        """
        To convert the user-specified number k of patterns into an int

        :param value: user specified k
        :return: k as an int
        """
        if isinstance(value, str):
            value = float(value) if '.' in value else int(value)
        return int(value)

    def _threshold(self) -> float:
        """Return the expected support that a new pattern must exceed: the k-th largest one once k patterns are kept."""
        if len(self._heap) < self._k:
            return 0
        return self._heap[0][0]

    def _save(self, pattern: List[str], tidSet: Dict[int, float]) -> None:
        """
        Keep a pattern if it is among the k patterns with the highest expected support found so far.

        :param pattern: the items of the pattern
        :type pattern: list
        :param tidSet: the CUP-list of the pattern
        :type tidSet: dict
        """
        val = sum(tidSet.values())
        if val <= self._threshold():
            return
        self._order += 1
        entry = (val, -self._order, tuple(pattern))
        if len(self._heap) < self._k:
            _heapq.heappush(self._heap, entry)
        else:
            _heapq.heapreplace(self._heap, entry)

    def _Generation(self, prefix: List[str], tidSet: Dict[int, float], items: List[str]) -> None:
        """
        Extend the prefix depth-first by the items that follow it. Since the expected support is anti-monotone, a
        pattern whose expected support does not exceed the k-th largest one found so far is not extended.

        :param prefix: the items of the pattern
        :type prefix: list
        :param tidSet: the CUP-list of the prefix
        :type tidSet: dict
        :param items: the items that may extend the prefix
        :type items: list
        """
        for index, item in enumerate(items):
            itemList = self._cupList[item]
            self._recordCandidate(tuple(prefix) + (item,))
            y = {key: value * itemList[key] for key, value in tidSet.items() if key in itemList}
            if sum(y.values()) <= self._threshold():
                continue
            self._save(prefix + [item], y)
            self._Generation(prefix + [item], y, items[index + 1:])

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the complete set of top-k frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """Mine the complete set of top-k frequent patterns from the input database.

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
        self._k = self._convert(self._userMinSup)
        self._minSup = self._k
        self._heap = []
        self._order = 0
        plist = self._frequentOneItem()
        if self._k > 0:
            self._Generation([], {tid: 1.0 for tid in range(len(self._Database))}, plist)
        self._finalPatterns = {}
        for val, _, pattern in sorted(self._heap, reverse=True):
            self._finalPatterns[" ".join(pattern)] = val
        print("Top-K Frequent patterns were generated from uncertain databases successfully using TUFP algorithm")
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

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

    def getPatternsAsDataFrame(self) -> pd.DataFrame:
        """Return the top-k frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the key of :meth:`getPatterns`) and ``Support``:

            * ``Support`` (float) -- expected support of the pattern
        """

        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.strip(), b])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataframe

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the top-k frequent patterns to a file.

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
            s1 = x.strip() + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self) -> Dict[str, float]:
        """Return the top-k frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a space) to the support of the pattern (float).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of top-k frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Uncertain Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())

if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = TUFP(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = TUFP(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        _Patterns = _ap.getPatterns()
        print("Total number of Patterns:", len(_Patterns))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python TUFP.py inputFile outputFile k [sep]")
        _ab._sys.exit(1)
