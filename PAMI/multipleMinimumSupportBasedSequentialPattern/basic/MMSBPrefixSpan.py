"""MMSBPrefixSpan: sequential pattern mining with multiple minimum supports.

The algorithm is implemented by the class :class:`MMSBprefixSpan`.

Copyright (C)  2024 Rage Uday Kiran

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

from PAMI.multipleMinimumSupportBasedSequentialPattern.basic import abstract as _ab
import sys
sys.setrecursionlimit(10000)

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI.sequentialPattern.basic import abstract as _sequential
from PAMI._parameterNames import renamedParameters as _renamedParameters


class MMSBprefixSpan(CandidatePatternsMixin, _ab._sequentialPatterns):
    r"""Sequential pattern mining with multiple minimum supports by PrefixSpan.

    MMSBprefixSpan discovers sequential patterns under multiple minimum supports: every item receives its own
    minimum item support (MIS), derived from its support, and a pattern is reported if its support reaches
    the smallest MIS of its items. Rare items can thus form patterns with a lower threshold than frequent
    items. The search is the pattern growth of PrefixSpan [1]_ over projected databases, bounded below by
    the global minSup.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input sequence database: the name or URL of a file, or a data frame with a column ``Transactions`` whose
        rows are lines or lists of tokens. In a text file every line is one sequence of tokens separated by ``sep``
        (by any white space if ``sep`` is white space); the token ``-1`` ends an itemset and a final ``-2`` is
        ignored, e.g. ``a<sep>b<sep>-1<sep>c<sep>-1<sep>-2`` for <(a b) c>.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of sequences, and a float in (0, 1] is a proportion of the
        number of sequences. A str is read as a float if it contains a decimal point and as an int otherwise.
    X : int, float or str
        Parameter of the minimum item supports. An int X gives an item with support s the MIS s - X, and a float X
        the MIS s * X; a MIS below minSup is raised to minSup. A str is read as a float if it contains a decimal
        point and as an int otherwise.
    sep : str, default='\t'
        Separator of the tokens in a line of a text file.
    maxLength : int or float, default=inf
        Maximum number of itemsets of a pattern (maxLength).
    maxGap : int or float, default=inf
        Maximum gap (maxGap) between two consecutive itemsets of a pattern, counted in itemsets of the sequence:
        with maxGap = 1 the itemsets of a pattern must match consecutive itemsets.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("MMSBprefixSpan", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``X``: a number greater than 0.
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
    PAMI.sequentialPattern.basic.PrefixSpanPlus.PrefixSpanPlus : PrefixSpan with a single minimum support.

    Notes
    -----
    Let :math:`I` be a set of items. A sequence :math:`s = \langle e_1 e_2 \ldots e_n \rangle` is an ordered list of
    itemsets (elements) :math:`e_j \subseteq I`, and a sequence database :math:`SDB` is a list of sequences. A sequence
    :math:`\alpha = \langle a_1 \ldots a_m \rangle` is contained in :math:`s` if there are indices
    :math:`j_1 < \ldots < j_m` with :math:`a_k \subseteq e_{j_k}` for every :math:`k`. The support of :math:`\alpha`,
    :math:`sup(\alpha)`, is the number of sequences of :math:`SDB` that contain it, and :math:`\alpha` is a sequential
    pattern if :math:`sup(\alpha) \geq minSup`. Every subsequence of a sequential pattern is a sequential pattern (the
    Apriori property), which bounds the search.

    The running example of the sequential miners has four sequences:

    ====  ==========================
     sid   sequence
    ====  ==========================
     1     :math:`\langle (a b)\, c\, d \rangle`
     2     :math:`\langle a\, c\, d \rangle`
     3     :math:`\langle (a b)\, c \rangle`
     4     :math:`\langle b\, c\, d \rangle`
    ====  ==========================

    At minSup = 2 it has 13 sequential patterns: :math:`a` (3), :math:`b` (3), :math:`c` (4), :math:`d` (3),
    :math:`(a b)` (2), :math:`\langle a c \rangle` (3), :math:`\langle a d \rangle` (2), :math:`\langle b c \rangle` (3),
    :math:`\langle b d \rangle` (2), :math:`\langle c d \rangle` (3), :math:`\langle (a b) c \rangle` (2),
    :math:`\langle a c d \rangle` (2) and :math:`\langle b c d \rangle` (2).

    For an item :math:`i` with support :math:`s(i) \geq minSup`, the minimum item support is
    :math:`MIS(i) = \max(minSup, s(i) - X)` for an int :math:`X` and :math:`MIS(i) = \max(minSup, s(i) \cdot X)` for a
    float :math:`X`. A sequence :math:`\alpha` is reported if
    :math:`sup(\alpha) \geq \min_{i \in \alpha} MIS(i)`. Since every MIS is at least minSup, every reported pattern is a
    sequential pattern at minSup; with :math:`X = 0` only the patterns that are as frequent as their rarest item are
    kept.

    The keys of :meth:`getPatterns` are the ``str`` of a list in which every itemset is followed by the int ``-1``.

    The program was written by Suzuki Shota under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    MMSBprefixSpan mines the sequential patterns at the global minSup with the pattern growth of PrefixSpan, and
    then filters them with the minimum item supports. Since the smallest MIS of a pattern is not anti-monotone
    (an extension by a rare item can lower it), the search cannot prune with the MIS values; it prunes with
    minSup, which bounds every MIS from below. The algorithm has the following steps.

    1. *Supports and MIS of the items.* One scan counts the number of sequences that contain every item, and the
       MIS of every item with support at least minSup is computed from X.
    2. *Projected databases.* For every frequent item, the projected database records, for every sequence that
       contains it, the positions of the itemsets at which an occurrence ends (a pseudo-projection, without
       copying the sequences).
    3. *Pattern growth.* A prefix is extended by an item in the same itemset (an I-extension, by an item larger
       than its last item) or in a later itemset (an S-extension, at most maxGap itemsets after an end position,
       and only while the prefix has fewer than maxLength itemsets). The extension is kept, with its support, if at
       least minSup sequences contain it, and is grown recursively; since every occurrence of an extension
       extends an occurrence of the prefix, the support cannot increase, which implies that an infrequent
       extension has no frequent extension.
    4. *Filtering.* A sequential pattern :math:`\alpha` is output if
       :math:`sup(\alpha) \geq \min_{i \in \alpha} MIS(i)`.

    *Running example* (the file of the Examples, minSup = 2). The supports of a, b, c and d are 3, 3, 4 and 3, so
    that X = 0 gives the MIS 3, 3, 4 and 3. The search at minSup = 2 finds the 13 sequential patterns listed
    above. The filter keeps the four items, :math:`\langle a c \rangle`, :math:`\langle b c \rangle` and
    :math:`\langle c d \rangle` (support 3, smallest MIS 3), and discards, for instance,
    :math:`\langle a d \rangle` and :math:`(a b)` (support 2, smallest MIS 3), so that seven patterns are output.
    With X = 1 the MIS of a, b and d is 2 and that of c is 3, so that all 13 patterns are output.

    References
    ----------
    .. [1] J. Pei, J. Han, B. Mortazavi-Asl, J. Wang, H. Pinto, Q. Chen, U. Dayal and M.-C. Hsu, "Mining sequential patterns by pattern-growth:
       the PrefixSpan approach," *IEEE Transactions on Knowledge and Data Engineering*, vol. 16, no. 11, pp. 1424-1440, 2004.
       https://doi.org/10.1109/TKDE.2004.77

    Examples
    --------
    >>> _ = open("sequences.txt", "w").write(
    ...     "a\tb\t-1\tc\t-1\td\t-1\t-2\na\t-1\tc\t-1\td\t-1\t-2\n"
    ...     "a\tb\t-1\tc\t-1\t-2\nb\t-1\tc\t-1\td\t-1\t-2\n")
    >>> from PAMI.multipleMinimumSupportBasedSequentialPattern.basic.MMSBPrefixSpan import MMSBprefixSpan
    >>> miner = MMSBprefixSpan("sequences.txt", minSup=2, X=0)
    >>> miner.mine()
    Sequential patterns were generated successfully using MMSBprefixSpan algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), support)
    "['a', -1, 'c', -1]" 3
    "['a', -1]" 3
    "['b', -1, 'c', -1]" 3
    "['b', -1]" 3
    "['c', -1, 'd', -1]" 3
    "['c', -1]" 4
    "['d', -1]" 3

    With X = 0 the MIS of a, b, c and d are 3, 3, 4 and 3, so that <a d> (support 2) is not reported; with X = 1 all 13
    sequential patterns of the running example are.

    >>> miner.getPatternsAsDataFrame().shape
    (7, 2)
    >>> miner = MMSBprefixSpan("sequences.txt", minSup=2, X=1)
    >>> miner.mine()
    Sequential patterns were generated successfully using MMSBprefixSpan algorithm
    >>> len(miner.getPatterns())
    13
    """
    @_renamedParameters('maxlen')
    def __init__(self,iFile, minSup,X, sep="\t",maxLength=float("inf"),maxGap=float("inf")):
        super().__init__( iFile, minSup, sep)
        # the threshold as given by the user, so that every call of mine() converts the same value
        self._userMinSup = minSup


        self._startTime = float()
        self._endTime = float()
        self._finalPatterns = {}

        self._memoryUSS = float()
        self._memoryRSS = float()
        self._Database = []
        self._sepDatabase={}
        self._maxLength=maxLength
        self._maxGap=maxGap
        self._MIS={}
        self._X=X

    def _creatingItemSets(self):
        """
        Store the sequences of the input as lists of itemsets, each a sorted list of distinct items.
        """
        self._Database = _sequential._readSequences(self._iFile, self._sep, "-1", algorithm=type(self).__name__)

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
    def makeNewMIS(self, value):
        """
        Minimum item support (MIS) of an item with the support value: value - X for an int X and value * X for a
        float X (a str X is read as a float if it contains a decimal point and as an int otherwise), but at least
        minSup.

        :param value: support of the item
        :return: the MIS of the item
        """
        X = self._X
        if isinstance(X, str):
            X = float(X) if '.' in X else int(X)
        newValue = value * X if isinstance(X, float) else value - X
        return max(newValue, self._minSup)

    def makeMISList(self, supports):
        """
        Compute the MIS of every frequent item.

        :param supports: dict that maps an item to its support
        """
        self._MIS = {item: self.makeNewMIS(support) for item, support in supports.items() if support >= self._minSup}

    def startMine(self):
        """Mine the complete set of sequential patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the sequential patterns whose support reaches the smallest MIS of their items.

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
        self._minSup = self._convert(self._userMinSup)
        supports = {}
        for sequence in self._Database:
            for item in {item for itemset in sequence for item in itemset}:
                supports[item] = supports.get(item, 0) + 1
        self.makeMISList(supports)
        # every MIS is at least minSup, so that the patterns are searched at minSup and then filtered
        patterns = _sequential._prefixSpan(self._Database, self._minSup, self._maxLength, self._maxGap,
                                           store=self._candidatePatterns, marker=-1)
        for pattern, support in patterns.items():
            if support >= min(self._MIS[item] for itemset in pattern for item in itemset):
                self._finalPatterns[str([token for itemset in pattern for token in list(itemset) + [-1]])] = support
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Sequential patterns were generated successfully using MMSBprefixSpan algorithm")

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
        """Return the sequential patterns as a data frame, one row per pattern.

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
        """Write the sequential patterns to a file.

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
            s1 = x + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the sequential patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the ``str`` of a list of items with the int ``-1`` after every itemset) to the support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of sequential patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    def _number(value):
        """Read X, maxLength or maxGap from the command line: an int, a float if it has a decimal point, or inf."""
        return float(value) if '.' in value or value.lower() == 'inf' else int(value)

    if 5 <= len(_ab._sys.argv) <= 8:
        _args = _ab._sys.argv[1:]
        _sep = _args[4] if len(_args) > 4 else "\t"
        _maxlen = _number(_args[5]) if len(_args) > 5 else float("inf")
        _maxGap = _number(_args[6]) if len(_args) > 6 else float("inf")
        _ap = MMSBprefixSpan(_args[0], _args[2], _number(_args[3]), _sep, _maxlen, _maxGap)
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_args[1])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python MMSBPrefixSpan.py inputFile outputFile minSup X [sep [maxlen [maxGap]]]")
        _ab._sys.exit(1)
