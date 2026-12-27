"""PrefixSpanPlus: constrained sequential pattern mining in sequence databases.

The algorithm is implemented by the class :class:`PrefixSpanPlus`.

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

from PAMI.sequentialPattern.basic import abstract as _ab
import sys
sys.setrecursionlimit(10000)

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


class PrefixSpanPlus(CandidatePatternsMixin, _ab._sequentialPatterns):
    r"""Sequential pattern mining with PrefixSpan under maximum length and gap constraints.

    PrefixSpanPlus discovers the sequential patterns of a sequence database with the pattern growth of
    PrefixSpan [1]_, restricted by two user-specified constraints: the maximum number of itemsets of a pattern
    (maxLength) and the maximum gap (maxGap) between consecutive itemsets of a pattern. Unlike
    :class:`PrefixSpan`, it separates the itemsets of a line by ``sepSeq`` (``'-1'``).

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input sequence database: the name or URL of a file, or a data frame. In a text file every line is one
        sequence; its itemsets are separated by the token ``sepSeq`` (default ``'-1'``), and the items of an itemset
        by ``sep`` (by any white space if ``sep`` is white space), e.g. ``a b -1 c -1 d`` for the sequence
        <(a b) c d>. An SPMF end marker ``-2`` at the end of a line is ignored. The format of a file (csv, tsv, txt,
        parquet, feather, json, jsonl or xlsx) is detected from its extension; any other extension is read as text.
        A data frame has a column ``Transactions``: without a column ``tid`` every row is one sequence (a line as
        above, a list of itemsets, or a list of items and ``sepSeq`` tokens), and with a column ``tid`` every row is
        one itemset and the consecutive rows with the same tid form one sequence.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of sequences, and a float in (0, 1] is a proportion of the
        number of sequences. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items of an itemset in a line of a text file; white space (the default tab) splits on any
        white space.
    maxLength : int or float, default=inf
        Maximum number of itemsets of a pattern (maxLength).
    maxGap : int or float, default=inf
        Maximum gap (maxGap) between two consecutive itemsets of a pattern, counted in itemsets of the sequence:
        with maxGap = 1 the itemsets of a pattern must match consecutive itemsets.
    sepSeq : str, default='-1'
        Separator of the itemsets of a sequence in a line of a text file.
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
    seqSeq : str
        Unused; always the empty string, and kept for compatibility with earlier versions.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("PrefixSpanPlus", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``maxLength``: an int of at least 1, or inf (itemsets; inf, the default, sets no limit).
       - ``maxGap``: an int of at least 1, or inf (itemsets; 1 admits no extension by a new itemset; inf, the
         default, sets no limit).
       - ``sepSeq``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``maxlen`` (use ``maxLength``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    PrefixSpan : The same search without constraints, with ':' separators.
    SPADEPlus : Vertical search with the same constraints.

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

    A pattern :math:`\alpha'` is an I-extension of :math:`\alpha` by an item :math:`x` if :math:`x` is added to the
    last itemset of :math:`\alpha`, and an S-extension if :math:`x` is appended as a new itemset. The length of a
    pattern, which maxLength bounds, is its number of itemsets. An occurrence of :math:`\alpha` in a sequence
    :math:`s` is a choice of indices :math:`j_1 < \ldots < j_m` as in the definition of containment; it satisfies
    the gap constraint if :math:`j_{k+1} - j_k \leq maxGap` for every :math:`k`, and :math:`sup(\alpha)` then counts
    the sequences with at least one such occurrence. For a prefix :math:`\alpha`, the pseudo-projected database
    holds, for every such sequence, the positions of all the itemsets at which a constrained occurrence of
    :math:`\alpha` ends.

    The keys of :meth:`getPatterns` are the ``str`` of a list in which every itemset is followed by
    ``sepSeq``, e.g. ``"['a', 'b', '-1', 'c', '-1']"`` for <(a b) c>.

    The program was written by Suzuki Shota under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    PrefixSpanPlus performs the depth-first prefix growth of PrefixSpan, in which the gap constraint is checked
    when a prefix is S-extended and the length constraint decides whether it is S-extended at all. The algorithm
    has the following steps.

    1. *Frequent items.* One scan counts the number of sequences that contain every item; only the frequent items,
       in sorted order, are used to extend a prefix, since every supersequence of an infrequent item is
       infrequent.
    2. *Projection of an item.* For every frequent item :math:`x`, the pseudo-projected database of
       :math:`\langle x \rangle` maps every sequence that contains :math:`x` to the positions of the itemsets that
       contain :math:`x`.
    3. *I-extensions.* For every frequent item :math:`y` greater than the last item of the prefix :math:`\alpha`,
       the projection of the I-extension keeps the end positions whose itemset also contains :math:`y`; the gap
       constraint is unaffected, since no itemset is added.
    4. *S-extensions.* If :math:`\alpha` has fewer than maxLength itemsets, for every frequent item :math:`y` the
       projection of the S-extension keeps, in every sequence, the positions :math:`k` of the itemsets that contain
       :math:`y` and satisfy :math:`j < k \leq j + maxGap` for some end position :math:`j` of :math:`\alpha`.
       Since a gap constraint applies to every occurrence and not only to the first one, all end positions are
       kept, not only the first.
    5. *Pruning and recursion.* The support of an extension is the number of sequences of its projection. An
       extension whose support is at least minSup is recorded and extended recursively, and any other is
       discarded with its subtree; this is safe since every constrained occurrence of an extension extends a
       constrained occurrence of the prefix, so that :math:`sup(\alpha') \leq sup(\alpha)`, and a prefix with
       maxLength itemsets has no admissible S-extension.
    6. *Termination.* A branch ends when no extension of its prefix is frequent or admissible, and the patterns
       are returned by :meth:`getPatterns`.

    *Deviation from [1]_.* PrefixSpan has no constraints; maxLength and maxGap follow the usual constrained variants.
    As in :class:`PrefixSpan`, every globally frequent item is tested against the projection instead of the items
    that are frequent in the projected database. Every such test is a candidate, so that
    :meth:`getNumberOfCandidates` counts the items of the first scan and every extension whose support is computed
    in a projection.

    *Running example* (the database of the Examples, minSup = 2, maxLength = 2). The first scan gives the supports
    a 3, b 3, c 4 and d 3. The projection of :math:`\langle a \rangle` is {1: [0], 2: [0], 3: [0]} (the sequence
    ids of the table, and the itemset positions counted from 0); its I-extension by b gives :math:`(a b)` (2), and
    its S-extensions by c and d give :math:`\langle a c \rangle` (3) and :math:`\langle a d \rangle` (2). The
    pattern :math:`\langle a c \rangle` has two itemsets, so it is not S-extended, and :math:`\langle a c d \rangle`
    is never formed; :math:`\langle (a b) c \rangle` (2) is still found, since it also has two itemsets. In all,
    11 sequential patterns are found, and :meth:`getNumberOfCandidates` returns 35: the 4 items of the first scan,
    11 I-extensions and the 20 S-extensions of the five patterns of one itemset.

    References
    ----------
    .. [1] J. Pei, J. Han, B. Mortazavi-Asl, J. Wang, H. Pinto, Q. Chen, U. Dayal and M.-C. Hsu, "Mining sequential patterns by pattern-growth:
       the PrefixSpan approach," *IEEE Transactions on Knowledge and Data Engineering*, vol. 16, no. 11, pp. 1424-1440, 2004.
       https://doi.org/10.1109/TKDE.2004.77

    Examples
    --------
    >>> _ = open("sequences.txt", "w").write("a b -1 c -1 d\na -1 c -1 d\na b -1 c\nb -1 c -1 d\n")
    >>> from PAMI.sequentialPattern.basic.PrefixSpanPlus import PrefixSpanPlus
    >>> miner = PrefixSpanPlus("sequences.txt", minSup=2, maxLength=2)

    :meth:`mine` prints two timing lines before its success line, so the output is captured here:

    >>> import contextlib, io
    >>> log = io.StringIO()
    >>> with contextlib.redirect_stdout(log):
    ...     miner.mine()
    >>> log.getvalue().splitlines()[-1]
    'Frequent patterns were generated successfully using PrefixSpanPlus algorithm '
    >>> for pattern, support in sorted(miner.getPatterns().items(), key=str):
    ...     print(repr(pattern), support)
    "['a', '-1', 'c', '-1']" 3
    "['a', '-1', 'd', '-1']" 2
    "['a', '-1']" 3
    "['a', 'b', '-1', 'c', '-1']" 2
    "['a', 'b', '-1']" 2
    "['b', '-1', 'c', '-1']" 3
    "['b', '-1', 'd', '-1']" 2
    "['b', '-1']" 3
    "['c', '-1', 'd', '-1']" 3
    "['c', '-1']" 4
    "['d', '-1']" 3

    With maxLength = 2 the patterns <a c d> and <b c d> are not reported.

    >>> miner.getPatternsAsDataFrame().shape
    (11, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.sequentialPattern.basic.PrefixSpanPlus inputFile outputFile minSup [sep [maxLength [maxGap]]]
    """
    @_renamedParameters('maxlen')
    def __init__(self,iFile, minSup, sep="\t",maxLength=float("inf"),maxGap=float("inf"),sepSeq="-1"):
        super().__init__( iFile, minSup, sep,sepSeq)


        self._startTime = float()
        self._endTime = float()
        self._finalPatterns = {}
        self.seqSeq=""
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._Database = []
        self._sepDatabase={}
        self._maxLength=maxLength
        self._maxGap=maxGap
    def _creatingItemSets(self):
        """
            Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        # a sequence is stored as the list of its itemsets, each a sorted list of items
        self._Database = _ab._readSequences(self._iFile, self._sep, self._sepSeq, algorithm=type(self).__name__)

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
    def startMine(self) -> None:
        """Mine the complete set of sequential patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of sequential patterns from the input database.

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
        self._startTime = _ab._time.time()
        self._creatingItemSets()
        self._finalPatterns = {}
        self._minSup = self._convert(self._userMinSup)
        patterns = _ab._prefixSpan(self._Database, self._minSup, self._maxLength, self._maxGap,
                                   store=self._candidatePatterns, marker=self._sepSeq)
        for pattern, support in patterns.items():
            # every itemset of the pattern is followed by the marker sepSeq
            self._finalPatterns[str([token for itemset in pattern for token in list(itemset) + [self._sepSeq]])] = support
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using PrefixSpanPlus algorithm ")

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
            Maps each pattern (str, the ``str`` of a list of items with ``sepSeq`` after every itemset) to the support of the pattern (int).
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
        """Read maxLength or maxGap from the command line: an int, a float if it has a decimal point, or inf."""
        return float(value) if '.' in value or value.lower() == 'inf' else int(value)

    if 4 <= len(_ab._sys.argv) <= 7:
        _args = _ab._sys.argv[1:]
        _sep = _args[3] if len(_args) > 3 else "\t"
        _maxlen = _number(_args[4]) if len(_args) > 4 else float("inf")
        _maxGap = _number(_args[5]) if len(_args) > 5 else float("inf")
        _ap = PrefixSpanPlus(_args[0], _args[2], _sep, _maxlen, _maxGap)
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_args[1])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python PrefixSpanPlus.py inputFile outputFile minSup [sep [maxlen [maxGap]]]")
        _ab._sys.exit(1)
