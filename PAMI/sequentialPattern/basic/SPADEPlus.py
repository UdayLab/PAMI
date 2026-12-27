"""SPADEPlus: constrained sequential pattern mining in sequence databases.

The algorithm is implemented by the class :class:`SPADEPlus`.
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


import pandas as pd
from deprecated import deprecated

from PAMI.sequentialPattern.basic import abstract as _ab

_ab._sys.setrecursionlimit(10000)

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


class SPADEPlus(CandidatePatternsMixin, _ab._sequentialPatterns):
    r"""Sequential pattern mining with SPADE under maximum length and gap constraints.

    SPADEPlus discovers the sequential patterns of a sequence database with the vertical search of SPADE [1]_,
    restricted by two user-specified constraints: the maximum number of itemsets of a pattern (maxLength) and
    the maximum gap between the itemsets of a pattern in a sequence (maxGap). The constraints are applied
    during the temporal joins, so that patterns that violate them are never extended.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("SPADEPlus", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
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
    SPADE : The same search without constraints.
    PrefixSpanPlus : Pattern growth with the same constraints.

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

    The length of a pattern, which maxLength bounds, is its number of itemsets. An occurrence of :math:`\alpha` in a
    sequence :math:`s` is a choice of indices :math:`j_1 < \ldots < j_m` as in the definition of containment; it
    satisfies the gap constraint if :math:`j_{k+1} - j_k \leq maxGap` for every :math:`k`, and :math:`sup(\alpha)`
    then counts the sequences with at least one such occurrence. The id-list of :math:`\alpha` maps every such
    sequence to the positions of the itemsets at which a constrained occurrence of :math:`\alpha` ends; the
    id-list of an item lists all the itemsets that contain it. An I-step adds an item to the last itemset of a
    pattern, and an S-step appends it as a new itemset. A candidate is a pattern whose support the algorithm
    computes and compares with minSup.

    The keys of :meth:`getPatterns` are str: a pattern of one item is the item itself, and a longer pattern is the ``str`` of a tuple in which every itemset is followed by ``'-1'``, e.g. ``"('a', 'b', '-1', 'c', '-1')"`` for <(a b) c>.

    The program was written by Suzuki Shota under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    SPADEPlus builds the vertical database of SPADE and grows every pattern depth-first by temporal joins of its
    id-list with the id-lists of the frequent items, so that the gap constraint can be checked against every end
    position of the pattern. The algorithm has the following steps.

    1. *Vertical database.* One scan builds a dictionary that maps every item to its id-list. The items whose
       id-list has fewer than minSup sequences are removed, since every supersequence of an infrequent item is
       infrequent; the remaining items, in sorted order, are the only items used afterwards.
    2. *I-steps.* For every frequent item :math:`y` greater than the last item of a pattern :math:`\alpha`, the
       id-list of the I-extension keeps, in every sequence, the end positions of :math:`\alpha` whose itemset
       contains :math:`y`.
    3. *S-steps.* If :math:`\alpha` has fewer than maxLength itemsets, for every frequent item :math:`y` the id-list
       of the S-extension keeps, in every sequence, the positions :math:`k` of :math:`y` that satisfy
       :math:`j < k \leq j + maxGap` for some end position :math:`j` of :math:`\alpha`.
    4. *Pruning and recursion.* An extension whose id-list has at least minSup sequences is recorded and extended
       recursively, and any other is discarded with its subtree. This is safe since every constrained occurrence
       of an extension extends a constrained occurrence of :math:`\alpha`, so that
       :math:`sup(\alpha') \leq sup(\alpha)`, and a pattern with maxLength itemsets has no admissible S-extension.
    5. *Termination.* A branch ends when no extension of its pattern is frequent or admissible, and the patterns are
       returned by :meth:`getPatterns`.

    *Deviation from [1]_.* SPADE has no constraints, and it joins two sibling patterns of an equivalence class. The
    S-step of the code joins with the id-list of the new item instead, since under a gap constraint a pattern can
    be frequent although the pattern without one of its middle itemsets is not, so that a sibling join could miss
    it. The extensions are therefore tested against all frequent items rather than against the frequent siblings.

    *Running example* (the database of the Examples, minSup = 2, maxLength = 2). The id-lists of the four frequent
    items are a {1: [0], 2: [0], 3: [0]}, b {1: [0], 3: [0], 4: [0]}, c {1: [1], 2: [1], 3: [1], 4: [1]} and
    d {1: [2], 2: [2], 4: [2]} (sequence ids of the table, itemset positions counted from 0). The pattern
    :math:`\langle a \rangle` is tested with the I-steps b, c, d and the S-steps a, b, c, d, of which
    :math:`(a b)` (2), :math:`\langle a c \rangle` (3) and :math:`\langle a d \rangle` (2) are frequent. Since
    :math:`\langle a c \rangle` has two itemsets, only its I-step by d is tested, which yields
    :math:`\langle a (c d) \rangle` with support 0, so that :math:`\langle a c d \rangle` is never formed.
    :meth:`getNumberOfCandidates` returns 35, and 11 sequential patterns are found.

    References
    ----------
    .. [1] M. J. Zaki, "SPADE: an efficient algorithm for mining frequent sequences," *Machine Learning*, vol. 42, no. 1-2, pp. 31-60, 2001.
       https://doi.org/10.1023/A:1007652502315

    Examples
    --------
    >>> _ = open("sequences.txt", "w").write("a b -1 c -1 d\na -1 c -1 d\na b -1 c\nb -1 c -1 d\n")
    >>> from PAMI.sequentialPattern.basic.SPADEPlus import SPADEPlus
    >>> miner = SPADEPlus("sequences.txt", minSup=2, maxLength=2)
    >>> miner.mine()
    Sequential Frequent patterns were generated successfully using SPADEPlus algorithm 
    >>> for pattern, support in sorted(miner.getPatterns().items(), key=str):
    ...     print(repr(pattern), support)
    "('a', '-1', 'c', '-1')" 3
    "('a', '-1', 'd', '-1')" 2
    "('a', 'b', '-1')" 2
    "('a', 'b', '-1', 'c', '-1')" 2
    "('b', '-1', 'c', '-1')" 3
    "('b', '-1', 'd', '-1')" 2
    "('c', '-1', 'd', '-1')" 3
    'a' 3
    'b' 3
    'c' 4
    'd' 3

    With maxLength = 2 the two patterns of three itemsets, <a c d> and <b c d>, are not reported.

    >>> miner.getPatternsAsDataFrame().shape
    (11, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.sequentialPattern.basic.SPADEPlus inputFile outputFile minSup [sep [maxLength [maxGap]]]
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
        self._maxLen=maxLength
        self._maxGap=maxGap
        self._frequentItems = []
         
    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        # a sequence is stored as the list of its itemsets, each a sorted list of items
        for sequence in _ab._readSequences(self._iFile, self._sep, self._sepSeq, algorithm=type(self).__name__):
            self._Database.append(sequence)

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


    def make1LenDatabase(self):
        """
        To make 1 length frequent patterns by breadth-first search technique   and update Database to sequential database
        """

        idDatabase={}
        alreadyInData=[]
        lineNumber=0
        alreadyInLine={}
        for line in self._Database:
            seqNumber=0
            for seq in line:

                for data in seq:
                    if data in alreadyInData:
                        if lineNumber in alreadyInLine[data]:
                            idDatabase[data][lineNumber].append(seqNumber)
                        else:
                            idDatabase[data][lineNumber] = []
                            idDatabase[data][lineNumber].append(seqNumber)
                            alreadyInLine[data].append(lineNumber)
                    else:
                        idDatabase[data]={}
                        idDatabase[data][lineNumber]=[]
                        idDatabase[data][lineNumber].append(seqNumber)
                        alreadyInData.append(data)
                        alreadyInLine[data]=[]
                        alreadyInLine[data].append(lineNumber)



                seqNumber+=1
            lineNumber+=1

        self._recordCandidates((item,) for item in idDatabase)
        newDatabase={i :idDatabase[i] for i in idDatabase.keys()}
        for key in idDatabase.keys():
            if len(idDatabase[key].keys())<self._minSup:
                newDatabase.pop(key)
            else:
                self._finalPatterns[str(key)]=len(idDatabase[key].keys())
        self._Database=newDatabase
    def _patternKey(self, pattern):
        """
        Key of a pattern in :meth:`getPatterns`: the item of a pattern of one item, and otherwise the str of the
        tuple in which every itemset is followed by sepSeq.

        :param pattern: tuple of itemsets, each a tuple of sorted items
        """
        if len(pattern) == 1 and len(pattern[0]) == 1:
            return str(pattern[0][0])
        return str(tuple(token for itemset in pattern for token in itemset + (self._sepSeq,)))

    def _extend(self, pattern, idList):
        """
        Grow a frequent pattern depth-first by temporal joins of its id-list with the id-lists of the frequent items.

        The id-list of a pattern maps every sequence id that contains it to the itemset ids at which an occurrence of
        the pattern ends. The I-step with an item i greater than the last item keeps the itemset ids whose itemset
        holds i, and the S-step with i keeps the later itemset ids of i that lie at most maxGap itemsets after one of
        those itemset ids. The S-step joins with the id-list of the item, not with that of a sibling pattern, so that
        the occurrences of a pattern whose new itemset is far from the earlier itemsets of the prefix, but within
        maxGap of the last one, are kept. A pattern is S-extended only while it has fewer than maxLength itemsets.

        :param pattern: tuple of itemsets, each a tuple of sorted items
        :param idList: dict that maps a sequence id to the sorted itemset ids at which the pattern ends
        """
        lastItem = pattern[-1][-1]
        for item in self._frequentItems:
            if item <= lastItem:
                continue
            itemIds = self._Database[item]
            joined = {}
            for sid, ends in idList.items():
                if sid in itemIds:
                    positions = set(itemIds[sid])
                    common = [j for j in ends if j in positions]
                    if common:
                        joined[sid] = common
            newPattern = pattern[:-1] + (pattern[-1] + (item,),)
            self._recordCandidate(self._patternKey(newPattern))
            if len(joined) >= self._minSup:
                self._finalPatterns[self._patternKey(newPattern)] = len(joined)
                self._extend(newPattern, joined)
        if len(pattern) >= self._maxLen:
            return
        for item in self._frequentItems:
            itemIds = self._Database[item]
            joined = {}
            for sid, ends in idList.items():
                if sid in itemIds:
                    later = [k for k in itemIds[sid] if any(j < k <= j + self._maxGap for j in ends)]
                    if later:
                        joined[sid] = later
            newPattern = pattern + ((item,),)
            self._recordCandidate(self._patternKey(newPattern))
            if len(joined) >= self._minSup:
                self._finalPatterns[self._patternKey(newPattern)] = len(joined)
                self._extend(newPattern, joined)

    def startMine(self):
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
        self.make1LenDatabase()
        self._frequentItems = sorted(self._Database)
        if self._maxLen >= 1:
            for item in self._frequentItems:
                self._extend(((item,),), self._Database[item])
        else:
            self._finalPatterns = {}
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Sequential Frequent patterns were generated successfully using SPADEPlus algorithm ")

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
            Columns ``Patterns`` (the items of the pattern joined by ``sep``) and ``Support``:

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
            Maps each pattern (str, a single item, or the ``str`` of a tuple of items and ``'-1'`` separators) to the support of the pattern (int).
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
        _ap = SPADEPlus(_args[0], _args[2], _sep, _maxlen, _maxGap)
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_args[1])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python SPADEPlus.py inputFile outputFile minSup [sep [maxlen [maxGap]]]")
        _ab._sys.exit(1)
