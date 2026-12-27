"""GSP: sequential pattern mining in sequence databases.

The algorithm is implemented by the class :class:`GSP`.
"""

__copyright__ = """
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
     Copyright (C)  2021 Rage Uday Kiran

"""
import collections
import itertools
import pandas as pd
from deprecated import deprecated

from PAMI.sequentialPattern.basic import abstract as _ab

_ab._sys.setrecursionlimit(10000)

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod


class GSP(CandidatePatternsMixin, _ab._sequentialPatterns):
    r"""Sequential pattern mining with the GSP algorithm.

    GSP (Generalized Sequential Patterns) [1]_ discovers the complete set of sequential patterns of a sequence
    database by a breadth-first (level-wise) search. The sequential patterns with *k* items are joined into
    candidates with *k* + 1 items, and the database is scanned to count the support of these candidates. Unlike
    the pattern-growth and vertical miners of this family, it counts every support directly on the sequences.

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

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("GSP", ...)``, which raises
       :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named ``min...``
       or ``max...`` that is 0, negative, not a number or a ratio above 1 (:class:`PAMI.InvalidThresholdError`);
       every other threshold, such as ``k`` or ``numRegions``, and any other value outside these constraints can
       make the result empty or wrong without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``sepSeq``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    SPADE : Vertical search over id-lists.
    PrefixSpan : Pattern growth over projected databases.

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

    A *k*-pattern is a sequence with *k* items, counted over all its itemsets. A candidate is a pattern whose
    support the algorithm computes and compares with minSup.

    The keys of :meth:`getPatterns` are a str for a pattern of one item and a tuple for longer patterns, in
    which the itemsets are separated by ``'-1'``, e.g. ``('a', 'b', '-1', 'c')`` for <(a b) c>; the keys mix two
    types, so they are sorted with ``key=str`` below.

    The program was written by Suzuki Shota under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    GSP explores the search space level by level, so that the candidates with :math:`k + 1` items are generated only
    from the sequential patterns with :math:`k` items, and every level needs one scan of the database to count their
    supports. The algorithm has the following steps.

    1. *Frequent items.* One scan collects the distinct items of every sequence and counts, for every item, the
       number of sequences that contain it; the items whose support is at least minSup are the 1-patterns. Since
       every supersequence of an infrequent item is infrequent, no other item is used afterwards.
    2. *2-candidates.* For every frequent item :math:`x` the candidate :math:`\langle x\, x \rangle`, and for every
       pair of distinct frequent items :math:`x, y` the three candidates :math:`\langle x\, y \rangle`,
       :math:`\langle y\, x \rangle` and :math:`\langle (x y) \rangle` are formed, so that :math:`n` frequent items give
       :math:`n + 3n(n-1)/2` candidates, each counted by a scan of the database.
    3. *Join.* Two :math:`k`-patterns :math:`\alpha` and :math:`\beta` are joined when :math:`\alpha` without its
       first item equals :math:`\beta` without its last item; the candidate is :math:`\alpha` extended by the last
       item of :math:`\beta`, either as a new itemset or within the last itemset, as that item stands in
       :math:`\beta`. Every frequent :math:`(k+1)`-pattern is obtained in this way, since its two
       :math:`k`-subsequences without the first and without the last item are frequent by the Apriori property.
    4. *Prune.* A joined candidate is discarded before its support is counted if deleting one of its items gives a
       :math:`k`-subsequence that is not a sequential pattern of the previous level; by the Apriori property such
       a candidate cannot be frequent, so that the prune step never loses a pattern.
    5. *Support counting.* The support of every candidate is counted by one pass over the sequences, and a sequence
       contains the candidate if a greedy left-to-right scan finds its itemsets, in order, as subsets of distinct
       itemsets of the sequence; the earliest match is sufficient, since it leaves the longest suffix for the
       remaining itemsets. The candidates whose support is below minSup are discarded.
    6. *Termination.* The search stops at the first level that yields no sequential pattern, and the patterns of all
       levels are returned by :meth:`getPatterns`.

    *Deviation from [1]_.* The code has no time constraints (minimum and maximum gap, sliding window) and no
    taxonomies.

    *Running example* (the database of the Examples, minSup = 2). The first scan gives the supports a 3, b 3, c 4
    and d 3, so all four items are frequent. The 22 2-candidates yield six 2-patterns: :math:`(a b)` 2,
    :math:`\langle a c \rangle` 3, :math:`\langle a d \rangle` 2, :math:`\langle b c \rangle` 3,
    :math:`\langle b d \rangle` 2 and :math:`\langle c d \rangle` 3, whereas, e.g., :math:`\langle c\, a \rangle`
    has support 0. The join gives the four 3-candidates :math:`\langle (a b) c \rangle`, :math:`\langle (a b) d \rangle`,
    :math:`\langle a c d \rangle` and :math:`\langle b c d \rangle`, of which :math:`\langle (a b) d \rangle` (support 1)
    is rejected by the scan, since all its 2-subsequences are frequent. The only joined 4-candidate,
    :math:`\langle (a b) c d \rangle`, is discarded by the prune step without a scan, since its subsequence
    :math:`\langle (a b) d \rangle` is not frequent, which ends the search. :meth:`getNumberOfCandidates` returns
    30 (4 at the first level, then 22 and 4), and 13 sequential patterns are found.

    References
    ----------
    .. [1] R. Srikant and R. Agrawal, "Mining sequential patterns: generalizations and performance improvements," in *Proc. EDBT*,
       LNCS 1057, 1996, pp. 1-17. https://doi.org/10.1007/BFb0014140

    Examples
    --------
    >>> _ = open("sequences.txt", "w").write("a b -1 c -1 d\na -1 c -1 d\na b -1 c\nb -1 c -1 d\n")
    >>> from PAMI.sequentialPattern.basic.GSP import GSP
    >>> miner = GSP("sequences.txt", minSup=2)
    >>> miner.mine()
    Sequential Frequent patterns were generated successfully using GSP algorithm 
    >>> for pattern, support in sorted(miner.getPatterns().items(), key=str):
    ...     print(repr(pattern), support)
    'a' 3
    'b' 3
    'c' 4
    'd' 3
    ('a', '-1', 'c') 3
    ('a', '-1', 'c', '-1', 'd') 2
    ('a', '-1', 'd') 2
    ('a', 'b') 2
    ('a', 'b', '-1', 'c') 2
    ('b', '-1', 'c') 3
    ('b', '-1', 'c', '-1', 'd') 2
    ('b', '-1', 'd') 2
    ('c', '-1', 'd') 3

    >>> miner.getPatternsAsDataFrame().shape
    (13, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.sequentialPattern.basic.GSP inputFile outputFile minSup [sep]
    """

    _minSup = float()
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _sepSeq = "-1"
    _memoryUSS = float()
    _memoryRSS = float()

    def __init__(self, iFile, minSup, sep='\t', sepSeq='-1'):
        self._finalPatterns = {}
        self._Database = []
        self._xLenDatabase = {}
        self._xLenDatabaseSame = {}
        super().__init__(iFile, minSup, sep, sepSeq)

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


        idDatabase=[]
        for line in self._Database:
            x=[]
            for _ in line:
                
                x+=list(itertools.chain.from_iterable(line))
            
            idDatabase+=list(sorted(set(x)))


        # idDatabase lists the distinct items of every sequence: the support of each distinct item is tested once
        self._recordCandidates((item,) for item in dict.fromkeys(idDatabase))
        newDatabase=collections.Counter(idDatabase)
        newDatabase={i:v for i,v in newDatabase.items() if v>=self._minSup}
        self._finalPatterns={str(i):v for i,v in newDatabase.items()}
        
    def _listSplit(self,L):
        """
        To convert the list to list separated by sepSeq

        :param L:list pattren in one list
        :return:  return_L:list pattern separated by each sequence  
        """
        return_L,tmp = [],[]
        for val in L:
            if val != self._sepSeq:
                tmp.append(val)
            elif val == self._sepSeq:
                return_L.append(tmp)
                tmp = []
    
        return_L.append(tmp)
        return return_L

    list_split = _deprecatedMethod('_listSplit', 'list_split')
    
    def checkPattern(self,pattern,tra):
        """To check the pattern is included in tra.

        Parameters
        ----------
        pattern
            The candidate pattern.
        tra : list
            One transaction in data.

        Returns
        -------
        object
            0 :the pattern is not included 1 :the pattern is included.
        """
        seqNum=0
        
        for i in tra:
            if set(pattern[seqNum]).issubset(set(i)):
                seqNum+=1
                if seqNum>=len(pattern):
                    return 1
        return 0
            
            
        
    def getSup(self,pattern):
        """
        count up the support of the pattern
        :param pattern:list the candidate pattern
        :return:  sup:int  the support of the pattern
        """
        sup=0
        self._recordCandidate(tuple(pattern))
        pattern=self._listSplit(pattern)
        for seq in self._Database:
            
            sup+=self.checkPattern(pattern,seq)
        return sup
        
    def make2LenDatabase(self):
        """
        To make 2 length frequent patterns by joining two one length patterns by breadth-first search technique  and update xlen Database to sequential database
        :return:  nextPatterns:List  the patterns found
       
        """
        self._xLenDatabase = {}
        keyList=[i for i in self._finalPatterns.keys()]
        keyNumber=0
        nextPatterns=[]
        
        for key1 in keyList:
            newPattern1=[key1,self._sepSeq,key1]
            sup=self.getSup(newPattern1)
            if sup>=self._minSup:
                self._finalPatterns[tuple(newPattern1)]=sup
                nextPatterns.append(newPattern1)
            keyNumber+=1
            for key2 in keyList[keyNumber:]:
                newPattern1=[key1,self._sepSeq,key2]
                sup=self.getSup(newPattern1)
                if sup>=self._minSup:
                    self._finalPatterns[tuple(newPattern1)]=sup
                    nextPatterns.append(newPattern1)
                newPattern2=[key2,self._sepSeq,key1]
                sup=self.getSup(newPattern2)
                if sup>=self._minSup:
                    self._finalPatterns[tuple(newPattern2)]=sup
                    nextPatterns.append(newPattern2)
                newPattern3=list(sorted(set([key1,key2])))
                sup=self.getSup(newPattern3)
                if sup>=self._minSup:
                    self._finalPatterns[tuple(newPattern3)]=sup
                    nextPatterns.append(newPattern3)
        return nextPatterns

    def makeCandidateDatabase(self,patterns):
        """Make the database to find new candidate.

        Parameters
        ----------
        patterns : list
            The patterns fond before.

        Returns
        -------
        object
            BothBefore:dict the patterns have same item without last one item bothAfter:dict the patterns have same item without first one item.
        """
        before={}
        after={}
        
        for pattern in patterns:
            if pattern[-2]==self._sepSeq:
                if tuple(pattern[:-2]) not in after.keys():
                    after[tuple(pattern[:-2])]=[pattern[-2:]]
                else:
                    after[tuple(pattern[:-2])].append(pattern[-2:])
            else:
                if tuple(pattern[:-1]) not in after.keys():
                    after[tuple(pattern[:-1])]=[[pattern[-1]]]
                else:
                    after[tuple(pattern[:-1])].append([pattern[-1]])
            if pattern[1]==self._sepSeq:
                if tuple(pattern[2:]) not in before.keys():
                    before[tuple(pattern[2:])]=[pattern[:2]]
                else:
                    before[tuple(pattern[2:])].append(pattern[:2])
            else:
                if tuple(pattern[1:]) not in before.keys():
                    before[tuple(pattern[1:])]=[[pattern[0]]]
                else:
                    before[tuple(pattern[1:])].append([pattern[0]])
        bothBefore={i:v for i,v in before.items() if i in after.keys()}
        bothAfter={i:v for i,v in after.items() if i in before.keys()}
        return bothBefore, bothAfter
        
    def makeCandidate(self,patterns):
        """
        make the candidate patterns
        :param patterns:list the patterns found before
        :return:  newPatterns:list  the candidate pattern
        """
        before,after=self.makeCandidateDatabase(patterns)
        frequent = {tuple(pattern) for pattern in patterns}
        newPatterns=[]
        for common in before.keys():
            for b in before[common]:
                for a in after[common]:
                    newPattern=b+list(common)+a
                    # prune step of GSP: every k-subsequence of a frequent (k+1)-pattern is frequent
                    if self._hasInfrequentSubsequence(newPattern, frequent):
                        continue
                    newPatterns.append(newPattern)
        return newPatterns

    def _hasInfrequentSubsequence(self, pattern, frequent):
        """Return True if deleting one item of ``pattern`` gives a sequence that is not in ``frequent``.

        :param pattern: list of items and ``sepSeq`` tokens, a candidate with k + 1 items
        :param frequent: set of the token tuples of the sequential patterns with k items
        :return: bool
        """
        itemsets = self._listSplit(pattern)
        for i, itemset in enumerate(itemsets):
            for j in range(len(itemset)):
                shorter = itemsets[:i] + ([itemset[:j] + itemset[j + 1:]] if len(itemset) > 1 else []) \
                    + itemsets[i + 1:]
                tokens = []
                for element in shorter:
                    if tokens:
                        tokens.append(self._sepSeq)
                    tokens.extend(element)
                if tuple(tokens) not in frequent:
                    return True
        return False
                
        
            
    
    def makexLenDatabase(self,patterns):
        """
        To make 3 or more length frequent patterns from pattern which the latest word is in different seq  by depth-first search technique  and update xlenDatabase to sequential database

        :param patterns: patterns
        
        """
        patterns=self.makeCandidate(patterns)
        nextPatterns=[]
        for pattern in patterns:
                sup=self.getSup(pattern)
                if sup>=self._minSup:
                    self._finalPatterns[tuple(pattern)]=sup
                    nextPatterns.append(pattern)
        return nextPatterns
                    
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
        self._xLenDatabase = {}
        self._xLenDatabaseSame = {}
        self.make1LenDatabase()
        nextPatterns=self.make2LenDatabase()
        while len(nextPatterns)>0:
            nextPatterns= self.makexLenDatabase(nextPatterns)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Sequential Frequent patterns were generated successfully using GSP algorithm ")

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
            s1 = str(x) + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the sequential patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str or tuple of str, a single item, or the items with ``'-1'`` between the itemsets) to the support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of sequential patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = GSP(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        else:
            _ap = GSP(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python GSP.py inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
