"""SPADE: sequential pattern mining in sequence databases.

The algorithm is implemented by the class :class:`SPADE`.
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


class SPADE(CandidatePatternsMixin, _ab._sequentialPatterns):
    r"""Sequential pattern mining with the SPADE algorithm.

    SPADE (Sequential PAttern Discovery using Equivalence classes) [1]_ discovers the complete set of
    sequential patterns in a sequence database. It transforms the database into a vertical layout of id-lists
    and grows the patterns by temporal joins of id-lists within equivalence classes of patterns that share a
    prefix, so that the database is scanned only to build the id-lists.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("SPADE", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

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
    SPADEPlus : SPADE with maximum length and gap constraints.
    bitSPADE : SPADE over bit-vector id-lists.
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

    The id-list of a pattern :math:`\alpha` maps every sequence that contains :math:`\alpha` to the positions of
    the itemsets at which an occurrence of :math:`\alpha` ends; the id-list of an item lists all the itemsets that
    contain it. The support of :math:`\alpha` is the number of sequences in its id-list. Two patterns are in the same
    equivalence class if they share the prefix obtained by removing their last item. A temporal join of the
    id-lists of two patterns of a class is either an S-step, in which the new item occurs in a later itemset, or an
    I-step, in which it occurs in the same itemset as the last item. A candidate is a pattern whose support the
    algorithm computes and compares with minSup.

    The keys of :meth:`getPatterns` are str: a pattern of one item is the item itself, and a longer pattern is the ``str`` of a tuple in which every itemset is followed by ``'-1'``, e.g. ``"('a', 'b', '-1', 'c', '-1')"`` for <(a b) c>.

    The program was written by Suzuki Shota under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    SPADE transforms the database once into the id-lists of the items and then computes the support of every
    candidate by a temporal join of two id-lists of its equivalence class, so that the sequences are not scanned
    again. The algorithm has the following steps.

    1. *Vertical database.* One scan builds a dictionary that maps every item to its id-list (sequence id to the
       positions of the itemsets that contain the item). The items whose id-list has fewer than minSup sequences
       are removed, since every supersequence of an infrequent item is infrequent.
    2. *2-patterns.* For every pair of distinct frequent items :math:`x, y` the code forms the S-step id-lists of
       :math:`\langle x\, y \rangle` and :math:`\langle y\, x \rangle`, which keep the positions of the second item
       that lie after the first position of the first item, and the I-step id-list of :math:`(x y)`, the
       intersection of the positions; for every item :math:`x` it also forms :math:`\langle x\, x \rangle` from the
       positions after the first one. The frequent 2-patterns form the equivalence classes of the single items.
    3. *Joins within a class.* For two frequent patterns :math:`\langle P\, x \rangle` and :math:`\langle P\, y
       \rangle` of the class of a prefix :math:`P`, both ending in an S-step, the joins give
       :math:`\langle P\, x\, y \rangle`, :math:`\langle P\, y\, x \rangle` and :math:`\langle P\, (x y) \rangle`;
       a pattern ending in an I-step is joined with every S-step pattern :math:`\langle P\, y \rangle` of its class
       to give its S-extension by :math:`y`, and two patterns ending in I-steps give an I-step pattern. Every frequent
       :math:`(k+1)`-pattern is obtained in this way, since the two :math:`k`-patterns it is joined from are its
       subsequences and therefore frequent.
    4. *Pruning and recursion.* The support of a joined pattern is the number of sequences of its id-list. A
       pattern whose support is at least minSup, and which has not been recorded yet, is recorded and extended
       depth-first within its new class; any other is discarded, which is safe since the id-list of a
       supersequence covers at most the sequences of the id-list of its subsequence (:math:`sup(\alpha') \leq
       sup(\alpha)`).
    5. *Termination.* The search ends when no class has two members left to join, and the patterns are returned by
       :meth:`getPatterns`.

    *Deviation from [1]_.* The paper stores (sequence id, itemset id) pairs for the occurrences of the whole
    pattern; the code keeps only the end positions of the last itemset, and an S-step compares them with the first
    end position of the other pattern, which is sufficient for containment without time constraints. Some joins
    are formed from two different pairs of patterns (e.g. both orders of a pair); the support of such a candidate is
    computed again, but :meth:`getNumberOfCandidates` counts it once, as :meth:`getCandidatePatterns` lists it once.

    *Running example* (the database of the Examples, minSup = 2). The id-lists are a {1: [0], 2: [0], 3: [0]},
    b {1: [0], 3: [0], 4: [0]}, c {1: [1], 2: [1], 3: [1], 4: [1]} and d {1: [2], 2: [2], 4: [2]} (the sequence ids
    of the table, and the itemset positions counted from 0), so all four items are frequent. Of the 22 2-candidates,
    the S-step patterns :math:`\langle a c \rangle` (3), :math:`\langle a d \rangle` (2), :math:`\langle b c \rangle`
    (3), :math:`\langle b d \rangle` (2), :math:`\langle c d \rangle` (3) and the I-step pattern :math:`(a b)` (2) are
    frequent. The join of :math:`\langle a c \rangle` and :math:`\langle a d \rangle` gives :math:`\langle a c d
    \rangle` with the id-list {1: [2], 2: [2]}, hence support 2, whereas :math:`\langle a d c \rangle` has support 0.
    :meth:`getNumberOfCandidates` returns 42 (4 items, 22 2-candidates and 16 distinct longer joins), and 13
    sequential patterns are found.

    References
    ----------
    .. [1] M. J. Zaki, "SPADE: an efficient algorithm for mining frequent sequences," *Machine Learning*, vol. 42, no. 1-2, pp. 31-60, 2001.
       https://doi.org/10.1023/A:1007652502315

    Examples
    --------
    >>> _ = open("sequences.txt", "w").write("a b -1 c -1 d\na -1 c -1 d\na b -1 c\nb -1 c -1 d\n")
    >>> from PAMI.sequentialPattern.basic.SPADE import SPADE
    >>> miner = SPADE("sequences.txt", minSup=2)
    >>> miner.mine()
    Sequential Frequent patterns were generated successfully using SPADE algorithm 
    >>> for pattern, support in sorted(miner.getPatterns().items(), key=str):
    ...     print(repr(pattern), support)
    "('a', '-1', 'c', '-1')" 3
    "('a', '-1', 'c', '-1', 'd', '-1')" 2
    "('a', '-1', 'd', '-1')" 2
    "('a', 'b', '-1')" 2
    "('a', 'b', '-1', 'c', '-1')" 2
    "('b', '-1', 'c', '-1')" 3
    "('b', '-1', 'c', '-1', 'd', '-1')" 2
    "('b', '-1', 'd', '-1')" 2
    "('c', '-1', 'd', '-1')" 3
    'a' 3
    'b' 3
    'c' 4
    'd' 3

    >>> miner.getPatternsAsDataFrame().shape
    (13, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.sequentialPattern.basic.SPADE inputFile outputFile minSup [sep]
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


    def make2LenDatabase(self):
        """
        To make 2 length frequent patterns by joining two one length patterns by breadth-first search technique  and update xlen Database to sequential database
        """
        self._xLenDatabase = {}
        keyList=[i for i in self._Database.keys()]
        nextDatabase={i:{} for i in self._Database.keys()}
        nextDatabaseSame={i:{} for i in self._Database.keys()}
        keyNumber=-1
        for key1 in keyList:
            keyNumber+=1
            for key2 in keyList[keyNumber:]:
                if key1!=key2:


                    if len(self._Database[key1].keys())>=len(self._Database[key1].keys()):
                        nextDatabase[key1][key2] = {}
                        nextDatabase[key2][key1] = {}
                        nextDatabaseSame[key1][key2] = {}

                        for seq in self._Database[key2].keys():
                            if seq in self._Database[key1].keys():
                                x=[i for i in self._Database[key1][seq] if i >self._Database[key2][seq][0]]
                                if len(x) != 0:
                                    nextDatabase[key2][key1][seq]=x
                                x = [i for i in self._Database[key2][seq] if i > self._Database[key1][seq][0]]
                                if len(x) != 0:
                                    nextDatabase[key1][key2][seq]=x
                                x=list(sorted(set(self._Database[key1][seq])&set(self._Database[key2][seq])))
                                if len(x)!=0:
                                    nextDatabaseSame[key1][key2][seq]=x
                    else:
                        nextDatabase[key1][key2] = {}
                        nextDatabase[key2][key1] = {}
                        nextDatabaseSame[key1][key2] = {}

                        for seq in self._Database[key1].keys():
                            x = [i for i in self._Database[key1][seq] if
                                                                    i > self._Database[key2][seq][0]]
                            if len(x)!=0:
                                nextDatabase[key2][key1][seq]=0
                            x = [i for i in self._Database[key2][seq] if
                                                                    i > self._Database[key1][seq][0]]
                            if len(x)!=0:
                                nextDatabase[key1][key2][seq]=x
                            x= list(
                                sorted(set(self._Database[key1][seq]) & set(self._Database[key2][seq])))
                            if len(x)!=0:
                                nextDatabaseSame[key1][key2][seq]=x
                else:
                    nextDatabase[key1][key2] = {}
                    for seq in self._Database[key2].keys():
                        if len(self._Database[key1][seq])>=2:
                            nextDatabase[key1][key2][seq]= self._Database[key2][seq][1:]
        self._xLenDatabase[2] = {tuple([i]): {} for i in nextDatabase.keys()}
        for key1 in nextDatabase.keys():
            for key2 in nextDatabase[key1].keys():
                self._recordCandidate((key1, self._sepSeq, key2, self._sepSeq))
                if len(nextDatabase[key1][key2].keys())>=self._minSup:
                    self._finalPatterns[str((key1,self._sepSeq,key2,self._sepSeq))]=len(nextDatabase[key1][key2].keys())
                    self._xLenDatabase[2][tuple([key1])][key2]=nextDatabase[key1][key2]
        self._xLenDatabaseSame[2]={tuple([i]): {} for i in nextDatabaseSame.keys()}
        for key1 in nextDatabaseSame.keys():
            for key2 in nextDatabaseSame[key1].keys():
                self._recordCandidate((key1, key2, self._sepSeq))
                if len(nextDatabaseSame[key1][key2].keys()) >= self._minSup:
                    self._finalPatterns[str((key1,key2,self._sepSeq))]=len(nextDatabaseSame[key1][key2].keys())
                    self._xLenDatabaseSame[2][tuple([key1])][key2]={i:nextDatabaseSame[key1][key2][i] for i in nextDatabaseSame[key1][key2].keys()}
                    self._xLenDatabaseSame[2][tuple([key2])][key1] = {i: nextDatabaseSame[key1][key2][i] for i in nextDatabaseSame[key1][key2].keys()}

    def make3LenDatabase(self):
        """
        To call each 2 length patterns to make 3 length frequent patterns depth-first search technique
        """
        for i in self._xLenDatabase[2].keys():
            for k in self._xLenDatabase[2][i].keys():
                self.makexLenDatabase(2,i,k)
        for i in self._xLenDatabaseSame[2].keys():
            for k in self._xLenDatabaseSame[2][i].keys():
                self.makexLenDatabaseSame(2,i,k)

    def makexLenDatabase(self, rowLen, bs, latestWord):
            """
            Join the pattern ``bs`` + ``latestWord``, whose last item is in a new itemset, with every other pattern
            of length rowLen with the prefix ``bs``, record the frequent joins of length rowLen + 1 and extend them
            recursively.

            Parameters
            ----------
            rowLen : int
                Length of the patterns that are joined.
            bs : tuple
                The pattern without its last item.
            latestWord : str
                The last item of the pattern.
            """
            if rowLen+1 not in self._xLenDatabase:
                self._xLenDatabase[rowLen+1]={}
                self._xLenDatabaseSame[rowLen+1]={}
            for latestWord2 in self._xLenDatabase[rowLen][bs].keys():
                if latestWord != latestWord2:

                    if len(self._xLenDatabase[rowLen][bs][latestWord].keys()) <= len(self._xLenDatabase[rowLen][bs][latestWord2].keys()):
                        next1={}
                        next2={}
                        nextSame={}

                        for seq in self._xLenDatabase[rowLen][bs][latestWord].keys():
                            if seq in self._xLenDatabase[rowLen][bs][latestWord2].keys():
                                if self._xLenDatabase[rowLen][bs][latestWord2][seq]!=[] and self._xLenDatabase[rowLen][bs][latestWord][seq]!=[]:
                                    x = [i for i in self._xLenDatabase[rowLen][bs][latestWord2][seq] if
                                            i > self._xLenDatabase[rowLen][bs][latestWord][seq][0]]
                                    if len(x) != 0:
                                        next1[seq] = x
                                    x = [i for i in self._xLenDatabase[rowLen][bs][latestWord][seq] if
                                            i > self._xLenDatabase[rowLen][bs][latestWord2][seq][0]]
                                    if len(x) != 0:
                                        next2[seq] = x
                                    x = list(sorted(set(self._xLenDatabase[rowLen][bs][latestWord][seq]) & set(
                                        self._xLenDatabase[rowLen][bs][latestWord2][seq])))
                                    if len(x) != 0:
                                        nextSame[seq] = x
                        self._recordJoin(self.makeNextRow(bs, latestWord, latestWord2)[0])
                        if len(next1)>=self._minSup:
                            nextRow,nextbs= self.makeNextRow(bs,latestWord,latestWord2)
                            if str(nextRow) not in self._finalPatterns.keys():
                                self._finalPatterns[str(nextRow)] = len(next1)
                                if nextbs not in self._xLenDatabase[rowLen + 1]:
                                    self._xLenDatabase[rowLen + 1][nextbs]={}
                                self._xLenDatabase[rowLen+1][nextbs][latestWord2]={i:next1[i] for i in next1}
                                self.makexLenDatabase(rowLen+1,nextbs,latestWord2)
                        self._recordJoin(self.makeNextRow(bs, latestWord2, latestWord)[0])
                        if len(next2)>=self._minSup:
                            nextRow,nextbs = self.makeNextRow(bs, latestWord2, latestWord)
                            if str(nextRow) not in self._finalPatterns.keys():
                                if nextbs not in self._xLenDatabase[rowLen + 1]:
                                    self._xLenDatabase[rowLen + 1][nextbs]={}
                                self._finalPatterns[str(nextRow)] = len(next2)
                                self._xLenDatabase[rowLen+1][nextbs][latestWord] = {i:next2[i] for i in next2 }
                                self.makexLenDatabase(rowLen+1, nextbs, latestWord)
                        self._recordJoin(self.makeNextRowSame3(bs, latestWord, latestWord2)[0])
                        if len(nextSame) >= self._minSup:
                            nextRow,nextbs ,nextlste= self.makeNextRowSame3(bs, latestWord, latestWord2)
                            if str(nextRow) not in self._finalPatterns.keys():
                                if nextbs not in self._xLenDatabaseSame[rowLen + 1]:
                                    self._xLenDatabaseSame[rowLen + 1][nextbs]={}
                                self._finalPatterns[str(nextRow)] = len(nextSame)
                                self._xLenDatabaseSame[rowLen+1][nextbs][nextlste]={i:nextSame[i] for i in nextSame }
                                self.makexLenDatabaseSame(rowLen+1, nextbs, nextlste)

                    else:
                        next1 = {}
                        next2 = {}
                        nextSame = {}

                        for seq in self._xLenDatabase[rowLen][bs][latestWord2].keys():
                            if seq in self._xLenDatabase[rowLen][bs][latestWord].keys():
                                if self._xLenDatabase[rowLen][bs][latestWord2][seq] != [] and self._xLenDatabase[rowLen][bs][latestWord][seq] != []:
                                    x = [i for i in self._xLenDatabase[rowLen][bs][latestWord2][seq] if i > self._xLenDatabase[rowLen][bs][latestWord][seq][0]]
                                    if len(x)!=0:
                                        next1[seq]=x
                                    x= [i for i in self._xLenDatabase[rowLen][bs][latestWord][seq] if i > self._xLenDatabase[rowLen][bs][latestWord2][seq][0]]
                                    if len(x)!=0:
                                        next2[seq]=x
                                    x= list(sorted(set(self._xLenDatabase[rowLen][bs][latestWord][seq]) & set(
                                            self._xLenDatabase[rowLen][bs][latestWord2][seq])))
                                    if len(x)!=0:
                                        nextSame[seq]=x
                        self._recordJoin(self.makeNextRow(bs, latestWord, latestWord2)[0])
                        if len(next1) >= self._minSup:
                            nextRow,nextbs = self.makeNextRow(bs, latestWord, latestWord2)
                            if str(nextRow) not in self._finalPatterns.keys():
                                if nextbs not in self._xLenDatabase[rowLen + 1]:
                                    self._xLenDatabase[rowLen+1][nextbs]={}
                                self._finalPatterns[str(nextRow)] = len(next1)
                                self._xLenDatabase[rowLen + 1][nextbs][latestWord2] ={i:next1[i] for i in next1}
                                self.makexLenDatabase(rowLen+1, nextbs, latestWord2)
                        self._recordJoin(self.makeNextRow(bs, latestWord2, latestWord)[0])
                        if len(next2) >= self._minSup:
                            nextRow,nextbs = self.makeNextRow(bs, latestWord2, latestWord)
                            if str(nextRow) not in self._finalPatterns.keys():
                                if nextbs not in self._xLenDatabase[rowLen + 1]:
                                    self._xLenDatabase[rowLen + 1][nextbs]={}
                                self._finalPatterns[str(nextRow)] = len(next2)
                                self._xLenDatabase[rowLen+1][nextbs][latestWord] = {i:next2[i] for i in next2 }
                                self.makexLenDatabase(rowLen+1, nextbs, latestWord)
                        self._recordJoin(self.makeNextRowSame3(bs, latestWord, latestWord2)[0])
                        if len(nextSame) >= self._minSup:
                            nextRow,nextbs,nextlate = self.makeNextRowSame3(bs,latestWord,latestWord2)
                            if str(nextRow) not in self._finalPatterns.keys():
                                if nextbs not in self._xLenDatabaseSame[rowLen + 1]:
                                    self._xLenDatabaseSame[rowLen + 1][nextbs]={}
                                self._finalPatterns[str(nextRow)] = len(nextSame)
                                self._xLenDatabaseSame[rowLen+1][nextbs][nextlate] = {i:nextSame[i] for i in nextSame}
                                self.makexLenDatabaseSame(rowLen+1, nextbs, nextlate)

                else:
                    next1= {}
                    for seq in self._xLenDatabase[rowLen][bs][latestWord2].keys():
                        if len(self._xLenDatabase[rowLen][bs][latestWord][seq])>=2:
                            next1[seq]= self._xLenDatabase[rowLen][bs][latestWord][seq][1:]
                    self._recordJoin(self.makeNextRow(bs, latestWord, latestWord2)[0])
                    if len(next1) >= self._minSup:
                        nextRow, nextbs= self.makeNextRow(bs,latestWord,latestWord2)
                        if str(nextRow) not in self._finalPatterns.keys():
                            if nextbs not in self._xLenDatabase[rowLen+1]:
                                self._xLenDatabase[rowLen+1][nextbs]={}
                            self._finalPatterns[str(nextRow)] = len(next1)
                            self._xLenDatabase[rowLen+1][nextbs][latestWord2] ={i:next1[i] for i in next1}
                            self.makexLenDatabase(rowLen+1, nextbs, latestWord2)
            if bs in self._xLenDatabaseSame[rowLen]:
                for latestWord2 in self._xLenDatabaseSame[rowLen][bs]:


                        if len(self._xLenDatabase[rowLen][bs][latestWord].keys()) <= len(
                                self._xLenDatabaseSame[rowLen][bs][latestWord2].keys()):
                            next1 = {}

                            for seq in self._xLenDatabase[rowLen][bs][latestWord].keys():
                                if seq in self._xLenDatabaseSame[rowLen][bs][latestWord2].keys():
                                    if self._xLenDatabaseSame[rowLen][bs][latestWord2][seq]:
                                        x= [i for i in self._xLenDatabase[rowLen][bs][latestWord][seq] if i > self._xLenDatabaseSame[rowLen][bs][latestWord2][seq][0]]
                                        if len(x) != 0:
                                            next1[seq] = x
                            self._recordJoin(self.makeNextRowSame(bs, latestWord2, latestWord)[0])
                            if len(next1) >= self._minSup:

                                nextRow ,nextbs= self.makeNextRowSame(bs, latestWord2, latestWord)
                                if str(nextRow) not in self._finalPatterns.keys():
                                    if nextbs not in self._xLenDatabase[rowLen + 1]:
                                        self._xLenDatabase[rowLen + 1][nextbs] = {}
                                    self._finalPatterns[str(nextRow)] = len(next1)
                                    self._xLenDatabase[rowLen + 1][nextbs][latestWord] = {i:next1[i] for i in next1}
                                    self.makexLenDatabase(rowLen + 1, nextbs, latestWord)

                        else:
                            next1 = {}
                            for seq in self._xLenDatabaseSame[rowLen][bs][latestWord2].keys():
                                if seq in self._xLenDatabase[rowLen][bs][latestWord].keys():
                                    if self._xLenDatabaseSame[rowLen][bs][latestWord2][seq]:
                                        x= [i for i in self._xLenDatabase[rowLen][bs][latestWord][seq] if
                                                         i > self._xLenDatabaseSame[rowLen][bs][latestWord2][seq][0]]
                                        if len(x) != 0:
                                            next1[seq] = x
                            self._recordJoin(self.makeNextRowSame(bs, latestWord2, latestWord)[0])
                            if len(next1) >= self._minSup:
                                nextRow,nextbs = self.makeNextRowSame(bs, latestWord2, latestWord)
                                if str(nextRow) not in self._finalPatterns.keys():
                                    if nextbs not in self._xLenDatabase[rowLen + 1]:
                                        self._xLenDatabase[rowLen + 1][nextbs] = {}
                                    self._finalPatterns[str(nextRow)] = len(next1)
                                    self._xLenDatabase[rowLen+1][nextbs][latestWord] = {i:next1[i] for i in next1}
                                    self.makexLenDatabase(rowLen + 1, nextbs,latestWord)

    def makexLenDatabaseSame(self, rowLen, bs, latestWord):
        """To make 3 or more length frequent patterns from pattern which the latest word is in different seq by depth-first search technique and update xlenDatabase to sequential database.

        Parameters
        ----------
        rowLen
            Row length of previous patterns.
        bs
            Previous patterns without the latest one.
        latestWord
            Latest word of previous patterns.
        """
        if rowLen + 1 not in self._xLenDatabase:
            self._xLenDatabase[rowLen + 1] = {}
            self._xLenDatabaseSame[rowLen + 1] = {}
        if bs in self._xLenDatabase[rowLen]:
            for latestWord2 in self._xLenDatabase[rowLen][bs]:
                if len(self._xLenDatabaseSame[rowLen][bs][latestWord].keys()) <= len(self._xLenDatabase[rowLen][bs][latestWord2].keys()):
                    next1 = {}

                    for seq in self._xLenDatabaseSame[rowLen][bs][latestWord].keys():
                        if seq in self._xLenDatabase[rowLen][bs][latestWord2].keys():
                            if self._xLenDatabaseSame[rowLen][bs][latestWord][seq]:
                                x= [i for i in self._xLenDatabase[rowLen][bs][latestWord2][seq] if
                                             i > self._xLenDatabaseSame[rowLen][bs][latestWord][seq][0]]
                                if len(x) != 0:
                                    next1[seq] = x
                    self._recordJoin(self.makeNextRowSame(bs, latestWord, latestWord2)[0])
                    if len(next1) >= self._minSup:
                        nextRow ,nextbs= self.makeNextRowSame(bs, latestWord, latestWord2)
                        if str(nextRow) not in self._finalPatterns.keys():
                            if nextbs not in self._xLenDatabase[rowLen + 1]:
                                self._xLenDatabase[rowLen + 1][nextbs] = {}
                            self._finalPatterns[str(nextRow)] = len(next1)
                            self._xLenDatabase[rowLen + 1][nextbs][latestWord2]= {i:next1[i] for i in next1}
                            self.makexLenDatabase(rowLen + 1, nextbs, latestWord2)

                else:
                    next1 = {}

                    for seq in self._xLenDatabase[rowLen][bs][latestWord2].keys():
                        if seq in self._xLenDatabaseSame[rowLen][bs][latestWord].keys():
                            if self._xLenDatabaseSame[rowLen][bs][latestWord][seq]:
                                x= [i for i in self._xLenDatabase[rowLen][bs][latestWord2][seq] if
                                             i > self._xLenDatabaseSame[rowLen][bs][latestWord][seq][0]]
                                if len(x) != 0:
                                    next1[seq] = x
                    self._recordJoin(self.makeNextRowSame(bs, latestWord, latestWord2)[0])
                    if len(next1) >= self._minSup:
                        nextRow,nextbs = self.makeNextRowSame(bs, latestWord, latestWord2)
                        if str(nextRow) not in self._finalPatterns.keys():
                            if nextbs not in self._xLenDatabase[rowLen + 1]:
                                self._xLenDatabase[rowLen + 1][nextbs] = {}
                            self._finalPatterns[str(nextRow)] = len(next1)
                            self._xLenDatabase[rowLen + 1][nextbs][latestWord2] = {i:next1[i] for i in next1}
                            self.makexLenDatabase(rowLen + 1,nextbs, latestWord2)
        if bs in self._xLenDatabaseSame[rowLen]:
            for latestWord2 in self._xLenDatabaseSame[rowLen][bs]:
                if latestWord2!=latestWord:
                    if len(self._xLenDatabaseSame[rowLen][bs][latestWord].keys()) <= len(
                            self._xLenDatabaseSame[rowLen][bs][latestWord2].keys()):
                        next1 = {}

                        for seq in self._xLenDatabaseSame[rowLen][bs][latestWord].keys():
                            if seq in self._xLenDatabaseSame[rowLen][bs][latestWord2].keys():
                                x= list(sorted(set(self._xLenDatabaseSame[rowLen][bs][latestWord][seq]) & set(
                                        self._xLenDatabaseSame[rowLen][bs][latestWord2][seq])))
                                if len(x) != 0:
                                    next1[seq] = x
                        self._recordJoin(self.makeNextRowSame2(bs, latestWord, latestWord2)[0])
                        if len(next1) >= self._minSup:

                                nextRow, nextbs,nextLate= self.makeNextRowSame2(bs, latestWord, latestWord2)
                                if str(nextRow) not in self._finalPatterns.keys():
                                    if nextbs not in self._xLenDatabaseSame[rowLen+1]:
                                        self._xLenDatabaseSame[rowLen + 1][nextbs] = {}

                                    self._finalPatterns[str(nextRow)] = len(next1)
                                    self._xLenDatabaseSame[rowLen + 1][nextbs][nextLate] = {i:next1[i] for i in next1}
                                    self.makexLenDatabaseSame(rowLen + 1, nextbs, nextLate)
                    else:
                        next1 = {}

                        for seq in self._xLenDatabaseSame[rowLen][bs][latestWord2].keys():
                            if seq in self._xLenDatabaseSame[rowLen][bs][latestWord].keys():
                                x= list(sorted(set(self._xLenDatabaseSame[rowLen][bs][latestWord][seq]) & set(
                                        self._xLenDatabaseSame[rowLen][bs][latestWord2][seq])))
                                if len(x) != 0:
                                    next1[seq] = x
                        self._recordJoin(self.makeNextRowSame2(bs, latestWord, latestWord2)[0])
                        if len(next1) >= self._minSup:

                                nextRow, nextbs,nextLate= self.makeNextRowSame2(bs, latestWord, latestWord2)
                                if str(nextRow) not in self._finalPatterns.keys():
                                    if nextbs not in self._xLenDatabaseSame[rowLen+1]:
                                        self._xLenDatabaseSame[rowLen + 1][nextbs] = {}

                                    self._finalPatterns[str(nextRow)] = len(next1)
                                    self._xLenDatabaseSame[rowLen + 1][nextbs][nextLate] = {i:next1[i] for i in next1}
                                    self.makexLenDatabaseSame(rowLen + 1, nextbs, nextLate)

    def makeNextRow(self,bs, latestWord, latestWord2):
        """
        To make pattern row when two patterns have the latest word in different sequence

        :param bs : previous pattern without the latest one
        :param latestWord : latest word of one previous pattern
        :param latestWord2 : latest word of other previous pattern
        """

        bs=bs+(self._sepSeq,latestWord)
        bs2=bs+(self._sepSeq,latestWord2,self._sepSeq)
        return bs2,bs

    def makeNextRowSame(self,bs, latestWord, latestWord2):
        """
        To make pattern row when one pattern have the latestWord1 in different sequence and other(latestWord2) in same

        :param bs : previous pattern without the latest one
        :param latestWord : latest word of one previous pattern in same sequence
        :param latestWord2 : latest word of other previous pattern in different sequence
        """

        bs=list(bs)
        #x=1
        x2=[latestWord,]
        while bs:
            x=bs.pop()
            if x!=self._sepSeq:
                x2.append(x)
            else:
                break
        x2=list(sorted(set(x2)))
        if len(bs)!=0:
            bs=tuple(bs)+(self._sepSeq,)+tuple(x2)
        else:
            bs=tuple(x2)
        bs2=tuple(bs)+(self._sepSeq,latestWord2,self._sepSeq)
        return bs2,bs


    def makeNextRowSame2(self,bs, latestWord, latestWord2):
        """
        To make pattern row when two patterns have the latest word in same sequence

        :param bs : previous pattern without the latest one
        :param latestWord : latest word of one previous pattern
        :param latestWord2 : latest word of the other previous pattern
        """

        bs = list(bs)
        #x = 1
        x2 = [latestWord, latestWord2]
        while bs:
            x = bs.pop()
            if x != self._sepSeq:
                x2.append(x)
            else:
                break
        x2 = list(sorted(set(x2)))
        x3 = x2.pop()
        if len(bs)!=0:
            bs = tuple(bs)+(self._sepSeq,)+ tuple(x2)
        else:
            bs = tuple(x2)
        bs2 = tuple(bs) + (x3, self._sepSeq)

        return bs2, bs, x3


    def makeNextRowSame3(self, bs, latestWord, latestWord2):
        """
        To make pattern row when two patterns have the latest word in different sequence and both latest word is in same sequence

        :param bs : previous pattern without the latest one
        :param latestWord : latest word of one previous pattern
        :param latestWord2 : latest word of other previous pattern
        """

        x = list(sorted({latestWord, latestWord2}))
        x2 = x.pop()
        x3=x.pop()
        bs = bs + (self._sepSeq,x3)
        bs2 = bs + (x2,)
        return  bs2,bs,x2

    def _recordJoin(self, pattern):
        """Record a joined candidate the first time its support is computed.

        The same candidate can be joined from two pairs of patterns (both orders of a pair, or a pattern reached
        again), so that its support is computed more than once; it is one candidate and is counted once.

        :param pattern: the candidate, a tuple of items and ``sepSeq`` tokens
        """
        if pattern not in self._joinedCandidates:
            self._joinedCandidates.add(pattern)
            self._recordCandidate(pattern)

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
        self._joinedCandidates = set()
        self._Database = []
        self._startTime = _ab._time.time()
        self._creatingItemSets()
        self._finalPatterns = {}
        self._minSup = self._convert(self._userMinSup)
        self._xLenDatabase = {}
        self._xLenDatabaseSame = {}
        self.make1LenDatabase()
        self.make2LenDatabase()
        self.make3LenDatabase()
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Sequential Frequent patterns were generated successfully using SPADE algorithm ")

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
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = SPADE(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        else:
            _ap = SPADE(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python SPADE.py inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
