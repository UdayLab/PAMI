"""bitSPADE: sequential pattern mining in sequence databases.

The algorithm is implemented by the class :class:`bitSPADE`.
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
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod


class bitSPADE(CandidatePatternsMixin, _ab._sequentialPatterns):
    r"""Sequential pattern mining with SPADE over bit-vector id-lists.

    bitSPADE discovers the sequential patterns of a sequence database with the vertical search of SPADE [1]_, but
    stores the occurrences of a pattern in each sequence as a bit vector over the itemsets of the sequence.
    The S-step and I-step joins become bitwise operations: an S-step shifts the bits of the prefix so that
    only later itemsets remain, and an I-step intersects the bits of two patterns.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("bitSPADE", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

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
    SPADE : SPADE over (sequence id, itemset id) id-lists.
    SPAM : Depth-first search over bitmaps.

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

    The bit vector of a pattern :math:`\alpha` in a sequence :math:`s` is an integer whose bit :math:`k` (bit 0 for
    the first itemset) is set if an occurrence of :math:`\alpha` in :math:`s` ends at the :math:`k`-th itemset of
    :math:`s`; the id-list of :math:`\alpha` maps every sequence that contains :math:`\alpha` to its non-zero bit
    vector, and the support of :math:`\alpha` is the number of sequences in its id-list. Two patterns are in the same
    equivalence class if they share the prefix obtained by removing their last item. A candidate is a pattern whose
    support the algorithm computes and compares with minSup.

    The keys of :meth:`getPatterns` are str: a pattern of one item is the item itself, and a longer pattern is the ``str`` of a tuple in which every itemset is followed by ``'-1'``, e.g. ``"('a', 'b', '-1', 'c', '-1')"`` for <(a b) c>.

    The program was written by Suzuki Shota under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    bitSPADE follows the search of :class:`SPADE` (temporal joins of id-lists within equivalence classes), with the
    positions of every sequence encoded as the bits of one integer, so that a join is a constant number of integer
    operations per sequence. The algorithm has the following steps.

    1. *Vertical database.* One scan builds a dictionary that maps every item to its id-list of bit vectors; the
       items whose id-list has fewer than minSup sequences are removed, since every supersequence of an infrequent
       item is infrequent.
    2. *S-step transformation.* The S-step of a bit vector :math:`v` clears its lowest set bit and sets every higher
       bit up to the length :math:`L` of the longest sequence, :math:`T(v) = (2^L - 1) \wedge \neg(2\,(v \wedge -v) - 1)`,
       so that :math:`T(v)` marks exactly the itemsets after the first end of an occurrence.
    3. *Joins.* The S-step join of :math:`\langle P\, x \rangle` and :math:`\langle P\, y \rangle` (giving
       :math:`\langle P\, x\, y \rangle`) is :math:`T(v_{Px}) \wedge v_{Py}` in every sequence of both id-lists,
       and the I-step join (giving :math:`\langle P\, (x y) \rangle`) is :math:`v_{Px} \wedge v_{Py}`; sequences
       whose result is 0 are dropped. As in SPADE, the 2-patterns are formed from all pairs of frequent items,
       including :math:`\langle x\, x \rangle`, and the longer patterns are formed within the classes.
    4. *Pruning and recursion.* A joined pattern whose id-list has at least minSup sequences, and which has not
       been recorded yet, is recorded and extended depth-first within its new class; any other is discarded, which
       is safe since a bitwise AND never sets a bit that is clear in its operands, so that the id-list of an
       extension has no more sequences than that of its prefix.
    5. *Termination.* The search ends when no class has two members left to join, and the patterns are returned by
       :meth:`getPatterns`.

    *Deviation from [1]_.* SPADE stores (sequence id, itemset id) pairs; the bit-vector id-lists of the code follow
    the bitmap representation of SPAM. As in :class:`SPADE`, a candidate formed by two different joins is tested
    again, but it is counted once by :meth:`getNumberOfCandidates`, as it is listed once by
    :meth:`getCandidatePatterns`.

    *Running example* (the database of the Examples, minSup = 2, :math:`L = 3`). The bit vectors are a
    {1: 001, 2: 001, 3: 001}, c {1: 010, 2: 010, 3: 010, 4: 010} and d {1: 100, 2: 100, 4: 100} (sequence ids of the
    table, bits written with bit 0 on the right). The S-step of a gives 110 in sequences 1 to 3, and its AND with
    the bits of c gives 010 in these sequences, so that :math:`\langle a c \rangle` has support 3. The S-step of
    :math:`\langle a c \rangle` gives 100, whose AND with :math:`\langle a d \rangle` (100 in sequences 1 and 2)
    yields :math:`\langle a c d \rangle` with support 2. :meth:`getNumberOfCandidates` returns 42, as for SPADE, and
    13 sequential patterns are found.

    References
    ----------
    .. [1] M. J. Zaki, "SPADE: an efficient algorithm for mining frequent sequences," *Machine Learning*, vol. 42, no. 1-2, pp. 31-60, 2001.
       https://doi.org/10.1023/A:1007652502315

    Examples
    --------
    >>> _ = open("sequences.txt", "w").write("a b -1 c -1 d\na -1 c -1 d\na b -1 c\nb -1 c -1 d\n")
    >>> from PAMI.sequentialPattern.basic.bitSPADE import bitSPADE
    >>> miner = bitSPADE("sequences.txt", minSup=2)
    >>> miner.mine()
    Sequential Frequent patterns were generated successfully using bitSPADE algorithm 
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

       $ python -m PAMI.sequentialPattern.basic.bitSPADE inputFile outputFile minSup [sep]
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
                            idDatabase[data][lineNumber]=idDatabase[data][lineNumber]|2**seqNumber
                        else:
                            idDatabase[data][lineNumber] = 0b0
                            idDatabase[data][lineNumber]=idDatabase[data][lineNumber]|2**seqNumber
                            alreadyInLine[data].append(lineNumber)
                    else:
                        idDatabase[data]={}
                        idDatabase[data][lineNumber]=0b0
                        idDatabase[data][lineNumber]=idDatabase[data][lineNumber]|2**seqNumber
                        alreadyInData.append(data)
                        alreadyInLine[data]=[]
                        alreadyInLine[data].append(lineNumber)



                seqNumber+=1
            lineNumber+=1

        self._recordCandidates((item,) for item in idDatabase)
        self._Database={i :idDatabase[i] for i in idDatabase.keys() if len(idDatabase[i]) >=self._minSup}
        
        self._finalPatterns={key:len(idDatabase[key]) for key in self._Database.keys()}
    def _transformBinary(self,n):
        """Do the S-step on the bits of the itemsets of one sequence.

        Bit k stands for the k-th itemset of the sequence (bit 0 for the first), so that the S-step keeps every
        itemset after the first one whose bit is set: the lowest set bit is cleared and all higher bits up to the
        length of the longest sequence are set.

        Parameters
        ----------
        n
            Int itemset.
        """
        if n==0b0:
            return 0
        lowest = n & -n
        return self._fullMask & ~((lowest << 1) - 1)

    transform_binary = _deprecatedMethod('_transformBinary', 'transform_binary')

    def sStep(self,database):
        """Make new database by sStep.

        Parameters
        ----------
        database
            See the description above.

        Returns
        -------
        object
            SStepDatabase: dict database converted by sStep.
        """
        sStepDatabase={k:self._transformBinary(v) for k,v in database.items() if self._transformBinary(v)!=0}
        
        return sStepDatabase

 

    def combDifPatterns(self,database1,database2):
        """Combine two patterns have different eid.

        Parameters
        ----------
        database1 : dict
            The pattern comes before.
        database2
            See the description above.

        Returns
        -------
        object
            NewDatabase:dict the pattern made by two patterns({database1, database2})
        """
        database1=self.sStep(database1)
        newDatabase={}
        if len(database1.keys())>len(database2.keys()):
            for line in database2.keys():
                 if line in database1.keys():
                       newDatabase[line]=database1[line]&database2[line]
        else:
            for line in database1.keys():
                 if line in database2.keys():
                       newDatabase[line]=database1[line]&database2[line]
        newDatabase={line:sup for line,sup in newDatabase.items() if sup!=0 }
        return newDatabase

    def combSamePatterns(self,database1,database2):
        """Combine two patterns have same eid.

        Parameters
        ----------
        database1 : dict
            The pattern comes before.
        database2
            See the description above.

        Returns
        -------
        object
            NewDatabase:dict the pattern made by two patterns({{database1, database2}})
        """
        newDatabase={}
        if len(database1.keys())>len(database2.keys()):
            for line in database2.keys():
                 if line in database1.keys():
                       newDatabase[line]=database1[line]&database2[line]
        else:
            for line in database1.keys():
                 if line in database2.keys():
                       newDatabase[line]=database1[line]&database2[line]
        newDatabase={line:sup for line,sup in newDatabase.items() if sup!=0 }
        return newDatabase
            


    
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

                    nextDatabase[key1][key2] = self.combDifPatterns(self._Database[key1],self._Database[key2])
                    nextDatabase[key2][key1] =self.combDifPatterns(self._Database[key2],self._Database[key1])
                    nextDatabaseSame[key1][key2]=self.combSamePatterns(self._Database[key1],self._Database[key2])

                else:
                    nextDatabase[key1][key2] = self.combDifPatterns(self._Database[key1],self._Database[key2])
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

                        next1=self.combDifPatterns(self._xLenDatabase[rowLen][bs][latestWord], self._xLenDatabase[rowLen][bs][latestWord2])
                        next2=self.combDifPatterns(self._xLenDatabase[rowLen][bs][latestWord2],self._xLenDatabase[rowLen][bs][latestWord])
                        nextSame=self.combSamePatterns(self._xLenDatabase[rowLen][bs][latestWord],self._xLenDatabase[rowLen][bs][latestWord2])

                        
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
                    next1= self.combDifPatterns(self._xLenDatabase[rowLen][bs][latestWord], self._xLenDatabase[rowLen][bs][latestWord2])
                    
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


                            next1 = self.combDifPatterns(self._xLenDatabaseSame[rowLen][bs][latestWord2], self._xLenDatabase[rowLen][bs][latestWord])

                            
                            self._recordJoin(self.makeNextRowSame(bs, latestWord2, latestWord)[0])
                            if len(next1) >= self._minSup:

                                nextRow ,nextbs= self.makeNextRowSame(bs, latestWord2, latestWord)
                                if str(nextRow) not in self._finalPatterns.keys():
                                    if nextbs not in self._xLenDatabase[rowLen + 1]:
                                        self._xLenDatabase[rowLen + 1][nextbs] = {}
                                    self._finalPatterns[str(nextRow)] = len(next1)
                                    self._xLenDatabase[rowLen + 1][nextbs][latestWord] = {i:next1[i] for i in next1}
                                    self.makexLenDatabase(rowLen + 1, nextbs, latestWord)

                       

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
                    next1 =self.combDifPatterns(self._xLenDatabaseSame[rowLen][bs][latestWord], self._xLenDatabase[rowLen][bs][latestWord2])
                    self._recordJoin(self.makeNextRowSame(bs, latestWord, latestWord2)[0])
                    if len(next1) >= self._minSup:
                        nextRow ,nextbs= self.makeNextRowSame(bs, latestWord, latestWord2)
                        if str(nextRow) not in self._finalPatterns.keys():
                            if nextbs not in self._xLenDatabase[rowLen + 1]:
                                self._xLenDatabase[rowLen + 1][nextbs] = {}
                            self._finalPatterns[str(nextRow)] = len(next1)
                            self._xLenDatabase[rowLen + 1][nextbs][latestWord2]= {i:next1[i] for i in next1}
                            self.makexLenDatabase(rowLen + 1, nextbs, latestWord2)

               
        if bs in self._xLenDatabaseSame[rowLen]:
            for latestWord2 in self._xLenDatabaseSame[rowLen][bs]:
                if latestWord2!=latestWord:
                        next1= self.combSamePatterns(self._xLenDatabaseSame[rowLen][bs][latestWord], self._xLenDatabaseSame[rowLen][bs][latestWord2])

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

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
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
        self._fullMask = (1 << max((len(sequence) for sequence in self._Database), default=0)) - 1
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
        print("Sequential Frequent patterns were generated successfully using bitSPADE algorithm ")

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
            _ap = bitSPADE(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        else:
            _ap = bitSPADE(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python bitSPADE.py inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
