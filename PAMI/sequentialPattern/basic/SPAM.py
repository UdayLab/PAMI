"""SPAM: sequential pattern mining in sequence databases.

The algorithm is implemented by the class :class:`SPAM`.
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


class SPAM(CandidatePatternsMixin, _ab._sequentialPatterns):
    r"""Sequential pattern mining with the SPAM algorithm.

    SPAM (Sequential PAttern Mining) [1]_ discovers the complete set of sequential patterns of a sequence
    database by a depth-first search of the lexicographic sequence tree. Each pattern is represented by one
    bitmap per sequence, with one bit per itemset, and supports are counted by bitwise operations: the
    S-step transforms the bitmap of the prefix (every bit after the first set bit becomes 1) and ANDs it with
    the bitmap of the new item, and the I-step ANDs the two bitmaps directly.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("SPAM", ...)``, which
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
    SPADE : Vertical search over id-lists.
    bitSPADE : SPADE over bit vectors.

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

    The bitmap of a pattern :math:`\alpha` holds, for every sequence, an integer with one bit per itemset, in which
    the bit of an itemset is set if an occurrence of :math:`\alpha` ends at it; the bit of the first itemset is the
    most significant of :math:`L` bits, where :math:`L` is the number of itemsets of the longest sequence. The
    support of :math:`\alpha` is the number of sequences whose integer is non-zero. In the lexicographic sequence
    tree, the children of a pattern are its S-extensions, by an item in a new itemset, and its I-extensions, by an
    item added to the last itemset. A candidate is a pattern whose support the algorithm computes and compares with
    minSup.

    The keys of :meth:`getPatterns` are str: the items and the ``sepSeq`` markers of the pattern joined by
    ``sep`` and ended by ``-2``, e.g. ``'a\tb\t-1\tc\t-1\t-2'`` for <(a b) c>.

    The program was written by Suzuki Shota under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    SPAM traverses the lexicographic sequence tree depth-first, computes the bitmap of every child from the bitmap
    of its parent and that of one item, and restricts the items tried at a node to those that were frequent
    extensions of its parent. The algorithm has the following steps.

    1. *Bitmaps of the items.* One scan builds the bitmap of every item, a list with one integer per sequence. The
       items whose support is below minSup are removed, since every supersequence of an infrequent item is
       infrequent; the frequent items, in the order of their first occurrence, are the roots of the tree, each
       with all frequent items as S-step candidates and the later frequent items as I-step candidates.
    2. *S-step.* For a pattern :math:`\alpha` with bitmap :math:`B_\alpha`, the transformed bitmap clears, in every
       sequence, the first set bit and sets every later bit, so that it marks the itemsets after the first end of
       an occurrence; its AND with the bitmap of an item :math:`y` is the bitmap of the S-extension of
       :math:`\alpha` by :math:`y`.
    3. *I-step.* The AND of :math:`B_\alpha` with the bitmap of an item :math:`y` is the bitmap of the I-extension
       of :math:`\alpha` by :math:`y`.
    4. *Pruning.* An extension whose support is at least minSup is recorded. The children of an S-extension by
       :math:`i` are tried only with the frequent S-step items of the parent (S-steps) and those of them after
       :math:`i` (I-steps), and the children of an I-extension by :math:`i` only with the same S-step items and the
       frequent I-step items after :math:`i`. This is the pruning of [1]_, and it is safe since an item that is
       not a frequent extension of :math:`\alpha` is not a frequent extension of any descendant of
       :math:`\alpha`, whose occurrences extend occurrences of :math:`\alpha`.
    5. *Termination.* A branch ends when a node has no frequent extension, and the patterns are returned by
       :meth:`getPatterns`.

    *Invariant.* At every node, the bitmap of the pattern is exact: a set bit marks an itemset at which an
    occurrence ends, and the I-step candidates follow the last item of the pattern in the item order, so that every
    pattern is generated exactly once.

    *Running example* (the database of the Examples, minSup = 2, :math:`L = 3`). The bitmap of a is
    [100, 100, 100, 000] (sequences 1 to 4 of the table, the first itemset as the leftmost bit) and that of c is
    [010, 010, 010, 010]. The S-step of a gives [011, 011, 011, 000], whose AND with the bitmap of c gives
    [010, 010, 010, 000], so that :math:`\langle a c \rangle` has support 3; the S-step candidates of
    :math:`\langle a c \rangle` are the frequent S-step items of a, namely c and d, which yield
    :math:`\langle a c d \rangle` (2). The root a is tested with 4 S-step and 3 I-step items, of which c, d and
    b, respectively, are frequent. :meth:`getNumberOfCandidates` returns 42 (4 items, 22 children of the roots and
    16 deeper extensions), and 13 sequential patterns are found.

    References
    ----------
    .. [1] J. Ayres, J. Flannick, J. Gehrke and T. Yiu, "Sequential pattern mining using a bitmap representation," in *Proc. ACM SIGKDD*,
       2002, pp. 429-435. https://doi.org/10.1145/775047.775109

    Examples
    --------
    >>> _ = open("sequences.txt", "w").write("a b -1 c -1 d\na -1 c -1 d\na b -1 c\nb -1 c -1 d\n")
    >>> from PAMI.sequentialPattern.basic.SPAM import SPAM
    >>> miner = SPAM("sequences.txt", minSup=2)
    >>> miner.mine()
    Frequent patterns were generated successfully using SPAM algorithm 
    >>> for pattern, support in sorted(miner.getPatterns().items(), key=str):
    ...     print(repr(pattern), support)
    'a\t-1\tc\t-1\t-2' 3
    'a\t-1\tc\t-1\td\t-1\t-2' 2
    'a\t-1\td\t-1\t-2' 2
    'a\t-2' 3
    'a\tb\t-1\t-2' 2
    'a\tb\t-1\tc\t-1\t-2' 2
    'b\t-1\tc\t-1\t-2' 3
    'b\t-1\tc\t-1\td\t-1\t-2' 2
    'b\t-1\td\t-1\t-2' 2
    'b\t-2' 3
    'c\t-1\td\t-1\t-2' 3
    'c\t-2' 4
    'd\t-2' 3

    >>> miner.getPatternsAsDataFrame().shape
    (13, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.sequentialPattern.basic.SPAM inputFile outputFile minSup [sep]
    """

    _minSup = float()
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _maxSeqLen=0
    _sepSeq=""

    def __init__(self, iFile, minSup, sep='\t', sepSeq='-1'):
        self._finalPatterns = {}
        self._Database = []
        self._idDatabase = {}
        super().__init__(iFile, minSup, sep, sepSeq)

    def _creatingItemSets(self):
        """
        Storing the complete sequences of the database/input file in a database variable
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


    def make2BitDatabase(self):
        """
        To make 1 length frequent patterns by breadth-first search technique   and update Database to sequential database
        """
        self._maxSeqLen=max([len(i) for i in self._Database])
        lineNumber=0
        idDatabase={}
        for line in self._Database:
            seqNumber=1
            for seq in line:

                for data in seq:
                    if data in idDatabase:
                        while lineNumber+1!=len(idDatabase[data]):
                            idDatabase[data].append(0)
                        idDatabase[data][lineNumber]+=int(2**(self._maxSeqLen-seqNumber))

                    else:
                        idDatabase[data]=[]
                        while lineNumber+1!=len(idDatabase[data]):
                            idDatabase[data].append(0)
                        idDatabase[data][lineNumber]+=(int(2 ** (self._maxSeqLen-seqNumber)))

                seqNumber+=1
            lineNumber+=1
        self._recordCandidates((item,) for item in idDatabase)
        for key,val in idDatabase.items():

            sup=self.countSup(val)
            while lineNumber+1!=len(idDatabase[key]):
                            idDatabase[key].append(0)
            if sup>=self._minSup:
                self._finalPatterns[str(key)+self._sep+"-2"]=sup
                self._idDatabase[str(key)]=val

    def _dfsPruning(self,items,sStep,iStep):
        """
        the main algorithm of spam. This can search sstep and istep items and find next patterns, its sstep, and its istep. And call this function again by using them. Recursion until there are no more items available for exploration.

        :Attributes:

        items : str
            The pattrens I got before
        sStep : list
            Items presumed to have "sstep" relationship with "items".(sstep is What appears later like a-b and a-c)
        iStep : list
            Items presumed to have "istep" relationship with "items"(istep is What appears in same time like ab and ac)

        """
        Snext=[]
        Inext=[]
        ns = self._sStep(self._idDatabase[items])
        for i in sStep:
            self._recordCandidate(items + self._sep + self._sepSeq + self._sep + str(i))
            nnext=[]
            for k in  range(len(self._idDatabase[items])):
                nandi=ns[k] & self._idDatabase[i][k]
                nnext.append(nandi)


            sup=self.countSup(nnext)
            if sup>=self._minSup:
                key=items+self._sep+self._sepSeq+self._sep+i
                self._finalPatterns[key+self._sep+self._sepSeq+self._sep+"-2"]=sup
                self._idDatabase[key]=nnext
                Snext.append(i)

        for i in Snext:
            key = items+self._sep+self._sepSeq+self._sep+i
            self._dfsPruning(key,Snext,[k for k in Snext if self._Database.index(i)<self._Database.index(k)])
        for i in iStep:
            self._recordCandidate(items + self._sep + str(i))
            nnext = []

            for k in range(len(self._idDatabase[items])):
                nandi = self._idDatabase[items][k] & self._idDatabase[i][k]
                nnext.append(nandi)
            sup=self.countSup(nnext)
            if sup>=self._minSup:
                key=items+self._sep+str(i)
                self._finalPatterns[key+self._sep+self._sepSeq+self._sep+"-2"]=sup
                self._idDatabase[key]=nnext
                Inext.append(i)
        for i in Inext:
            key = items +self._sep +str(i)
            self._dfsPruning(key,Snext,[k for k in Inext if self._Database.index(i)<self._Database.index(k)])

    DfsPruning = _deprecatedMethod('_dfsPruning', 'DfsPruning')

    def _sStep(self,s):
        """To convert bit to Sstep bit.The first time you get 1, you set it to 0 and subsequent ones to 1.(like 010101=>001111, 00001001=>00000111)

        Parameters
        ----------
        s : list
            To store each bit sequence.

        Returns
        -------
        object
            NextS:list to store the bit sequence converted by sstep.
        """
        nextS=[]
        for bins in s:
            binS=str(bin(bins))


            LenNum=2
            for i in range(len(binS)-2):
                if binS[LenNum] == "1":

                    binS = binS[:LenNum] + "0" + binS[LenNum + 1:]
                    while len(binS)-1!=LenNum:
                        LenNum += 1
                        binS = binS[:LenNum] + "1" + binS[LenNum + 1:]
                    break
                LenNum+=1
            nextS.append(int(binS, 0))


        return nextS

    Sstep = _deprecatedMethod('_sStep', 'Sstep')

    def countSup(self,n):
        """Count support.

        Parameters
        ----------
        n : list
            To store each bit sequence.

        Returns
        -------
        object
            Count: int support of this list.
        """
        count=0
        for i in n:
            if "1" in str(bin(i)):
                count+=1
        return count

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
        self._idDatabase = {}
        self.make2BitDatabase()
        self._Database = [i for i in self._idDatabase.keys()]
        for i in self._Database:
            x=[]
            for j in self._Database:
                if self._Database.index(i)<self._Database.index(j):
                    x.append(j)

            self._dfsPruning(i,self._Database,x)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using SPAM algorithm ")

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
            Maps each pattern (str, the items and ``sepSeq`` markers joined by ``sep``, ended by ``-2``) to the support of the pattern (int).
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
            _ap = SPAM(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        else:
            _ap = SPAM(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python SPAM.py inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
