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


class SPAM(CandidatePatternsMixin, _ab._sequentialPatterns):
    r"""Sequential pattern mining with the SPAM algorithm.

    SPAM (Sequential PAttern Mining) [1]_ discovers the complete set of sequential patterns of a sequence
    database by a depth-first search of the lexicographic sequence tree. Each pattern is represented by one
    bitmap per sequence, with one bit per itemset, and supports are counted by bitwise operations: the
    S-step transforms the bitmap of the prefix (every bit after the first set bit becomes 1) and ANDs it with
    the bitmap of the new item, and the I-step ANDs the two bitmaps directly.

    Parameters
    ----------
    iFile : str or os.PathLike
        Input sequence database: the name or URL of a file. In a text file every line is one sequence; its itemsets
        are separated by ``sepSeq`` (default ``'-1'``), and the items of an itemset by white space (spaces or tabs),
        e.g. ``a b -1 c -1 d`` for the sequence <(a b) c d>. Do not end a line with the SPMF end marker ``-2``,
        which would be read as an item. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx)
        is detected from its extension; any other extension is read as text. The data-frame branch of the reader
        does not build sequences correctly, so use a file.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of sequences, and a float in (0, 1) is a proportion of the
        number of sequences. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Passed to the reader of non-text formats; the items of an itemset in a text file are always split on white
        space.
    sepSeq : str, default='-1'
        Separator of the itemsets of a sequence in a line of a text file.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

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

    Only the items that are frequent and, for each node, only the S-step and I-step items that were frequent
    for its parent are tried, which is the pruning of [1]_. The patterns that the search generated before their exact count, including those that failed, are returned by :meth:`getCandidatePatterns`.

    The keys of :meth:`getPatterns` are str: the items and the ``sepSeq`` markers of the pattern joined by
    ``sep`` and ended by ``-2``, e.g. ``'a\tb\t-1\tc\t-1\t-2'`` for <(a b) c>.

    The program was written by Suzuki Shota under the supervision of Professor Rage Uday Kiran.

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
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _Database = []
    _idDatabase={}
    _maxSeqLen=0
    _sepSeq=""
    def _creatingItemSets(self):
        """
        Storing the complete sequences of the database/input file in a database variable
        """
        self._Database = []
        temp2 = None

        if isinstance(self._iFile, _ab._pd.DataFrame):
            temp = []
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                temp = self._iFile['Transactions'].tolist()
            if "tid" in i:
                temp2=self._iFile[''].tolist()
            addList= [temp[0]]
            for k in range(len(temp)-1):
                if temp2[k]==temp[k+1]:
                    addList.append(temp[k+1])
                else:
                    self._Database.append(addList)
                    addList= [temp[k + 1]]
            self._Database.append(addList)
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    temp.pop()
                    self._Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sepSeq)]
                            temp = [x for x in temp if x ]

                            seq = []
                            for i in temp:
                                #k = -2
                                if len(i)>1:
                                    seq.append(list(sorted(set(i.split()))))

                                else:
                                    seq.append(i)

                            self._Database.append(seq)

                except IOError:
                    print("File Not Found")
                    quit()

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

    def DfsPruning(self,items,sStep,iStep):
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
        ns = self.Sstep(self._idDatabase[items])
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
            self.DfsPruning(key,Snext,[k for k in Snext if self._Database.index(i)<self._Database.index(k)])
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
            self.DfsPruning(key,Snext,[k for k in Inext if self._Database.index(i)<self._Database.index(k)])

    def Sstep(self,s):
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
        self._minSup = self._convert(self._minSup)
        self.make2BitDatabase()
        self._Database = [i for i in self._idDatabase.keys()]
        for i in self._Database:
            x=[]
            for j in self._Database:
                if self._Database.index(i)<self._Database.index(j):
                    x.append(j)

            self.DfsPruning(i,self._Database,x)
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
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = SPAM(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = SPAM(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        _Patterns = _ap.getPatterns()
        print("Total number of Frequent Patterns:", len(_Patterns))
        _ap.save(_ab._sys.argv[2])
        _memUSS = _ap.getMemoryUSS()
        print("Total Memory in USS:", _memUSS)
        _memRSS = _ap.getMemoryRSS()
        print("Total Memory in RSS", _memRSS)
        _run = _ap.getRuntime()
        print("Total ExecutionTime in seconds:", _run)
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
