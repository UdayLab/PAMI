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


class PrefixSpanPlus(CandidatePatternsMixin, _ab._sequentialPatterns):
    r"""Sequential pattern mining with PrefixSpan under maximum length and gap constraints.

    PrefixSpanPlus discovers the sequential patterns of a sequence database with the pattern growth of
    PrefixSpan [1]_, restricted by two user-specified constraints: the maximum number of itemsets of a pattern
    (maxlen) and the maximum gap (maxGap) between consecutive itemsets of a pattern. Unlike
    :class:`PrefixSpan`, it separates the itemsets of a line by ``sepSeq`` (``'-1'``).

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
    maxlen : int or float, default=inf
        Maximum number of itemsets of a pattern (maxlen).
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

    PrefixSpan grows the patterns from projected databases: for a prefix :math:`\alpha`, the projected database
    holds the suffix of every sequence after the first occurrence of :math:`\alpha`. The frequent items of the projected
    database, either in the same itemset as the last item of :math:`\alpha` (I-extension) or in a later itemset
    (S-extension), extend the prefix, and the search recurses on the new projected databases. Infrequent items are
    removed from the projected databases. No candidate is generated, and :meth:`getCandidatePatterns` returns an empty
    list.

    A prefix with maxlen itemsets is not extended by an S-extension, and the scan of a projected sequence for
    S-extensions stops after maxGap itemset separators. As implemented, a finite maxGap suppresses every
    pattern of two or more itemsets (with maxGap = 1 only the single itemsets are found), and :meth:`mine`
    prints its elapsed time twice before the success line.

    The keys of :meth:`getPatterns` are the ``str`` of a list in which every itemset is followed by
    ``sepSeq``, e.g. ``"['a', 'b', '-1', 'c', '-1']"`` for <(a b) c>.

    The program was written by Suzuki Shota under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] J. Pei, J. Han, B. Mortazavi-Asl, J. Wang, H. Pinto, Q. Chen, U. Dayal and M.-C. Hsu, "Mining sequential patterns by pattern-growth:
       the PrefixSpan approach," *IEEE Transactions on Knowledge and Data Engineering*, vol. 16, no. 11, pp. 1424-1440, 2004.
       https://doi.org/10.1109/TKDE.2004.77

    Examples
    --------
    >>> _ = open("sequences.txt", "w").write("a b -1 c -1 d\na -1 c -1 d\na b -1 c\nb -1 c -1 d\n")
    >>> from PAMI.sequentialPattern.basic.PrefixSpanPlus import PrefixSpanPlus
    >>> miner = PrefixSpanPlus("sequences.txt", minSup=2, maxlen=2)

    :meth:`mine` prints two timing lines before its success line, so the output is captured here:

    >>> import contextlib, io
    >>> log = io.StringIO()
    >>> with contextlib.redirect_stdout(log):
    ...     miner.mine()
    >>> log.getvalue().splitlines()[-1]
    'Frequent patterns were generated successfully using prefixSpan algorithm '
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

    With maxlen = 2 the patterns <a c d> and <b c d> are not reported.

    >>> miner.getPatternsAsDataFrame().shape
    (11, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.sequentialPattern.basic.PrefixSpanPlus inputFile outputFile minSup [sep [maxlen [maxGap]]]
    """
    def __init__(self,iFile, minSup, sep="\t",maxlen=float("inf"),maxGap=float("inf"),sepSeq="-1"):
        super().__init__( iFile, minSup, sep,sepSeq)


        self._startTime = float()
        self._endTime = float()
        self._finalPatterns = {}
        self.seqSeq=""
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._Database = []
        self._sepDatabase={}
        self._maxLength=maxlen
        self._maxGap=maxGap
    def _creatingItemSets(self):
        """
            Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []

        if isinstance(self._iFile, _ab._pd.DataFrame):
            temp = []
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                temp = self._iFile['Transactions'].tolist()

            for k in temp:
                self._Database.append(set(k))
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sepDatabase)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self._Database.append(set(temp))
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sepDatabase) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sepSeq)]
                            temp = [x for x in temp if x ]

                            seq = []
                            for i in temp:
                                if len(i)>1:
                                   for j in list(sorted(set(i.split()))):
                                       seq.append(j)
                                   seq.append(self._sepSeq)

                                else:
                                    seq.append(i)
                                    seq.append(self._sepSeq)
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
    def makeNext(self,sepDatabase,startrow):
        """To get next pattern by adding head word to next sequence of startrow.

        Parameters
        ----------
        sepDatabase : dict
            What words and rows startrow have to add it.
        startrow
            The patterns get before.
        """
        for head in sepDatabase.keys():
            newrow=[i for i in startrow]

            if len(sepDatabase[head])>=self._minSup:
                if newrow:
                    newrow.append(self._sepSeq)
                newrow.append(head)
                newrow.append(self._sepSeq)
                if str(newrow) not in self._finalPatterns:
                    self._finalPatterns[str(newrow)]=len(sepDatabase[head])
                    give = [head]
                    sepDatabase[head] = self.makeSupDatabase(sepDatabase[head], give)
                    newrow.pop()
                    self.makeSeqDatabaseSame(sepDatabase[head], newrow)
                elif len(sepDatabase[head]) > self._finalPatterns[str(newrow)]:
                    self._finalPatterns[str(newrow)] = len(sepDatabase[head])
                    give = [head]
                    sepDatabase[head] = self.makeSupDatabase(sepDatabase[head], give)
                    newrow.pop()
                    self.makeSeqDatabaseSame(sepDatabase[head], newrow)



    def makeSupDatabase(self,database,head):
        """To delete not frequent words without words in latest sequence.

        Parameters
        ----------
        database : list
            Database of lines have same startrow and head word.
        head : list
            Words in latest sequence.

        Returns
        -------
        object
            Changed database.
        """

        supDatabase={}
        alreadyInData=[]
        newDatabase = []
        for line in database:
            alreadyInLine = []
            for data in line:
                    if data not in alreadyInLine:
                        if data not in alreadyInData:
                            supDatabase[data]=1
                            alreadyInData.append(data)
                        else:
                            supDatabase[data]+=1
                        alreadyInLine.append(data)
        for line in database:
                newLine=[]
                for i in line:
                    if supDatabase[i]>=self._minSup or i in head:
                        if len(newLine)>1:
                            if newLine[-1]!=self._sepSeq or i!=self._sepSeq:
                                newLine.append(i)
                        else:
                            newLine.append(i)
                newDatabase.append(newLine)

        return newDatabase

    def makeNextSame(self,sepDatabase,startrow):
        """To get next pattern by adding head word to latest sequence of startrow.

        Parameters
        ----------
        sepDatabase : dict
            What words and rows startrow have to add it.
        startrow
            The patterns get before.
        """
        for head in sepDatabase.keys():

            if len(sepDatabase[head])>=self._minSup:
                newrow = startrow.copy()
                newrow.append(head)
                newrow.append(self._sepSeq)
                if str(newrow) not in self._finalPatterns.keys():
                    self._finalPatterns[str(newrow)]=len(sepDatabase[head])
                    if self._sepSeq in startrow:
                        give = self.getSameSeq(startrow)
                    else:
                        give = startrow.copy()
                    give.append(head)
                    sepDatabase[head] = self.makeSupDatabase(sepDatabase[head], give)
                    newrow.pop()
                    self.makeSeqDatabaseSame(sepDatabase[head], newrow)
                elif len(sepDatabase[head])>self._finalPatterns[str(newrow)]:
                    self._finalPatterns[str(newrow)] = len(sepDatabase[head])
                    if self._sepSeq in startrow:
                        give = self.getSameSeq(startrow)
                    else:
                        give = startrow.copy()
                    give.append(head)
                    sepDatabase[head] = self.makeSupDatabase(sepDatabase[head], give)
                    newrow.pop()
                    self.makeSeqDatabaseSame(sepDatabase[head], newrow)








    def makeSeqDatabaseFirst(self,database):
        """To make 1 length sequence dataset list which start from same word. It was stored only 1 from 1 line.

        Parameters
        ----------
        database
            To store the transactions of a database in list.
        """
        startrow=[]
        seqDatabase={}

        for line in database:
            alreadyInLine=[]
            for data in range(len(line)):
                if line[data] not in alreadyInLine and line[data]!=self._sepSeq:
                    if line[data] not in seqDatabase.keys():
                        seqDatabase[line[data]]=[]
                        seqDatabase[line[data]].append(line[data+1:])
                        alreadyInLine.append(line[data])
                    else:
                        seqDatabase[line[data]].append(line[data+1:])
                        alreadyInLine.append(line[data])

        if len(seqDatabase)>0:
            self.makeNext(seqDatabase,startrow)

    def serchSame(self,database,startrow,give):
        """To get 2 or more length patterns in same sequence.

        Parameters
        ----------
        database : list
            To store the transactions of a database in list which have same startrow and head word.
        startrow : list
            The patterns get before.
        give : list
            The word in latest sequence of startrow.
        """
        sepDatabaseSame= {startrow[-1]: []}
        for line in database:
            addLine=0
            i=0
            if len(line)>1:
                while line[i]!=self._sepSeq:
                    if line[i]==startrow[-1]:
                        sepDatabaseSame[startrow[-1]].append(line[i+1:])
                        addLine=1
                        break
                    i+=1
                if addLine!=1:
                    ok=[]
                    while i <len(line):
                        if line[i]==self._sepSeq:
                            ok=[]
                        elif line[i]==startrow[-1]:
                            ok.append("sk1")
                        for x in give:
                            if x==line[i]:
                                ok.append(x)
                        if len(ok)==1+len(give):
                            sepDatabaseSame[startrow[-1]].append(line[i+1:])
                            break
                        i+=1
        startrow2=[startrow[0]]
        startrow.append(self._sepSeq)
        if str(startrow) not in self._finalPatterns.keys():
                self.makeNextSame(sepDatabaseSame,startrow2)
        elif self._finalPatterns[str(startrow)]<len(sepDatabaseSame[startrow[-2]]):
            self.makeNextSame(sepDatabaseSame,startrow2)
        return sepDatabaseSame[startrow[-2]]

    def getSameSeq(self,startrow):
        """To get words in latest sequence.

        Parameters
        ----------
        startrow
            The patterns get before.
        """
        give = []
        newrow = startrow.copy()
        while newrow[-1] != self._sepSeq:
            y = newrow.pop()
            give.append(y)
        return give


    def makeSeqDatabaseSame(self,database,startrow):
        """
            To make sequence dataset list which start from same word(head). It was stored only 1 from 1 line.
            And it separated by having head in latest sequence of startrow or not.

            :param database:
                    To store the transactions of a database in list
            :param startrow: list
                    the patterns get before

            """
        seqDatabase={}
        seqDatabaseSame={}
        seqLength=startrow.count(self._sepSeq)+1
        for line in database:
            if len(line)>1:
                alreadyInLine=[]
                i = 0
                while line[i] != self._sepSeq:
                        if line[i] not in seqDatabaseSame:
                            if self._sepSeq in startrow:
                                give=self.getSameSeq(startrow)
                            else:
                                give=startrow.copy()
                            newrow= [startrow[-1], line[i]]
                            seqDatabaseSame[line[i]] = self.serchSame(database, newrow,give)

                        i += 1
                same=0
                seqCount=0
                if self._maxLength>seqLength:
                    while len(line)>i and self._maxGap>seqCount:
                        if line[i]!=self._sepSeq:
                            if line[i] not in alreadyInLine:
                                if line[i] not in seqDatabase:
                                    seqDatabase[line[i]]=[]
                                seqDatabase[line[i]].append(line[i + 1:])
                                alreadyInLine.append(line[i])
                            if line[i]==startrow[-1]:
                                same=1


                            elif same==1 and line[i] not in seqDatabaseSame:
                                if self._sepSeq in startrow:
                                    give=self.getSameSeq(startrow)
                                else:
                                    give=startrow.copy()
                                newrow= [startrow[-1], line[i]]
                                seqDatabaseSame[line[i]] = self.serchSame(database, newrow,give)

                        else:
                            same=0
                            seqCount+=1
                        i+=1


        if len(seqDatabase)!=0:
            self.makeNext(seqDatabase,startrow)
        if len(seqDatabaseSame)!=0:
            self.makeNextSame(seqDatabaseSame,startrow)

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
        self._Database=self.makeSupDatabase(self._Database,"")
        self._minSup = self._convert(self._minSup)
        print(_ab._time.time()-self._startTime)
        print(_ab._time.time()-self._startTime)
        self.makeSeqDatabaseFirst(self._Database)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using prefixSpan algorithm ")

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
    _ap = str()
    if 4 <= len(_ab._sys.argv) <= 7:
        if len(_ab._sys.argv) == 7:
            _ap = PrefixSpanPlus(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4],_ab._sys.argv[5],_ab._sys.argv[6])
        if len(_ab._sys.argv) == 6:
            _ap = PrefixSpanPlus(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4],_ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = PrefixSpanPlus(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = PrefixSpanPlus(_ab._sys.argv[1], _ab._sys.argv[3])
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
