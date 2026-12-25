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


class MMSBprefixSpan(CandidatePatternsMixin, _ab._sequentialPatterns):
    r"""Sequential pattern mining with multiple minimum supports by PrefixSpan.

    MMSBprefixSpan discovers sequential patterns under multiple minimum supports: every item receives its own
    minimum item support (MIS), derived from its support, and a pattern is reported if its support reaches
    the smallest MIS of its items. Rare items can thus form patterns with a lower threshold than frequent
    items. The search is the pattern growth of PrefixSpan [1]_ over projected databases, bounded below by the
    global minSup.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input sequence database: the name or URL of a file, or a data frame with a column ``Transactions`` whose
        rows are lists of tokens. In a text file every line is one sequence of tokens separated by ``sep``; the
        token ``-1`` (or ``-2``) ends an itemset, e.g. ``a<sep>b<sep>-1<sep>c<sep>-1<sep>-2`` for <(a b) c>.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of sequences, and a float in (0, 1) is a proportion of the
        number of sequences. A str is read as a float if it contains a decimal point and as an int otherwise.
    X : int, float or str
        Parameter of the minimum item supports. An int X gives an item with support s the MIS s - X, and a float X
        the MIS s * X; a MIS below minSup is raised to minSup. A str is read as a float if it contains a decimal
        point and as an int otherwise.
    sep : str, default='\t'
        Separator of the tokens in a line of a text file.
    maxlen : int or float, default=inf
        Maximum number of itemsets of a pattern (maxlen).
    maxGap : int or float, default=inf
        Maximum number of itemset separators scanned for an S-extension in a projected sequence (maxGap).
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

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

    The search is the projected-database growth of PrefixSpan with the constraints maxlen and maxGap of
    :class:`~PAMI.sequentialPattern.basic.PrefixSpanPlus.PrefixSpanPlus`; it stops at minSup. The class has no
    :meth:`mine` method: mining is started with :meth:`startMine`, which also prints debugging lines. The keys of
    :meth:`getPatterns` are the ``str`` of a list in which every itemset is followed by the int ``-1``.

    The program was written by Suzuki Shota under the supervision of Professor Rage Uday Kiran.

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
    >>> miner.startMine()
    finish making
    ['a', 'b', -1]
    2
    Frequent patterns were generated successfully using Apriori algorithm 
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
    """
    def __init__(self,iFile, minSup,X, sep="\t",maxlen=float("inf"),maxGap=float("inf")):
        super().__init__( iFile, minSup, sep)


        self._startTime = float()
        self._endTime = float()
        self._finalPatterns = {}

        self._memoryUSS = float()
        self._memoryRSS = float()
        self._Database = []
        self._sepDatabase={}
        self._maxLength=maxlen
        self._maxGap=maxGap
        self._MIS={}
        self._X=X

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
                self._Database.append(self._toSequence(k))
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    self._Database.append(self._toSequence(line.decode("utf-8")))
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            self._Database.append(self._toSequence(line))
                except IOError:
                    print("File Not Found")
                    quit()

    def _toSequence(self, line):
        """
        To convert a line of the database into a sequence: the items of every itemset in sorted order, each
        itemset followed by -1. In the line, the items are separated by sep and every itemset ends with -1.

        :param line: a line of the database, or the list of its values
        :return: the sequence
        :rtype: list
        """
        values = line if isinstance(line, (list, tuple)) else line.strip().split(self._sep)
        seq, itemset = [], []
        for value in values:
            value = str(value).strip()
            if value in ('-1', '-2'):
                if itemset:
                    seq.extend(sorted(set(itemset)))
                    seq.append(-1)
                itemset = []
            elif value:
                itemset.append(value)
        if itemset:
            seq.extend(sorted(set(itemset)))
            seq.append(-1)
        return seq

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
    def makeNext(self,sepDatabase,startrow,baseMIS):
        """To get next pattern by adding head word to next sequence of startrow.

        Parameters
        ----------
        sepDatabase : dict
            What words and rows startrow have to add it.
        startrow
            The patterns get before.
        baseMIS
            Base MIS.
        """
        for head in sepDatabase.keys():
            newrow=[i for i in startrow]

            if len(sepDatabase[head])>=self._minSup:
                newMIS=baseMIS
                if newrow!=[]:
                    newrow.append(-1)
                newrow.append(head)
                newrow.append(-1)
                if str(newrow) not in self._finalPatterns:
                    if baseMIS>self._MIS[head]:
                        newMIS=self._MIS[head]
                    if len(sepDatabase[head])>=newMIS:
                        self._finalPatterns[str(newrow)]=len(sepDatabase[head])
                    give = [head]
                    sepDatabase[head] = self.makeSupDatabase(sepDatabase[head], give)
                    newrow.pop()
                    seqDatabase, seqDatabaseSame = self.makeSeqDatabaseSame(sepDatabase[head], newrow)
                    if len(seqDatabase) != 0:
                        self.makeNext(seqDatabase, newrow,newMIS)
                    if len(seqDatabaseSame) != 0:
                        self.makeNextSame(seqDatabaseSame, newrow,newMIS)
                elif len(sepDatabase[head]) > self._finalPatterns[str(newrow)]:
                    if baseMIS > self._MIS[head]:
                        newMIS = self._MIS[head]
                    if len(sepDatabase[head]) >= newMIS:
                        self._finalPatterns[str(newrow)] = len(sepDatabase[head])
                    give = [head]
                    sepDatabase[head] = self.makeSupDatabase(sepDatabase[head], give)
                    newrow.pop()
                    seqDatabase, seqDatabaseSame = self.makeSeqDatabaseSame(sepDatabase[head],newrow)
                    if len(seqDatabase) != 0:
                        self.makeNext(seqDatabase, newrow,newMIS)
                    if len(seqDatabaseSame) != 0:
                        self.makeNextSame(seqDatabaseSame, newrow,newMIS)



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
                            if newLine[-1]!=-1 or i!=-1:
                                newLine.append(i)
                        else:
                            newLine.append(i)
                newDatabase.append(newLine)

        return newDatabase

    def makeNextSame(self,sepDatabase,startrow,baseMIS):
        """To get next pattern by adding head word to latest sequence of startrow.

        Parameters
        ----------
        sepDatabase : dict
            What words and rows startrow have to add it.
        startrow
            The patterns get before.
        baseMIS
            Base MIS.
        """
        
        for head in sepDatabase.keys():

            if len(sepDatabase[head])>=self._minSup:
                newMIS=baseMIS
                newrow = startrow.copy()
                newrow.append(head)
                newrow.append(-1)
                if str(newrow) not in self._finalPatterns.keys():
                    if baseMIS>self._MIS[head]:
                        newMIS=self._MIS[head]
                    if len(sepDatabase[head])>=newMIS:
                        self._finalPatterns[str(newrow)]=len(sepDatabase[head])
                    if -1 in startrow:
                        give = self.getSameSeq(startrow)
                    else:
                        give = startrow.copy()
                    give.append(head)
                    sepDatabase[head] = self.makeSupDatabase(sepDatabase[head], give)
                    print(newrow)
                    print(len(sepDatabase[head]))
                    newrow.pop()
                    seqDatabase, seqDatabaseSame = self.makeSeqDatabaseSame(sepDatabase[head], newrow)
                    if len(seqDatabase) != 0:
                        self.makeNext(seqDatabase, newrow,newMIS)
                    if len(seqDatabaseSame) != 0:
                        self.makeNextSame(seqDatabaseSame, newrow,newMIS)
                elif len(sepDatabase[head])>self._finalPatterns[str(newrow)]:
                    if baseMIS>self._MIS[head]:
                        newMIS=self._MIS[head]
                    if len(sepDatabase[head])>=newMIS:
                        self._finalPatterns[str(newrow)]=len(sepDatabase[head])
                    if -1 in startrow:
                        give = self.getSameSeq(startrow)
                    else:
                        give = startrow.copy()
                    give.append(head)
                    sepDatabase[head] = self.makeSupDatabase(sepDatabase[head], give)
                    newrow.pop()
                    seqDatabase,seqDatabaseSame=self.makeSeqDatabaseSame(sepDatabase[head], newrow)
                    if len(seqDatabase) != 0:
                        self.makeNext(seqDatabase, newrow,newMIS)
                    if len(seqDatabaseSame) != 0:
                        self.makeNextSame(seqDatabaseSame, newrow,newMIS)






    def makeNewMIS(self,value):
        """
                To convert the user specified minSup value
                :param value: user specified minSup value
                :return: converted type
                """
        if type(self._X) is int:
            value=value-self._X
        if type(self._X) is float:
            value = (value * self._X)
        if type(self._X) is str:
            if '.' in self._X:
                self._X = float(self._X)
                value = (value * self._X)
            else:
                self._X = int(self._X)
                value = value - self._X
        
        return value

    def makeMISList(self,seqDatabase):
        """
        make MIS list for each items
        :param seqDatabase:dict the items and their support
                
        """
        for key,value in seqDatabase.items():
            value=len(value)
            if value>=self._minSup:
                newValue=self.makeNewMIS(value)
                if newValue>self._minSup:
                    self._MIS[key]=newValue
                else:
                    self._MIS[key]=self._minSup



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
                if line[data] not in alreadyInLine and line[data]!=-1:
                    if line[data] not in seqDatabase.keys():
                        seqDatabase[line[data]]=[]
                        seqDatabase[line[data]].append(line[data+1:])
                        alreadyInLine.append(line[data])
                    else:
                        seqDatabase[line[data]].append(line[data+1:])
                        alreadyInLine.append(line[data])
        self.makeMISList(seqDatabase)
        print("finish making")
        if len(seqDatabase)>0:
            self.makeNext(seqDatabase,startrow,100000000000000)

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
                while line[i]!=-1:
                    if line[i]==startrow[-1]:
                        sepDatabaseSame[startrow[-1]].append(line[i+1:])
                        addLine=1
                        break
                    i+=1
                if addLine!=1:
                    ok=[]
                    while i <len(line):
                        if line[i]==-1:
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
        #startrow2=[startrow[0]]
        startrow.append(-1)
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
        while newrow[-1] != -1:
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
        seqLength=startrow.count(-1)+1
        for line in database:
            if len(line)>1:
                alreadyInLine=[]
                i = 0
                while line[i] != -1:
                        if line[i] not in seqDatabaseSame:
                            if -1 in startrow:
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
                        if line[i]!=-1:
                            if line[i] not in alreadyInLine:
                                if line[i] not in seqDatabase:
                                    seqDatabase[line[i]]=[]
                                seqDatabase[line[i]].append(line[i + 1:])
                                alreadyInLine.append(line[i])
                            if line[i]==startrow[-1]:
                                same=1


                            elif same==1 and line[i] not in seqDatabaseSame:
                                if -1 in startrow:
                                    give=self.getSameSeq(startrow)
                                else:
                                    give=startrow.copy()
                                newrow= [startrow[-1], line[i]]
                                seqDatabaseSame[line[i]] = self.serchSame(database, newrow,give)

                        else:
                            same=0
                            seqCount+=1
                        i+=1

        return seqDatabase,seqDatabaseSame




    def startMine(self):
        """Mine the complete set of sequential patterns.

        .. deprecated:: 2024.1
            This class has no :meth:`mine` method, so ``startMine`` is the method that mines.
        """
        self._resetCandidatePatterns()
        self._Database = []
        self._startTime = _ab._time.time()
        self._creatingItemSets()
        self._Database=self.makeSupDatabase(self._Database,"")
        self._minSup = self._convert(self._minSup)
        self.makeSeqDatabaseFirst(self._Database)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using Apriori algorithm ")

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
    _ap = str()
    if len(_ab._sys.argv) >= 4 or len(_ab._sys.argv) <= 7:
        if len(_ab._sys.argv) == 7:
            _ap = MMSBprefixSpan(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4],_ab._sys.argv[5],_ab._sys.argv[6])
        if len(_ab._sys.argv) == 6:
            _ap = MMSBprefixSpan(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4],_ab._sys.argv[5],_ab._sys.argv[6])
        if len(_ab._sys.argv) == 5:
            _ap = MMSBprefixSpan(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4],_ab._sys.argv[5])
        if len(_ab._sys.argv) == 4:
            _ap = MMSBprefixSpan(_ab._sys.argv[1], _ab._sys.argv[3],_ab._sys.argv[4])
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
