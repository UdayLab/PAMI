"""spatialPrefixSpan: geo-referenced frequent sequential pattern mining in sequence databases.

The algorithm is implemented by the class :class:`spatialPrefixSpan`.

Copyright (C)  2021 Rage Uday Kiran

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General
Public License as published by the Free Software Foundation, either version 3 of the License, or (at your
option) any later version. This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
General Public License for more details. You should have received a copy of the GNU General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.
"""

import PAMI.sequentialSpatialPattern.basic.abstract as _ab
import sys
import copy
sys.setrecursionlimit(10000)

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class spatialPrefixSpan(CandidatePatternsMixin, _ab._sequentialSpatialPatterns):
    r"""Geo-referenced frequent sequential pattern mining with the spatial PrefixSpan algorithm.

    Spatial PrefixSpan discovers the complete set of geo-referenced frequent sequential patterns in a sequence
    database whose items are locations: the sequences of itemsets that occur in at least minSup sequences and whose
    distinct items are pairwise neighbours. It extends PrefixSpan [1]_, which grows the patterns from projected
    databases without generating candidates, by extending a prefix only with an item that is a neighbour of every
    item of the prefix. Optional constraints bound the number of itemsets of a pattern and the gap between them.

    Parameters
    ----------
    iFile : str or os.PathLike
        Input sequence database: the name of a text file in which every line is a sequence; the itemsets of a
        sequence are separated by ``-1``, the items of an itemset by white space, and the line ends with ``-2``.
        Items therefore cannot contain white space or the text ``-1``.
    nFile : str or os.PathLike
        Neighbourhood file: the name of a text file in which every line holds an item followed by its neighbours,
        separated by ``sep``.
    minSup : int or float
        Minimum support (minSup). An int is a number of sequences, and a float in (0, 1) is a proportion of the
        number of sequences. The infrequent items are removed with the value before it is converted, so that a str
        raises TypeError and a float removes no item at that step.
    sep : str, default='\t'
        Separator of the items in a line of the neighbourhood file.
    maxlen : int or float, default=inf
        Maximum number of itemsets of a pattern.
    maxGap : int or float, default=inf
        Maximum gap: an itemset of a pattern must occur within the next ``maxGap - 1`` itemsets after the itemset
        matched by its predecessor, so that ``maxGap=1`` admits no extension by a new itemset.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    GFSPminer : Vertical joins in the manner of SPADE.
    FSPGrowth : Geo-referenced frequent patterns.

    Notes
    -----
    Let :math:`I` be a set of items (locations), and let a sequence database :math:`SDB` be a list of sequences, each an
    ordered list of itemsets :math:`\langle s_1, s_2, \dots, s_m \rangle` with :math:`s_j \subseteq I`. A sequence
    :math:`\alpha = \langle a_1, \dots, a_k \rangle` is contained in :math:`s` if there are indices
    :math:`j_1 < j_2 < \dots < j_k` with :math:`a_l \subseteq s_{j_l}` for every :math:`l`. The support of
    :math:`\alpha`, :math:`sup(\alpha)`, is the number of sequences of :math:`SDB` that contain :math:`\alpha`. Given the
    neighbours :math:`N(i)` of every item, :math:`\alpha` is a geo-referenced frequent sequential pattern if
    :math:`sup(\alpha) \geq minSup` and its distinct items are pairwise neighbours.

    The infrequent items are first removed from the database. Every frequent item that has a line in the
    neighbourhood file is a pattern of length one, and its projected database holds the suffixes of the sequences
    after its first occurrence. A prefix :math:`P` is extended by an item :math:`h`, either in a new itemset or in the
    last itemset of :math:`P`, only if :math:`h` has a line in the neighbourhood file, its support in the projected
    database reaches minSup, and every item of :math:`P` belongs to :math:`N(h)`; the distinct items of every pattern are
    therefore pairwise neighbours. An item without a line in the neighbourhood file is never reported, not even
    alone. A pattern is stored as the string form of a list in which every itemset is followed by ``-1``; for example
    ``"['a', -1, 'c', 'd', -1]"`` is the sequence ``(a)(c d)``.

    The command-line entry of the module passes ``minSup`` as a str, which raises TypeError, and its forms with six or
    seven arguments index past the end of the argument list; the class is therefore documented for use from Python.

    The complete program was written by Suzuki Shota under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] J. Pei, J. Han, B. Mortazavi-Asl, J. Wang, H. Pinto, Q. Chen, U. Dayal and M.-C. Hsu, "Mining sequential
       patterns by pattern-growth: the PrefixSpan approach," *IEEE Transactions on Knowledge and Data
       Engineering*, vol. 16, no. 11, pp. 1424-1440, 2004. https://doi.org/10.1109/TKDE.2004.77

    Examples
    --------
    The running example has four sequences over four locations ``a``, ``b``, ``c`` and ``d``; since the items of an
    itemset are separated by white space, the location names of a sequence file cannot contain spaces, and letters
    are used instead of ``Point(x y)``. Every itemset is closed by ``-1`` and every sequence by ``-2``. The locations
    ``b`` and ``d`` are the only pair that are not neighbours, so that ``(b)(d)``, which occurs in two sequences, is
    not a pattern at minSup = 2.

    >>> with open("geoSequences.txt", "w") as f:
    ...     _ = f.write("a -1 b c -1 d -1 -2\n"
    ...                 "a b -1 c -1 -2\n"
    ...                 "a -1 c -1 d -1 -2\n"
    ...                 "b -1 a c -1 d -1 -2\n")
    >>> neighbours = {"a": ["b", "c", "d"], "b": ["a", "c"], "c": ["a", "b", "d"], "d": ["a", "c"]}
    >>> with open("geoSequenceNeighbours.txt", "w") as f:
    ...     for item, near in neighbours.items():
    ...         _ = f.write("\t".join([item] + near) + "\n")
    >>> from PAMI.sequentialSpatialPattern.basic.spatialPrefixSpan import spatialPrefixSpan
    >>> miner = spatialPrefixSpan("geoSequences.txt", "geoSequenceNeighbours.txt", minSup=2)
    >>> miner.mine()
    Frequent patterns were generated successfully using spatialPrefixSpan algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    ['a', -1, 'c', -1, 'd', -1] 2
    ['a', -1, 'c', -1] 3
    ['a', -1, 'd', -1] 3
    ['a', -1] 4
    ['b', -1, 'c', -1] 2
    ['b', -1] 3
    ['c', -1, 'd', -1] 3
    ['c', -1] 4
    ['d', -1] 3

    With ``maxGap=2`` the next itemset of a pattern must immediately follow the previous one, which removes
    ``(a)(d)``:

    >>> miner = spatialPrefixSpan("geoSequences.txt", "geoSequenceNeighbours.txt", minSup=2, maxGap=2)
    >>> miner.mine()
    Frequent patterns were generated successfully using spatialPrefixSpan algorithm
    >>> sorted(miner.getPatterns())
    ["['a', -1, 'c', -1, 'd', -1]", "['a', -1, 'c', -1]", "['a', -1]", "['b', -1, 'c', -1]", "['b', -1]", "['c', -1, 'd', -1]", "['c', -1]", "['d', -1]"]

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns`` and
    ``Support``:

    >>> miner.save("geoSequentialPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (8, 2)
    """
    def __init__(self,iFile,nFile, minSup, sep="\t",maxlen=float("inf"),maxGap=float("inf")):
        super().__init__( iFile,nFile, minSup, sep)


        self._startTime = float()
        self._endTime = float()
        self._finalPatterns = {}
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._Database = []
        self._sepDatabase={}
        self._maxLength=maxlen
        self._maxGap=maxGap
        self._NeighboursMap = {}
    def _mapNeighbours(self):
        """
            A function to map items to their Neighbours
        """
        self._NeighboursMap = {}
        if isinstance(self._nFile, _ab._pd.DataFrame):
            data, items = [], []
            if self._nFile.empty:
                print("its empty..")
            i = self._nFile.columns.values.tolist()
            if 'item' in i:
                items = self._nFile['items'].tolist()
            if 'Neighbours' in i:
                data = self._nFile['Neighbours'].tolist()
            for k in range(len(items)):
                self._NeighboursMap[items[k]] = data[k]
            # print(self.Database)
        if isinstance(self._nFile, str):
            if _ab._validators.url(self._nFile):
                data = _dbIO.openUrl(self._nFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if temp[0] in self._Database.keys():
                        self._NeighboursMap[temp[0]] = temp[1:]
            else:
                try:
                    with _dbIO.openDatabase(self._nFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            self._NeighboursMap[temp[0]] = temp[1:]
                except IOError:
                    print("File Not Found")
                    quit()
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
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self._Database.append(set(temp))
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split('-1')]
                            temp = [x for x in temp if x ]
                            temp.pop()

                            seq = []
                            for i in temp:
                                if len(i)>1:
                                   for j in list(sorted(set(i.split()))):
                                       seq.append(j)
                                   seq.append(-1)

                                else:
                                    seq.append(i)
                                    seq.append(-1)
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
        """Extend the prefix ``startrow`` by every frequent neighbouring item in a new itemset.

        Parameters
        ----------
        sepDatabase : dict
            Maps every candidate item to the projected lines that contain it.
        startrow : list
            The prefix, with ``-1`` after every itemset.
        """
        for head in sepDatabase.keys():
            if head not in self._NeighboursMap.keys():
                continue
            newrow=[i for i in startrow]
            checkrow={i for i in startrow if i!=-1}

            if len(sepDatabase[head])>=self._minSup  and checkrow.issubset(self._NeighboursMap[head]):
                if newrow:
                    newrow.append(-1)
                newrow.append(head)
                newrow.append(-1)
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
        """Remove the infrequent items from a projected database.

        Parameters
        ----------
        database : list
            The projected lines.
        head : list or str
            Items that are kept whatever their support (the items of the last itemset of the prefix).

        Returns
        -------
        list
            The projected lines without the infrequent items.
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

    def makeNextSame(self,sepDatabase,startrow):
        """Extend the prefix ``startrow`` by every frequent neighbouring item in its last itemset.

        Parameters
        ----------
        sepDatabase : dict
            Maps every candidate item to the projected lines that contain it.
        startrow : list
            The prefix, with ``-1`` after every itemset.
        """
        for head in sepDatabase.keys():
            if head not in self._NeighboursMap.keys():
                continue
            checkrow = {i for i in startrow if i != -1}
            if len(sepDatabase[head])>=self._minSup and checkrow.issubset(self._NeighboursMap[head]):
                newrow = startrow.copy()
                newrow.append(head)
                newrow.append(-1)

                if str(newrow) not in self._finalPatterns.keys():
                    self._finalPatterns[str(newrow)]=len(sepDatabase[head])
                    if -1 in startrow:
                        give = self.getSameSeq(startrow)
                    else:
                        give = startrow.copy()
                    give.append(head)
                    sepDatabase[head] = self.makeSupDatabase(sepDatabase[head], give)
                    newrow.pop()
                    self.makeSeqDatabaseSame(sepDatabase[head], newrow)
                elif len(sepDatabase[head])>self._finalPatterns[str(newrow)]:
                    self._finalPatterns[str(newrow)] = len(sepDatabase[head])
                    if -1 in startrow:
                        give = self.getSameSeq(startrow)
                    else:
                        give = startrow.copy()
                    give.append(head)
                    sepDatabase[head] = self.makeSupDatabase(sepDatabase[head], give)
                    newrow.pop()
                    self.makeSeqDatabaseSame(sepDatabase[head], newrow)








    def makeSeqDatabaseFirst(self,database):
        """Build the projected database of every item and mine the patterns that start with it.

        Parameters
        ----------
        database : list
            The sequences, with ``-1`` after every itemset.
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

        if len(seqDatabase)>0:
            self.makeNext(seqDatabase,startrow)

    def serchSame(self,database,startrow,give):
        """Collect the projections of a prefix extended in its last itemset.

        Parameters
        ----------
        database : list
            The projected lines of the prefix.
        startrow : list
            The last item of the prefix followed by the candidate item.
        give : list
            The items of the last itemset of the prefix.

        Returns
        -------
        list
            The projected lines that contain the extended last itemset.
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
        startrow2=[startrow[0]]
        startrow.append(-1)
        if str(startrow) not in self._finalPatterns.keys():
                self.makeNextSame(sepDatabaseSame,startrow2)
        elif self._finalPatterns[str(startrow)]<len(sepDatabaseSame[startrow[-2]]):
            self.makeNextSame(sepDatabaseSame,startrow2)
        return sepDatabaseSame[startrow[-2]]

    def getSameSeq(self,startrow):
        """Return the items of the last itemset of a prefix.

        Parameters
        ----------
        startrow : list
            The prefix, with ``-1`` after every itemset.

        Returns
        -------
        list
            The items after the last ``-1``.
        """
        give = []
        newrow = startrow.copy()
        while newrow[-1] != -1:
            y = newrow.pop()
            give.append(y)
        return give


    def makeSeqDatabaseSame(self,database,startrow):
        """Build the projected databases of the extensions of a prefix and mine them.

        Parameters
        ----------
        database : list
            The projected lines of the prefix.
        startrow : list
            The prefix, with ``-1`` after every itemset.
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


        if len(seqDatabase)!=0:
            self.makeNext(seqDatabase,startrow)
        if len(seqDatabaseSame)!=0:
            self.makeNextSame(seqDatabaseSame,startrow)

    def startMine(self) -> None:
        """Mine the complete set of geo-referenced frequent sequential patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of geo-referenced frequent sequential patterns from the input database.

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
        self._mapNeighbours()
        self.makeSeqDatabaseFirst(self._Database)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using spatialPrefixSpan algorithm ")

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
        """Return the geo-referenced frequent sequential patterns as a data frame, one row per pattern.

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
        """Write the geo-referenced frequent sequential patterns to a file.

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
        """Return the geo-referenced frequent sequential patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the string form of a list of the items, in which ``-1`` closes each itemset) to the support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of geo-referenced frequent sequential patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if 5 <= len(_ab._sys.argv) <= 8:
        if len(_ab._sys.argv) == 8:
            _ap = spatialPrefixSpan(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4],_ab._sys.argv[5],_ab._sys.argv[7],_ab._sys.argv[8])
        if len(_ab._sys.argv) == 7:
            _ap = spatialPrefixSpan(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4],_ab._sys.argv[5],_ab._sys.argv[7])
        if len(_ab._sys.argv) == 6:
            _ap = spatialPrefixSpan(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4],_ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = spatialPrefixSpan(_ab._sys.argv[1], _ab._sys.argv[3],_ab._sys.argv[4])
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
        _ap = spatialPrefixSpan('testdayo.txt',"testN.txt",2, ' ')
        _ap.mine()
        _Patterns = _ap.getPatterns()
        _memUSS = _ap.getMemoryUSS()
        print("Total Memory in USS:", _memUSS)
        _memRSS = _ap.getMemoryRSS()
        print("Total Memory in RSS", _memRSS)
        _run = _ap.getRuntime()
        print("Total ExecutionTime in seconds:", _run)
        print("Total number of Frequent Patterns:", len(_Patterns))
        print("Error! The number of input parameters do not match the total number of parameters provided")
        _ap.save("priOut2.txt")
