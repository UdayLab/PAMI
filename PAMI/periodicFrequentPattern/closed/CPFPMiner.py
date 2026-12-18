#  CPFPMiner algorithm is used to discover the closed periodic frequent patterns in temporal databases.
#  It uses depth-first search.
#
# **Importing this algorithm into a python program**
# --------------------------------------------------------
#
#
#             from PAMI.periodicFrequentPattern.closed import CPFPMiner as alg
#
#             obj = alg.CPFPMiner("../basic/sampleTDB.txt", "2", "6")
#
#             obj.mine()
#
#             periodicFrequentPatterns = obj.getPatterns()
#
#             print("Total number of Frequent Patterns:", len(periodicFrequentPatterns))
#
#             obj.save("patterns")
#
#             Df = obj.getPatternsAsDataFrame()
#
#             memUSS = obj.getMemoryUSS()
#
#             print("Total Memory in USS:", memUSS)
#
#             memRSS = obj.getMemoryRSS()
#
#             print("Total Memory in RSS", memRSS)
#
#             run = obj.getRuntime()
#
#             print("Total ExecutionTime in seconds:", run)
#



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

from PAMI.periodicFrequentPattern.basic import abstract as _ab
import pandas as pd
from deprecated import deprecated

from PAMI.periodicFrequentPattern.closed import abstract as _ab

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class CPFPMiner(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    """
    About this algorithm
    ====================

    :Description:   CPFPMiner algorithm is used to discover the closed periodic frequent patterns in temporal databases.
                    It uses depth-first search.

    :Reference:   P. Likhitha et al., "Discovering Closed Periodic-Frequent Patterns in Very Large Temporal Databases"
                  2020 IEEE International Conference on Big Data (Big Data), 2020, https://ieeexplore.ieee.org/document/9378215

    :param  iFile: str :
                   Name of the Input file to mine complete set of periodic frequent pattern's
    :param  oFile: str :
                   Name of the output file to store complete set of periodic frequent pattern's
    :param  minSup: float:
                   Controls the minimum number of transactions in which every item must appear in a database.
    :param  maxPer: float:
                   Controls the maximum number of transactions in which any two items within a pattern can reappear.

    :param  sep: str :
                   This variable is used to distinguish items from one another in a transaction. The default seperator is tab space. However, the users can override their default separator.

    :Attributes:

        iFile : str
            Input file name or path of the input file
        oFile : str
            Name of the output file or path of the input file
        minSup: int or float or str
            The user can specify minSup either in count or proportion of database size.
            If the program detects the data type of minSup is integer, then it treats minSup is expressed in count.
            Otherwise, it will be treated as float.
            Example: minSup=10 will be treated as integer, while minSup=10.0 will be treated as float
        maxPer: int or float or str
            The user can specify maxPer either in count or proportion of database size.
            If the program detects the data type of maxPer is integer, then it treats maxPer is expressed in count.
            Otherwise, it will be treated as float.
            Example: maxPer=10 will be treated as integer, while maxPer=10.0 will be treated as float
        sep : str
            This variable is used to distinguish items from one another in a transaction. The default seperator is tab space or \t.
            However, the users can override their default separator.
        startTime:float
            To record the start time of the mining process
        endTime:float
            To record the completion time of the mining process
        finalPatterns: dict
            Storing the complete set of patterns in a dictionary variable
        memoryUSS : float
            To store the total amount of USS memory consumed by the program
        memoryRSS : float
            To store the total amount of RSS memory consumed by the program

    :Methods:

        mine()
            Mining process will start from here
        getPatterns()
            Complete set of patterns will be retrieved with this function
        save(oFile)
            Complete set of frequent patterns will be loaded in to an output file
        getPatternsAsDataFrame()
            Complete set of frequent patterns will be loaded in to a dataframe
        getMemoryUSS()
            Total amount of USS memory consumed by the mining process will be retrieved from this function
        getMemoryRSS()
            Total amount of RSS memory consumed by the mining process will be retrieved from this function
        getRuntime()
            Total amount of runtime taken by the mining process will be retrieved from this function


    Execution methods
    =================


    **Terminal command**


    .. code-block:: console

       Format:

       (.venv) $  python3 CPFPMiner.py <inputFile> <outputFile> <minSup> <maxPer>

       Example:

       (.venv) $ python3 CPFPMiner.py sampleTDB.txt patterns.txt 0.3 0.4

     .. note:: minSup will be considered in percentage of database transactions
        
        
    **Calling from a python program**

    .. code-block:: python

                    from PAMI.periodicFrequentPattern.closed import CPFPMiner as alg
        
                    obj = alg.CPFPMiner("../basic/sampleTDB.txt", "2", "6")
        
                    obj.mine()
        
                    periodicFrequentPatterns = obj.getPatterns()
        
                    print("Total number of Frequent Patterns:", len(periodicFrequentPatterns))
        
                    obj.save("patterns")
        
                    Df = obj.getPatternsAsDataFrame()
        
                    memUSS = obj.getMemoryUSS()
        
                    print("Total Memory in USS:", memUSS)
        
                    memRSS = obj.getMemoryRSS()
        
                    print("Total Memory in RSS", memRSS)
        
                    run = obj.getRuntime()
        
                    print("Total ExecutionTime in seconds:", run)
        
    **Credits:**
    ------------------
    The complete program was written by  P.Likhitha under the supervision of Professor Rage Uday Kiran.
    """

    _minSup = float()
    _maxPer = float()
    _startTime = float()
    _endTime = float()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _transaction = []
    _hashing = {}
    _mapSupport = {}
    _itemSetCount = 0
    _maxItemId = 0
    _tableSize = 10000
    _tidList = {}
    _lno = 0

    def __init__(self, iFile, minSup, maxPer, sep='\t'):
        super().__init__(iFile, minSup, maxPer, sep)
        self._finalPatterns = {}
        self._minSupInput, self._maxPerInput = minSup, maxPer
    
    def _convert(self, value):
        """
        To convert the given user specified value: an int is a count, a float a fraction of the number of transactions

        :param value: user specified value
        :return: converted value
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (self._dbSize * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (self._dbSize * value)
            else:
                value = int(value)
        return value

    def _scanDatabase(self):
        """
        To scan the database and extract the 1-length periodic-frequent items.

        Every row is one transaction: the tid-set of an item holds the indexes of the rows containing it, so rows
        sharing a timestamp stay distinct transactions, support counts rows and a repeated timestamp gives a period
        of 0. The periodicity ends at the last timestamp of the database.

        :return: the 1-length periodic-frequent items in increasing order of support
        """
        Database = []
        if isinstance(self._iFile, (str, _ab._pd.DataFrame)):
            if isinstance(self._iFile, str) and _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if temp:
                        Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                Database.append(temp)
                except IOError:
                    print("File Not Found")
                    quit()
        self._tidList = {}
        self._mapSupport = {}
        self._stamps = [int(line[0]) for line in Database]
        self._dbSize = len(Database)
        self._lno = max(self._stamps, default=0)
        for row, line in enumerate(Database):
            for item in line[1:]:
                self._tidList.setdefault(item, set()).add(row)
        self._minSup = self._convert(self._minSupInput)
        self._maxPer = self._convert(self._maxPerInput)
        self._recordCandidates((item,) for item in self._tidList)
        for item, tids in self._tidList.items():
            val = self._getPeriodAndSupport(tids)
            if val[0] >= self._minSup and val[1] <= self._maxPer:
                self._mapSupport[item] = val
        self._tidList = {k: v for k, v in self._tidList.items() if k in self._mapSupport}
        return sorted(self._tidList, key=lambda x: (len(self._tidList[x]), x))

    def _getPeriodAndSupport(self, tidSet):
        """
        Calculates the support and periodicity of a tid-set (row indexes)

        :param tidSet: row indexes of the transactions containing the itemSet
        :return: [support, periodicity], or [0, 0] as soon as a period exceeds maxPer
        """
        timeStamps = sorted(self._stamps[r] for r in tidSet)
        cur = 0
        per = 0
        for ts in timeStamps:
            per = max(per, ts - cur)
            if per > self._maxPer:
                return [0, 0]
            cur = ts
        per = max(per, self._lno - cur)
        if per > self._maxPer:
            return [0, 0]
        return [len(timeStamps), per]

    def _isPeriodicFrequent(self, tidSet):
        """
        Support and periodicity are anti-monotone, so an itemset that fails either bound prunes all its supersets.

        :param tidSet: row indexes of the transactions containing the itemSet
        :return: [support, periodicity] if the itemSet is periodic-frequent, else None
        """
        if len(tidSet) < self._minSup:
            return None
        val = self._getPeriodAndSupport(tidSet)
        if val[0] < self._minSup or val[0] == 0:
            return None
        return val

    def _save(self, itemSet, tidSet, val):
        """
        Saves a periodic-frequent itemSet unless an itemSet with the same tid-set (its closure or a superset of it
        on the way to the closure) has already been saved. Itemsets with equal tid-sets are merged, so each saved
        entry is the closure of its tid-set.

        :param itemSet: the generated periodic-frequent itemSet
        :param tidSet: its row indexes
        :param val: its [support, periodicity]
        """
        key = (len(tidSet), sum(tidSet))
        entries = self._hashing.setdefault(key, [])
        for entry in entries:
            if entry[0] == tidSet:
                entry[1].update(itemSet)
                return
        entries.append((tidSet, set(itemSet), val))

    def _processEquivalenceClass(self, itemSets, tidSets):
        """
        CHARM search over one equivalence class. itemSets[i] is the full itemSet (prefix included) of member i and
        tidSets[i] its tid-set; members are in increasing order of support. For members X and Y with tid-sets t(X)
        and t(Y): t(X) == t(Y) merges Y into X and removes Y; t(X) < t(Y) adds Y to X (every transaction of X
        contains Y); t(X) > t(Y) removes Y and moves X | Y to the new class of X; otherwise X | Y goes to the new
        class of X. Each member is saved after its new class has been searched.

        :param itemSets: list of itemSets (lists of items)
        :param tidSets: list of tid-sets (sets of row indexes)
        """
        n = len(itemSets)
        for i in range(n):
            if itemSets[i] is None:
                continue
            itemSetX = list(itemSets[i])
            tidSetX = tidSets[i]
            classItemSets = []
            classTidSets = []
            for j in range(i + 1, n):
                if itemSets[j] is None:
                    continue
                itemSetJ = itemSets[j]
                tidSetJ = tidSets[j]
                self._recordCandidate(tuple(itemSetX) + tuple(x for x in itemSetJ if x not in itemSetX))
                y = tidSetX & tidSetJ
                if self._isPeriodicFrequent(y) is None:
                    continue
                if len(y) == len(tidSetX) and len(y) == len(tidSetJ):
                    itemSets[j] = None
                    newItems = [x for x in itemSetJ if x not in itemSetX]
                    itemSetX += newItems
                    for member in classItemSets:
                        member += [x for x in newItems if x not in member]
                elif len(y) == len(tidSetX):
                    newItems = [x for x in itemSetJ if x not in itemSetX]
                    itemSetX += newItems
                    for member in classItemSets:
                        member += [x for x in newItems if x not in member]
                elif len(y) == len(tidSetJ):
                    itemSets[j] = None
                    classItemSets.append(itemSetX + [x for x in itemSetJ if x not in itemSetX])
                    classTidSets.append(y)
                else:
                    classItemSets.append(itemSetX + [x for x in itemSetJ if x not in itemSetX])
                    classTidSets.append(y)
            if classItemSets:
                self._processEquivalenceClass(classItemSets, classTidSets)
            self._save(itemSetX, tidSetX, self._getPeriodAndSupport(tidSetX))

    def mine(self):
        """
        Mining process will start from here
        """
        self._resetCandidatePatterns()
        self._startTime = _ab._time.time()
        self._finalPatterns = {}
        self._hashing = {}
        periodicFrequentItems = self._scanDatabase()
        self._processEquivalenceClass([[item] for item in periodicFrequentItems],
                                      [self._tidList[item] for item in periodicFrequentItems])
        for entries in self._hashing.values():
            for tidSet, itemSet, val in entries:
                self._finalPatterns[" ".join(sorted(itemSet)) + " "] = val
        self._itemSetCount = len(self._finalPatterns)
        self._hashing = {}
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Closed periodic frequent patterns were generated successfully using CPFPMiner algorithm ")

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self):
        """
        Mining process will start from here
        """
        self.mine()

    def getMemoryUSS(self):
        """
        Total amount of USS memory consumed by the mining process will be retrieved from this function

        :return: returning USS memory consumed by the mining process
        :rtype: float
        """

        return self._memoryUSS

    def getMemoryRSS(self):
        """Total amount of RSS memory consumed by the mining process will be retrieved from this function

        :return: returning RSS memory consumed by the mining process
        :rtype: float
        """

        return self._memoryRSS

    def getRuntime(self):
        """Calculating the total amount of runtime taken by the mining process

        :return: returning total amount of runtime taken by the mining process
        :rtype: float
        """

        return self._endTime - self._startTime

    def getPatternsAsDataFrame(self):
        """Storing final frequent patterns in a dataframe

        :return: returning frequent patterns in a dataframe
        :rtype: pd.DataFrame
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a, b[0], b[1]])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity'])
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """
        Complete set of frequent patterns will be loaded in to an output file

        :param outFile: name of the output file
        :type outFile: csv file
        :param fileFormat: format of the output file: csv, tsv, txt, parquet, feather, json, jsonl or xlsx. The default is csv.
        :type fileFormat: str
        """
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), outFile, fileFormat)
            return
        self._oFile = outFile
        writer = open(self._oFile, 'w+')
        for x, y in self._finalPatterns.items():
            s1 = x.replace(' ', '\t').strip() + ":" + str(y[0]) + ":" + str(y[1])
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """ Function to send the set of frequent patterns after completion of the mining process

        :return: returning frequent patterns
        :rtype: dict
        """
        return self._finalPatterns

    def printResults(self):
        """
        This function is used to print the results
        """
        print("Total number of Closed Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in ms:", self.getRuntime())
        

if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = CPFPMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = CPFPMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Closed Periodic-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in ms:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
