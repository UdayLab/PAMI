# **Importing this algorithm into a python program**
# --------------------------------------------------------
#
#
#             import PAMI.periodicFrequentPattern.topk.TopkPFPGrowth as alg
#
#             obj = alg.TopkPFPGrowth(iFile, k, maxPer,oFile)
#
#             obj.mine()
#
#             periodicFrequentPatterns = obj.getPatterns()
#
#             print("Total number of Frequent Patterns:", len(periodicFrequentPatterns))
#
#             obj.save(oFile)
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

from PAMI.periodicFrequentPattern.topk.TopkPFP import abstract as _ab
import pandas as pd
from deprecated import deprecated


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class TopkPFPGrowth(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    """
    :Description:   Top - K is and algorithm to discover top periodic frequent patterns in a temporal database.

    :Reference:   Komate Amphawan, Philippe Lenca, Athasit Surarerks: "Mining Top-K Periodic-Frequent Pattern from Transactional Databases without Support Threshold"
                  International Conference on Advances in Information Technology: https://link.springer.com/chapter/10.1007/978-3-642-10392-6_3

    :param  iFile: str :
                   Name of the Input file to mine complete set of periodic frequent pattern's
    :param  oFile: str :
                   Name of the output file to store complete set of periodic frequent pattern's
    :param  maxPer: str:
                   Controls the maximum number of transactions in which any two items within a pattern can reappear.

    :param  sep: str :
                   This variable is used to distinguish items from one another in a transaction. The default seperator is tab space. However, the users can override their default separator.

    :Attributes:

        iFile : str
            Input file name or path of the input file
        k: int
            User specified counte of top frequent patterns
        sep : str
            This variable is used to distinguish items from one another in a transaction. The default seperator is tab space or \t.
            However, the users can override their default separator.
        oFile : str
            Name of the output file or the path of the output file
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
            Complete set of frequent patterns will be loaded in to a output file
        getPatternsAsDataFrame()
            Complete set of frequent patterns will be loaded in to a dataframe
        getMemoryUSS()
            Total amount of USS memory consumed by the mining process will be retrieved from this function
        getMemoryRSS()
            Total amount of RSS memory consumed by the mining process will be retrieved from this function
        getRuntime()
            Total amount of runtime taken by the mining process will be retrieved from this function
        creatingItemSets()
            Scans the dataset or dataframes and stores in list format
        frequentOneItem()
            Generates one frequent patterns
        eclatGeneration(candidateList)
            It will generate the combinations of frequent items
        generateFrequentPatterns(tidList)
            It will generate the combinations of frequent items from a list of items

    **Executing the code on terminal:**
    -------------------------------------
   .. code-block:: console


       Format:

       (.venv) $ python3 TopkPFP.py <inputFile> <outputFile> <k> <maxPer>

       Examples:

       (.venv) $ python3 TopkPFP.py sampleDB.txt patterns.txt 10 3


    **Sample run of the importing code:**
    ---------------------------------------
    .. code-block:: python

            import PAMI.periodicFrequentPattern.topk.TopkPFPGrowth as alg

            obj = alg.TopkPFPGrowth(iFile, k, maxPer)

            obj.mine()

            periodicFrequentPatterns = obj.getPatterns()

            print("Total number of Frequent Patterns:", len(periodicFrequentPatterns))

            obj.save(oFile)

            Df = obj.getPatternsAsDataFrame()

            memUSS = obj.getMemoryUSS()

            print("Total Memory in USS:", memUSS)

            memRSS = obj.getMemoryRSS()

            print("Total Memory in RSS", memRSS)

            run = obj.getRuntime()

            print("Total ExecutionTime in seconds:", run)

    **Credits:**
    --------------
            The complete program was written by P.Likhitha  under the supervision of Professor Rage Uday Kiran.

    """

    _startTime = float()
    _endTime = float()
    _k = int()
    _maxPer = " "
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _Database = []
    _tidList = {}
    _lno = int()
    _minimum = int()
    _mapSupport = {}

    def __init__(self, iFile, k, maxPer, sep='\t'):
        super().__init__(iFile, k, maxPer, sep)
        self._kInput, self._maxPerInput = k, maxPer

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable

        """
        self._Database = []
        if isinstance(self._iFile, (str, _ab._pd.DataFrame)):
            if isinstance(self._iFile, str) and _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if temp:
                        self._Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                self._Database.append(temp)
                except IOError:
                    print("File Not Found")
                    quit()

    def _convert(self, value):
        """
        To convert the given user specified value

        :param value: user specified value
        :return: converted value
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

    def _frequentOneItem(self):
        """
        Generating one frequent patterns.

        Every row is one transaction: the tid-list of an item holds the indexes of the rows containing it, so rows
        sharing a timestamp stay distinct transactions and a repeated timestamp gives a period of 0. The
        periodicity ends at the last timestamp of the database.
        """
        self._mapSupport = {}
        self._tidList = {}
        self._stamps = [int(line[0]) for line in self._Database]
        self._lno = max(self._stamps, default=0)
        for row, line in enumerate(self._Database):
            for si in line[1:]:
                self._tidList.setdefault(si, []).append(row)
        self._maxPer = self._convert(self._maxPerInput)
        self._k = self._convert(self._kInput)
        for si, rows in self._tidList.items():
            val = self._getSupportAndPeriod(rows)
            if val[1] <= self._maxPer:
                self._mapSupport[si] = val
        plist = [key for key, value in sorted(self._mapSupport.items(), key=lambda x: (x[1][0], x[0]), reverse=True)]
        self._finalPatterns = {}
        for i in plist:
            if len(self._finalPatterns) >= self._k:
                break
            self._finalPatterns[i] = [self._mapSupport[i][0], self._mapSupport[i][1]]
        self._setMinimum()
        # an itemset is at most as frequent as each of its items, so an item outside the k most frequent ones can
        # only form itemsets that tie with the k-th support: they cannot change the top-k supports
        plist = list(self._finalPatterns.keys())
        self._recordCandidates((item,) for item in self._tidList)
        return plist

    def _setMinimum(self):
        """
        The support a new pattern must reach: the smallest support of the k patterns held once there are k of them,
        otherwise 1 (any pattern that occurs).
        """
        if self._finalPatterns and len(self._finalPatterns) >= self._k:
            self._minimum = min(v[0] for v in self._finalPatterns.values())
        else:
            self._minimum = 1

    def _getSupportAndPeriod(self, tidSet):
        """To calculate the periodicity and support

        :param tidSet: row indexes of the transactions containing an item set
        :return: support, periodicity
        """
        timeStamps = sorted(self._stamps[r] for r in tidSet)
        cur = 0
        per = 0
        for ts in timeStamps:
            per = max(per, ts - cur)
            cur = ts
        per = max(per, self._lno - cur)
        return [len(timeStamps), per]

    def _save(self, prefix, suffix, tidSetI):
        """Saves the patterns that satisfy the periodic frequent property, keeping the k most frequent ones.

        :param prefix: the prefix of a pattern
        :type prefix: list
        :param suffix: the suffix of a patterns
        :type suffix: list
        :param tidSetI: the row indexes of a pattern
        :type tidSetI: list
        """
        if prefix is None:
            prefix = suffix
        else:
            prefix = prefix + suffix
        val = self._getSupportAndPeriod(tidSetI)
        if val[0] < self._minimum or val[1] > self._maxPer:
            return
        sample = str()
        for i in prefix:
            sample = sample + i + " "
        if sample in self._finalPatterns:
            return
        if len(self._finalPatterns) < self._k:
            self._finalPatterns[sample] = val
        elif val[0] > self._minimum:
            # replace a pattern of the smallest support
            weakest = min(self._finalPatterns, key=lambda x: self._finalPatterns[x][0])
            del self._finalPatterns[weakest]
            self._finalPatterns[sample] = val
        else:
            return
        self._setMinimum()

    def _Generation(self, prefix, itemSets, tidSets):
        """
        Equivalence class is followed  and checks for the patterns generated for periodic-frequent patterns.

        :param prefix:  main equivalence prefix
        :type prefix: periodic-frequent item or pattern
        :param itemSets: patterns which are items combined with prefix and satisfying the periodicity
                            and frequent with their timestamps
        :type itemSets: list
        :param tidSets: row indexes of the items in the argument itemSets
        :type tidSets: list
        """
        if len(itemSets) == 1:
            i = itemSets[0]
            tidI = tidSets[0]
            self._save(prefix, [i], tidI)
            return
        for i in range(len(itemSets)):
            itemI = itemSets[i]
            tidSetI = tidSets[i]
            # support and periodicity are anti-monotone and the minimum only rises: test the class member again
            val = self._getSupportAndPeriod(tidSetI)
            if val[0] < self._minimum or val[1] > self._maxPer:
                continue
            classItemSets = []
            classTidSets = []
            itemSetX = [itemI]
            for j in range(i + 1, len(itemSets)):
                itemJ = itemSets[j]
                tidSetJ = tidSets[j]
                self._recordCandidate(tuple(prefix) + (itemI, itemJ))
                y = list(set(tidSetI).intersection(tidSetJ))
                if len(y) < self._minimum:
                    continue
                val = self._getSupportAndPeriod(y)
                if val[0] >= self._minimum and val[1] <= self._maxPer:
                    classItemSets.append(itemJ)
                    classTidSets.append(y)
            newPrefix = prefix + itemSetX
            if classItemSets:
                self._Generation(newPrefix, classItemSets, classTidSets)
            self._save(prefix, itemSetX, tidSetI)

    def mine(self):
        """
        Main function of the program
        """
        self._resetCandidatePatterns()
        self._startTime = _ab._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._kInput is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()
        _plist = self._frequentOneItem()
        for i in range(len(_plist)):
            itemI = _plist[i]
            tidSetI = self._tidList[itemI]
            itemSetX = [itemI]
            itemSets = []
            tidSets = []
            for j in range(i + 1, len(_plist)):
                itemJ = _plist[j]
                tidSetJ = self._tidList[itemJ]
                self._recordCandidate((itemI, itemJ))
                y1 = list(set(tidSetI).intersection(tidSetJ))
                if len(y1) < self._minimum:
                    continue
                val = self._getSupportAndPeriod(y1)
                if val[0] >= self._minimum and val[1] <= self._maxPer:
                    itemSets.append(itemJ)
                    tidSets.append(y1)
            if itemSets:
                self._Generation(itemSetX, itemSets, tidSets)
        self._finalPatterns = dict(sorted(self._finalPatterns.items(), key=lambda x: x[1][0], reverse=True))
        print("TopK Periodic Frequent patterns were generated successfully")
        self._endTime = _ab._time.time()
        _process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryRSS = float()
        self._memoryUSS = float()
        self._memoryUSS = _process.memory_full_info().uss
        self._memoryRSS = _process.memory_info().rss

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self):
        """
        Main function of the program
        """
        self.mine()

    def getMemoryUSS(self):
        """Total amount of USS memory consumed by the mining process will be retrieved from this function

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
        """
        Storing final frequent patterns in a dataframe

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
        """Complete set of frequent patterns will be loaded in to a output file

        :param outFile: name of the output file
        :type outFile: file
        :param fileFormat: format of the output file: csv, tsv, txt, parquet, feather, json, jsonl or xlsx. The default is csv.
        :type fileFormat: str
        """
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), outFile, fileFormat)
            return
        self._oFile = outFile
        writer = open(self._oFile, 'w+')
        for x, y in self._finalPatterns.items():
            patternsAndSupport = x.replace(' ', '\t') + ":" + f'{y[0]}:{y[1]}'
            writer.write("%s \n" % patternsAndSupport)

    def getPatterns(self):
        """ Function to send the set of frequent patterns after completion of the mining process

        :return: returning frequent patterns
        :rtype: dict
        """
        return self._finalPatterns

    def printResults(self):
        print("Top K Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in ms:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = TopkPFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = TopkPFPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Top K Periodic-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:",  _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in ms:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
