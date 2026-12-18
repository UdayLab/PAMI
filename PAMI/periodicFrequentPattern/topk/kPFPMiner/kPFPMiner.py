# **Importing this algorithm into a python program**
# --------------------------------------------------------
#

#             import PAMI.periodicFrequentPattern.kPFPMiner as alg
#
#             obj = alg.kPFPMiner(iFile, k)
#
#             obj.mine()
#
#             periodicFrequentPatterns = obj.getPatterns()
#
#             print("Total number of top-k Periodic Frequent Patterns:", len(periodicFrequentPatterns))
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

from PAMI.periodicFrequentPattern.basic import abstract as _ab
import pandas as pd
from deprecated import deprecated

from PAMI.periodicFrequentPattern.topk.kPFPMiner import abstract as _ab


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class kPFPMiner(CandidatePatternsMixin, _ab._periodicFrequentPatterns):
    """
    :Description:   Top - K is and algorithm to discover top periodic-frequent patterns in a temporal database.

    :Reference:   Likhitha, P., Ravikumar, P., Kiran, R.U., Watanobe, Y. (2022).
                  Discovering Top-k Periodic-Frequent Patterns in Very Large Temporal Databases. Big Data Analytics.
                 BDA 2022. Lecture Notes in Computer Science, vol 13773. Springer, Cham. https://doi.org/10.1007/978-3-031-24094-2_14

    :param  iFile: str :
                   Name of the Input file to mine complete set of periodic frequent pattern's
    :param  oFile: str :
                   Name of the output file to store complete set of periodic frequent pattern's

    :param  sep: str :
                   This variable is used to distinguish items from one another in a transaction. The default seperator is tab space. However, the users can override their default separator.

    :Attributes:

        iFile : str
            Input file name or path of the input file
        k: int
            User specified counte of top-k periodic frequent patterns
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
    ------------------------------------------
    .. code-block:: console


       Format:


       (.venv) $ python3 kPFPMiner.py <inputFile> <outputFile> <k>

       Examples :

       (.venv) $  python3 kPFPMiner.py sampleDB.txt patterns.txt 10


    **Sample run of the importing code:
    --------------------------------------
    .. code-block:: python

            import PAMI.periodicFrequentPattern.kPFPMiner as alg

            obj = alg.kPFPMiner(iFile, k)

            obj.mine()

            periodicFrequentPatterns = obj.getPatterns()

            print("Total number of top-k Periodic Frequent Patterns:", len(periodicFrequentPatterns))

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
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _Database = []
    _tidList = {}
    lno = int()
    _maximum = int()

    def __init__(self, iFile, k, sep='\t'):
        super().__init__(iFile, k, sep)
        self._kInput = k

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
                    
    def getPer_Sup(self, tids, bound=None):
        """
        Periodicity of a pattern from the row indexes of the transactions containing it: the largest of its first
        timestamp, the gaps between its consecutive timestamps (0 for rows sharing a timestamp) and the gap from
        its last timestamp to the last timestamp of the database.

        :param tids: row indexes of the transactions containing the pattern
        :param bound: if given, stop and return a value above bound as soon as a period exceeds it
        :return: periodicity
        """
        stamps = self._stamps
        timeStamps = sorted(stamps[r] for r in tids)
        cur = 0
        per = 0
        for ts in timeStamps:
            if ts - cur > per:
                per = ts - cur
                if bound is not None and per > bound:
                    return per
            cur = ts
        return max(per, self.lno - cur)

    def _bound(self):
        """
        The periodicity a new pattern must stay below: once k patterns are held, a pattern can enter the top-k
        only with a periodicity smaller than the largest one held, and since the periodicity of a superset is at
        least that of its subsets, a candidate at or above it prunes its whole branch. Until then any pattern is
        accepted.
        """
        if len(self._finalPatterns) >= self._k:
            return self._maximum - 1
        return None

    def _accept(self, per):
        """True if a pattern of periodicity per enters the top-k"""
        return len(self._finalPatterns) < self._k or per < self._maximum

    def _frequentOneItem(self):
        """
        Generating one frequent patterns.

        Every row is one transaction: the tid-list of an item holds the indexes of the rows containing it, so rows
        sharing a timestamp stay distinct transactions. The periodicity ends at the last timestamp of the database.
        """
        self._mapSupport = {}
        self._tidList = {}
        self._finalPatterns = {}
        self._stamps = [int(line[0]) for line in self._Database]
        self.lno = max(self._stamps, default=0)
        for row, line in enumerate(self._Database):
            for si in line[1:]:
                self._tidList.setdefault(si, []).append(row)
        for si, rows in self._tidList.items():
            self._mapSupport[si] = self.getPer_Sup(rows)
        self._recordCandidates((item,) for item in self._tidList)
        # items in increasing order of periodicity: the k first ones give the initial top-k
        plist = sorted(self._mapSupport, key=lambda x: (self._mapSupport[x], x))
        for i in plist[:self._k]:
            self._finalPatterns[i] = self._mapSupport[i]
        self._setMaximum()
        # an itemset is at least as periodic as each of its items: only items that can still enter the top-k
        # can be part of a pattern that enters it
        return [i for i in plist if i in self._finalPatterns or self._accept(self._mapSupport[i])]

    def _setMaximum(self):
        self._maximum = max(self._finalPatterns.values()) if self._finalPatterns else 0

    def _save(self, prefix, suffix, tidSetI, val=None):
        """Saves the patterns that satisfy the periodic frequent property, keeping the k least periodic ones.

        :param prefix: the prefix of a pattern
        :type prefix: list
        :param suffix: the suffix of a patterns
        :type suffix: list
        :param tidSetI: the row indexes of a pattern
        :type tidSetI: list
        :param val: its periodicity, if already known
        """
        if not tidSetI:
            return
        if prefix is None:
            prefix = suffix
        else:
            prefix = prefix + suffix
        if val is None:
            val = self.getPer_Sup(tidSetI)
        if not self._accept(val):
            return
        sample = str()
        for i in prefix:
            sample = sample + i + " "
        if sample in self._finalPatterns:
            return
        if len(self._finalPatterns) >= self._k:
            # replace a pattern of the largest periodicity
            weakest = max(self._finalPatterns, key=lambda x: self._finalPatterns[x])
            del self._finalPatterns[weakest]
        self._finalPatterns[sample] = val
        self._setMaximum()

    def _Generation(self, prefix, itemSets, tidSets):
        """Equivalence class is followed  and checks for the patterns generated for periodic-frequent patterns.

        :param prefix:  main equivalence prefix
        :type prefix: periodic-frequent item or pattern
        :param itemSets: patterns which are items combined with prefix and satisfying the periodicity and frequent with their timestamps
        :type itemSets: list
        :param tidSets: row indexes of the items in the argument itemSets
        :type tidSets: list
        """
        for i in range(len(itemSets)):
            itemI = itemSets[i]
            tidSetI = tidSets[i]
            # the bound only falls while mining: test the class member again before extending it
            per = self.getPer_Sup(tidSetI, self._bound())
            if not self._accept(per):
                continue
            classItemSets = []
            classTidSets = []
            setI = set(tidSetI)
            for j in range(i + 1, len(itemSets)):
                itemJ = itemSets[j]
                self._recordCandidate(tuple(prefix) + (itemI, itemJ))
                y = setI.intersection(tidSets[j])
                if y and self._accept(self.getPer_Sup(y, self._bound())):
                    classItemSets.append(itemJ)
                    classTidSets.append(y)
            if classItemSets:
                self._Generation(prefix + [itemI], classItemSets, classTidSets)
            self._save(prefix, [itemI], tidSetI, per)

    def _convert(self, value):
        """
        to convert the type of user specified minSup value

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
                value = ((len(self._Database)) * value)
            else:
                value = int(value)
        return value

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self):
        """
        Main function of the program
        """
        self.mine()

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
        self._k = self._convert(self._kInput)
        plist = self._frequentOneItem()
        for i in range(len(plist)):
            itemI = plist[i]
            setI = set(self._tidList[itemI])
            itemSets = []
            tidSets = []
            for j in range(i + 1, len(plist)):
                itemJ = plist[j]
                self._recordCandidate((itemI, itemJ))
                y1 = setI.intersection(self._tidList[itemJ])
                if y1 and self._accept(self.getPer_Sup(y1, self._bound())):
                    itemSets.append(itemJ)
                    tidSets.append(y1)
            if itemSets:
                self._Generation([itemI], itemSets, tidSets)
        self._finalPatterns = dict(sorted(self._finalPatterns.items(), key=lambda x: x[1]))
        print("kPFPMiner has successfully generated top-k frequent patterns")
        self._endTime = _ab._time.time()
        self._memoryUSS = float()
        self._memoryRSS = float()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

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
        """Storing final frequent patterns in a dataframe

        :return: returning frequent patterns in a dataframe
        :rtype: pd.DataFrame
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a, b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'periodicity'])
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
            patternsAndSupport = x + ":" + str(y)
            writer.write("%s \n" % patternsAndSupport)

    def getPatterns(self):
        """ Function to send the set of frequent patterns after completion of the mining process

        :return: returning frequent patterns
        :rtype: dict
        """
        return self._finalPatterns

    def printResults(self):
        print("Total number of  Top-k Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in ms:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = kPFPMiner(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = kPFPMiner(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        _Patterns = _ap.getPatterns()
        print("Total number of top-k periodic frequent patterns:", len(_Patterns))
        _ap.save(_ab._sys.argv[2])
        _memUSS = _ap.getMemoryUSS()
        print("Total Memory in USS:", _memUSS)
        _memRSS = _ap.getMemoryRSS()
        print("Total Memory in RSS", _memRSS)
        _run = _ap.getRuntime()
        print("Total ExecutionTime in ms:", _run)
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")


