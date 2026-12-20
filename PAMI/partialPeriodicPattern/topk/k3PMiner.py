# k3PMiner is and algorithm to discover top - k partial periodic patterns in a temporal  database.
#
#
# **Importing this algorithm into a python program**
# --------------------------------------------------------

#
#             import PAMI.partialPeriodicPattern.topk.k3PMiner as alg
#
#             obj = alg.k3PMiner(iFile, k, periodicity)
#
#             obj.mine()
#
#             partialPeriodicPatterns = obj.getPatterns()
#
#             print("Total number of top partial periodic Patterns:", len(partialPeriodicPatterns))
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

from PAMI.partialPeriodicPattern.topk import abstract as _abstract
import validators as _validators
from urllib.request import urlopen as _urlopen
import sys as _sys
import heapq as _heapq
import pandas as pd
from deprecated import deprecated

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class k3PMiner(CandidatePatternsMixin, _abstract.partialPeriodicPatterns):
    """
    :Description:   k3PMiner is and algorithm to discover top - k partial periodic patterns in a temporal  database.

    :Reference:  Palla Likhitha,Rage Uday Kiran, Discovering Top-K Partial Periodic Patterns in Big Temporal Databases https://dl.acm.org/doi/10.1007/978-3-031-39847-6_28

    :param  iFile: str :
                   Name of the Input file to mine complete set of periodic frequent pattern's
    :param  oFile: str :
                   Name of the output file to store complete set of periodic frequent pattern's
    :param  sep: str :
                   This variable is used to distinguish items from one another in a transaction. The default seperator is tab space. However, the users can override their default separator.


    :param  iFile: str :
                   Name of the Input file to mine complete set of frequent pattern's
    :param  oFile: str :
                   Name of the output file to store complete set of frequent patterns
    :param  period: str:
                   Minimum partial periodic...

    :param  sep: str :
                   This variable is used to distinguish items from one another in a transaction. The default seperator is tab space. However, the users can override their default separator.

    :Attributes:

            iFile : str
                Input file name or path of the input file
            k: int
                User specified count of top partial periodic patterns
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

       python3 k3PMiner.py <iFile> <oFile> <k> <period>

       Examples:

       python3 k3PMiner.py sampleDB.txt patterns.txt 10 3


    **Sample run of the importing code:**
    --------------------------------------
    ...     code-block:: python

            import PAMI.partialPeriodicPattern.topk.k3PMiner as alg

            obj = alg.Topk_PPPGrowth(iFile, k, period)

            obj.mine()

            partialPeriodicPatterns = obj.getPatterns()

            print("Total number of top partial periodic Patterns:", len(partialPeriodicPatterns))

            obj.save(oFile)

            Df = obj.getPatternsAsDataFrame()

            memUSS = obj.getMemoryUSS()

            print("Total Memory in USS:", memUSS)

            memRSS = obj.getMemoryRSS()

            print("Total Memory in RSS", memRSS)

            run = obj.getRuntime()

            print("Total ExecutionTime in seconds:", run)

    **Credits:**
    ---------------
            The complete program was written by P.Likhitha  under the supervision of Professor Rage Uday Kiran.

    """

    _startTime = float()
    _endTime = float()
    _k = int()
    _period = " "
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

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, (str, _abstract._pd.DataFrame)):
            if isinstance(self._iFile, str) and _validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    self._lno += 1
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self._Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            self._lno += 1
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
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

    def _periodicSupport(self, rows):
        """
        The periodic support of a pattern: the number of gaps between its consecutive timestamps that are at most
        period. Every line is one transaction, so two rows of the pattern sharing a timestamp give a gap of 0.

        :param rows: row indexes of the transactions containing the pattern
        :return: periodic support
        """
        timeStamps = sorted(self._rowTS[i] for i in rows)
        return sum(1 for a, b in zip(timeStamps, timeStamps[1:]) if b - a <= self._period)

    def _frequentOneItem(self):
        """
        Scans the database, stores the row indexes (tid-sets) of every item and returns the items ordered by
        decreasing periodic support
        """
        if not hasattr(self, '_kInput'):
            self._kInput, self._periodInput = self._k, self._period
        self._period = self._convert(self._periodInput)
        self._k = int(self._convert(self._kInput))
        self._tidList = {}
        self._rowTS = []
        for line in self._Database:
            if not line:
                continue
            row = len(self._rowTS)
            self._rowTS.append(int(line[0]))
            for item in dict.fromkeys(line[1:]):
                self._tidList.setdefault(item, set()).add(row)
        self._recordCandidates((item,) for item in self._tidList)
        self._mapSupport = {item: self._periodicSupport(rows) for item, rows in self._tidList.items()}
        return sorted(self._mapSupport, key=lambda item: (-self._mapSupport[item], item))

    def _qualifies(self, value):
        """a pattern can enter the top-k list only with a positive periodic support larger than the k-th value"""
        return value > 0 and (len(self._heap) < self._k or value > self._heap[0][0])

    def _save(self, pattern, value):
        """Inserts a pattern into the top-k list (a min-heap on the periodic support)"""
        self._counter += 1
        entry = (value, self._counter, pattern)
        if len(self._heap) < self._k:
            _heapq.heappush(self._heap, entry)
        else:
            _heapq.heappushpop(self._heap, entry)

    def _Generation(self, prefix, itemSets, tidSets, values):
        """
        Depth-first search over the equivalence class of prefix. Every pattern prefix + [itemSets[i]] has already
        been evaluated (its periodic support is values[i]) and offered to the top-k list. The periodic support is
        anti-monotone, so a pattern whose periodic support cannot exceed the current k-th value has no superset
        that can, and its subtree is pruned; the k-th value only increases during the search.

        :param prefix: the prefix pattern (list of items)
        :param itemSets: the items that extend prefix
        :param tidSets: the row indexes of prefix + [item] for every item in itemSets
        :param values: the periodic support of prefix + [item] for every item in itemSets
        """
        for i in range(len(itemSets)):
            if not self._qualifies(values[i]):
                continue
            pattern = prefix + [itemSets[i]]
            classItemSets, classTidSets, classValues = [], [], []
            for j in range(i + 1, len(itemSets)):
                if not self._qualifies(values[j]):
                    continue
                self._recordCandidate(tuple(pattern) + (itemSets[j],))
                y = tidSets[i] & tidSets[j]
                value = self._periodicSupport(y)
                if self._qualifies(value):
                    self._save(pattern + [itemSets[j]], value)
                    classItemSets.append(itemSets[j])
                    classTidSets.append(y)
                    classValues.append(value)
            if classItemSets:
                self._Generation(pattern, classItemSets, classTidSets, classValues)

    @deprecated("It is recommended to use mine() instead of mine() for mining process")
    def startMine(self):
        """
        Main function of the program

        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """
        Main function of the program

        """
        self._resetCandidatePatterns()
        self._startTime = _abstract._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._k is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()
        plist = self._frequentOneItem()
        self._heap, self._counter = [], 0
        # the items first: their values raise the k-th value before any longer pattern is evaluated
        for item in plist:
            if self._qualifies(self._mapSupport[item]):
                self._save([item], self._mapSupport[item])
        self._Generation([], plist, [self._tidList[item] for item in plist], [self._mapSupport[item] for item in plist])
        self._finalPatterns = {}
        for value, _, pattern in sorted(self._heap, key=lambda x: (-x[0], x[1])):
            self._finalPatterns["\t".join(pattern)] = value
        self._minimum = self._heap[0][0] if self._heap else 0
        print("TopK partial periodic patterns were generated successfully")
        self._endTime = _abstract._time.time()
        process = _abstract._psutil.Process(_abstract._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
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
            data.append([a.replace('\t', ' '), b])
        dataFrame = _abstract._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Complete set of frequent patterns will be loaded in to an output file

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
            patternsAndSupport = x.strip() + ":" + str(y)
            writer.write("%s \n" % patternsAndSupport)

    def getPatterns(self):
        """ Function to send the set of frequent patterns after completion of the mining process

        :return: returning frequent patterns
        :rtype: dict
        """
        return self._finalPatterns

    def printResults(self):
        """ This function is used to print the results
        """
        print("Top K Partial Periodic Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in ms:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_sys.argv) == 5 or len(_sys.argv) == 6:
        if len(_sys.argv) == 6:
            _ap = k3PMiner(_sys.argv[1], _sys.argv[3], _sys.argv[4], _sys.argv[5])
        if len(_sys.argv) == 5:
            _ap = k3PMiner(_sys.argv[1], _sys.argv[3], _sys.argv[4])
        _ap.mine()
        print("Top K Partial Periodic Patterns:", len(_ap.getPatterns()))
        _ap.save(_sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in ms:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
